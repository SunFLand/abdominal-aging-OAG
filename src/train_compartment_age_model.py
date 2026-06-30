# -*- coding: utf-8 -*-
"""
Compartment age prediction from 3D abdominal Dixon MRI.

A single, compartment-agnostic training script. The same architecture is used
for every abdominal compartment; the compartment is selected at runtime through
the configuration below (segmentation label + input/output paths). No
compartment-to-label mapping is hard-coded in this file.

Architecture
------------
  - Four-stream stem over the four Dixon channels (in-phase, opposed-phase,
    water, fat)
  - Cross-attention fusion across the four streams
  - MedNeXt encoder stages with scSE attention
  - DAFT conditioning on sex
  - Quantile-regression head (0.1 / 0.5 / 0.9), median used as the point estimate

Optimizer : AdamW
Scheduler : CosineAnnealingWarmRestarts (SGDR)

After training, the test stage applies a two-step predicted-age bias correction
(sample-level linear + age-bin mean) and reports RAW / SAMPLE / TWO-STEP
MAE / RMSE / R2 / Pearson r.

Usage
-----
Single GPU:
    python train_compartment_age_model.py

Multi-GPU (DistributedDataParallel), e.g. 4 GPUs:
    torchrun --nproc_per_node=4 train_compartment_age_model.py

Set the compartment-specific options in the Config class before running
(see TARGET LABEL and PATHS). See README.md for the expected data layout and
for loading the released model weights.
"""

import os, json, time, math, datetime
from typing import List, Union, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from monai.data import PersistentDataset, Dataset, DataLoader
from monai.data.utils import worker_init_fn
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    ConcatItemsd, DeleteItemsd, CropForegroundd,
    Spacingd, Resized, NormalizeIntensityd,
    SelectItemsd, Lambdad,
    RandAffined, RandGaussianSmoothd, RandCoarseDropoutd
)

# Some MONAI versions expose EnsureTyped, others EnsureTypeD.
try:
    from monai.transforms import EnsureTyped
except ImportError:
    from monai.transforms import EnsureTypeD as EnsureTyped


# ---------------- Config ----------------
class Config:
    # --- PATHS (set these for your environment) ---
    # CSV with one row per participant; must contain the columns named below.
    csv_path   = './data/participants.csv'
    # Per-participant Dixon NIfTI channels: {image_dir}/{pid}/{inp,opp,wat,fat}.nii.gz
    image_dir  = './data/images'
    # Per-participant compartment segmentation mask: {mask_dir}/{pid}/prd.nii.gz
    mask_dir   = './data/masks'
    # Output directory for checkpoints, the fixed split, and the test report.
    output_dir = './output'

    patient_id_col = 'Participant ID'
    age_col  = 'Scan Age'
    sex_col  = 'Sex'
    image_keys = ["inp", "opp", "wat", "fat"]   # the four Dixon channels
    mask_key   = "mask"

    # --- TARGET LABEL ---
    # Integer label of the target compartment inside the segmentation mask.
    # Set this to the label of the compartment you are training on. The mask is
    # binarized as (mask == target_label) and used to crop the field of view.
    target_label = 1

    resample_spacing = (2.2, 2.2, 3.0)
    spatial_size     = (96, 96, 96)

    seed = 42
    batch_size = 8
    num_workers = 8

    # Optimizer / scheduler
    base_lr = 1e-4
    weight_decay = 1e-5
    total_epochs = 300
    val_interval = 1

    # CosineAnnealingWarmRestarts: cos_T0 is the length (in epochs) of one cosine
    # cycle; it is converted to step granularity inside main().
    cos_T0 = 20
    cos_Tmult = 2
    cos_eta_min = 1e-6

    # Model
    quantiles = [0.1, 0.5, 0.9]
    median_quantile_idx = 1

    stem_channels = 32
    fusion_embed_dim = 32
    mednext_n_channels = 32
    mednext_depths = [2, 2, 2, 2]
    mednext_kernel_size = 7
    mednext_exp_ratio = 4
    sex_emb_dim = 8
    sex_hidden_dim = 64

    fixed_split_json = "fixed_random_split_seed42_8_1_1.json"


os.makedirs(Config.output_dir, exist_ok=True)


# ---------------- DDP utils ----------------
def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(hours=12),
        )
        device = torch.device(f"cuda:{local_rank}")
        return local_rank, rank, world_size, device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return None, 0, 1, device


def is_main_process():
    return (not dist.is_initialized()) or dist.get_rank() == 0


def ddp_barrier():
    if dist.is_initialized():
        dist.barrier()


def log0(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs, flush=True)


# ---------------- Data utils ----------------
def build_data_dicts(df: pd.DataFrame):
    data_dicts = []
    skipped = 0
    for _, row in df.iterrows():
        pid = str(row[Config.patient_id_col])
        sample = {
            "pid": pid,
            Config.mask_key: os.path.join(Config.mask_dir, pid, 'prd.nii.gz'),
            "age": float(row[Config.age_col]),
            "sex": int(row[Config.sex_col]),
        }
        ok = True
        for k in Config.image_keys:
            p = os.path.join(Config.image_dir, pid, f"{k}.nii.gz")
            sample[k] = p
            if not os.path.exists(p):
                ok = False
        if not os.path.exists(sample[Config.mask_key]):
            ok = False
        if ok:
            data_dicts.append(sample)
        else:
            skipped += 1
    if is_main_process():
        log0(f"[build_data_dicts] skipped samples (missing files): {skipped}")
    return data_dicts


def build_or_load_random_split(data_dicts, device):
    """rank0 generates/writes the split; other ranks wait, then all read it."""
    split_json_path = os.path.join(Config.output_dir, Config.fixed_split_json)

    if is_main_process():
        if not os.path.exists(split_json_path):
            n = len(data_dicts)
            perm = np.random.RandomState(Config.seed).permutation(n)
            n_train = int(round(0.8 * n))
            n_val   = int(round(0.1 * n))
            idx_train = perm[:n_train]
            idx_val   = perm[n_train:n_train+n_val]
            idx_test  = perm[n_train+n_val:]

            def pid_at(i): return data_dicts[i]["pid"]
            train_ids = sorted({pid_at(i) for i in idx_train})
            val_ids   = sorted({pid_at(i) for i in idx_val})
            test_ids  = sorted({pid_at(i) for i in idx_test})

            with open(split_json_path, "w") as f:
                json.dump(
                    {"train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids},
                    f,
                    indent=2
                )

    ddp_barrier()

    with open(split_json_path, "r") as f:
        obj = json.load(f)
    return set(obj["train_ids"]), set(obj["val_ids"]), set(obj["test_ids"])


def get_precache_transform():
    return Compose([
        LoadImaged(keys=Config.image_keys + [Config.mask_key]),
        EnsureChannelFirstd(keys=Config.image_keys + [Config.mask_key]),
        Lambdad(keys=Config.mask_key, func=lambda x: (x == Config.target_label).astype(x.dtype)),
        ConcatItemsd(keys=Config.image_keys, name="image", dim=0),
        DeleteItemsd(keys=Config.image_keys),
        CropForegroundd(keys=["image", Config.mask_key], source_key=Config.mask_key, margin=10),
        Spacingd(keys=["image", Config.mask_key], pixdim=Config.resample_spacing, mode=("bilinear", "nearest")),
        Resized(keys=["image", Config.mask_key], spatial_size=Config.spatial_size),
        DeleteItemsd(keys=[Config.mask_key]),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        EnsureTyped(keys=["image", "age", "sex"], track_meta=False),
        SelectItemsd(keys=["image", "age", "pid", "sex"]),
    ])


def get_train_aug_transform():
    return Compose([
        RandAffined(
            keys=["image"], prob=0.3,
            rotate_range=(math.pi/18, math.pi/18, math.pi/18),
            translate_range=(5, 5, 5),
            scale_range=(0.05, 0.05, 0.05),
            mode=("bilinear",),
            padding_mode="border",
        ),
        RandGaussianSmoothd(keys=["image"], prob=0.1),
        RandCoarseDropoutd(keys=["image"], prob=0.15, holes=4, spatial_size=(16, 16, 16), fill_value=0.0),
    ])


def build_cached_datasets(train_files, val_files, test_files, precache_xform, cache_root, rank, device):
    """Use a per-rank cache dir so PersistentDataset does not write to a shared dir."""
    rank = 0 if rank is None else rank

    train_cache_dir = os.path.join(cache_root, f"train_rank{rank}")
    val_cache_dir   = os.path.join(cache_root, f"val_rank{rank}")
    test_cache_dir  = os.path.join(cache_root, f"test_rank{rank}")
    os.makedirs(train_cache_dir, exist_ok=True)
    os.makedirs(val_cache_dir, exist_ok=True)
    os.makedirs(test_cache_dir, exist_ok=True)

    train_base = PersistentDataset(train_files, precache_xform, cache_dir=train_cache_dir)
    val_base   = PersistentDataset(val_files,   precache_xform, cache_dir=val_cache_dir)
    test_base  = PersistentDataset(test_files,  precache_xform, cache_dir=test_cache_dir)

    train_dataset = Dataset(train_base, transform=get_train_aug_transform())
    val_dataset   = Dataset(val_base,   transform=None)
    test_dataset  = Dataset(test_base,  transform=None)
    return train_dataset, val_dataset, test_dataset


# ---------------- Loss ----------------
class QuantileLoss(nn.Module):
    def __init__(self, quantiles: Union[List[float], torch.Tensor]):
        super().__init__()
        if not isinstance(quantiles, torch.Tensor):
            quantiles = torch.tensor(quantiles, dtype=torch.float32)
        self.register_buffer("quantiles", quantiles)

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.view(-1, 1)
        errors = target - preds
        q = self.quantiles.view(1, -1)
        loss = torch.max((q - 1) * errors, q * errors)
        return loss.mean()


# ---------------- scSE / DAFT / MedNeXt / Fusion ----------------
class ChannelSELayer3D(nn.Module):
    def __init__(self, in_channels: int, r: int = 2):
        super().__init__()
        mid = max(1, in_channels // r)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Conv3d(in_channels, mid, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.fc(self.pool(x))
        return x * w


class SpatialSELayer3D(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, 1, kernel_size=1)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        w = self.sig(self.conv(x))
        return x * w


class scSELayer3D(nn.Module):
    """Residual form of concurrent spatial and channel squeeze-and-excitation."""
    def __init__(self, in_channels: int, r: int = 2):
        super().__init__()
        self.cSE = ChannelSELayer3D(in_channels, r)
        self.sSE = SpatialSELayer3D(in_channels)

    def forward(self, x):
        c = self.cSE(x)
        s = self.sSE(x)
        return x + 0.5 * (c + s)


class DAFTBlock3D(nn.Module):
    def __init__(self, image_channels: int, context_dim: int, hidden_dim: int = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(image_channels, context_dim)
        self.image_channels = image_channels
        self.mlp = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, image_channels * 2),
        )

    def forward(self, x_img: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        params = self.mlp(x_ctx)
        gamma, beta = torch.chunk(params, 2, dim=1)
        gamma = gamma.view(x_img.size(0), self.image_channels, 1, 1, 1)
        beta  = beta.view(x_img.size(0), self.image_channels, 1, 1, 1)
        return gamma * x_img + beta


class MedNeXtBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 7, exp_ratio: int = 4):
        super().__init__()
        self.res_proj = nn.Conv3d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        pad = kernel_size // 2
        self.dw = nn.Conv3d(in_channels, in_channels, kernel_size=kernel_size, padding=pad, groups=in_channels)
        self.norm = nn.GroupNorm(num_groups=min(32, in_channels), num_channels=in_channels)
        mid = in_channels * exp_ratio
        self.pw = nn.Sequential(
            nn.Conv3d(in_channels, mid, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(mid, out_channels, kernel_size=1),
        )

    def forward(self, x):
        res = self.res_proj(x)
        x = self.dw(x)
        x = self.norm(x)
        x = self.pw(x)
        return x + res


class CrossAttentionFusionBlock(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.token_proj = nn.Linear(in_channels, embed_dim)
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.channel_proj = nn.Linear(embed_dim, in_channels)
        self.out_proj = nn.Sequential(
            nn.Conv3d(in_channels * 4, in_channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=in_channels),
            nn.GELU()
        )

    def forward(self, streams: List[torch.Tensor]) -> torch.Tensor:
        assert len(streams) == 4
        B, C, D, H, W = streams[0].shape
        tokens = [s.mean(dim=(2, 3, 4)) for s in streams]
        tokens = torch.stack(tokens, dim=1)   # (B,4,C)
        tokens = self.token_proj(tokens)      # (B,4,embed)
        attn_out, _ = self.mha(tokens, tokens, tokens)
        gated = []
        for i in range(4):
            gate_vec = self.channel_proj(attn_out[:, i, :]).view(B, C, 1, 1, 1)
            gate = torch.sigmoid(gate_vec)
            gated.append(streams[i] * gate)
        fused = torch.cat(gated, dim=1)
        return self.out_proj(fused)


class MultiStreamMedNeXtQuantileRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.out_quantiles = len(Config.quantiles)
        self.sex_emb = nn.Embedding(2, Config.sex_emb_dim)
        self.sex_mlp = nn.Sequential(
            nn.Linear(Config.sex_emb_dim, Config.sex_hidden_dim),
            nn.ReLU(inplace=True),
        )
        ctx_dim = Config.sex_hidden_dim

        self.stems = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(1, Config.stem_channels, kernel_size=3, padding=1),
                nn.GroupNorm(8, Config.stem_channels),
                nn.GELU()
            ) for _ in range(4)
        ])

        self.fusion = CrossAttentionFusionBlock(
            in_channels=Config.stem_channels,
            embed_dim=Config.fusion_embed_dim,
            num_heads=4
        )

        self.stages = nn.ModuleList()
        self.scse_blocks = nn.ModuleList()
        self.daft_blocks = nn.ModuleDict()

        in_ch = Config.stem_channels
        for i, depth in enumerate(Config.mednext_depths):
            out_ch = Config.mednext_n_channels * (2 ** i)
            blocks = []
            for d in range(depth):
                blocks.append(MedNeXtBlock(
                    in_channels=in_ch if d == 0 else out_ch,
                    out_channels=out_ch,
                    kernel_size=Config.mednext_kernel_size,
                    exp_ratio=Config.mednext_exp_ratio,
                ))
            self.stages.append(nn.Sequential(*blocks))
            self.scse_blocks.append(scSELayer3D(out_ch, r=2))
            if i in (1, 2):
                self.daft_blocks[f"stage_{i+1}"] = DAFTBlock3D(out_ch, ctx_dim, hidden_dim=ctx_dim)
            in_ch = out_ch

        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(
            nn.Linear(in_ch, in_ch // 2),
            nn.ReLU(inplace=True),
            nn.Linear(in_ch // 2, self.out_quantiles)
        )

    def forward(self, x: torch.Tensor, sex: torch.Tensor):
        B = x.size(0)
        sex = sex.long().view(-1).clamp(0, 1)
        ctx = self.sex_mlp(self.sex_emb(sex))
        streams_in = torch.split(x, 1, dim=1)
        streams = [stem(streams_in[i]) for i, stem in enumerate(self.stems)]
        f = self.fusion(streams)
        for i, stage in enumerate(self.stages):
            f = stage(f)
            stage_key = f"stage_{i+1}"
            if stage_key in self.daft_blocks:
                f = self.daft_blocks[stage_key](f, ctx)
            f = self.scse_blocks[i](f)
            if i < len(self.stages) - 1:
                f = F.max_pool3d(f, kernel_size=2, stride=2)
        f = self.global_pool(f).view(B, -1)
        preds = self.head(f)
        return preds


# ---------------- metric & correction ----------------
def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def fit_sample_level_bias(age_val: np.ndarray, pred_val: np.ndarray) -> Tuple[float, float]:
    """Sample-level linear bias correction (de Lange & Cole style)."""
    delta = pred_val - age_val
    A = np.vstack([age_val, np.ones_like(age_val)]).T
    alpha, beta = np.linalg.lstsq(A, delta, rcond=None)[0]
    return float(alpha), float(beta)


def apply_sample_level_bias(age: np.ndarray, pred: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return pred - (alpha * age + beta)


def fit_age_level_bias(age_val: np.ndarray, pred_star_val: np.ndarray, bin_years: float = 1.0):
    """Second step: per-age-bin mean residual correction."""
    delta_star = pred_star_val - age_val
    bins = np.round(age_val / bin_years) * bin_years
    df = pd.DataFrame({"bin_age": bins, "delta_star": delta_star})
    mu = df.groupby("bin_age")["delta_star"].mean().sort_index()
    ages_seen = mu.index.values.astype(float)
    mu_vals = mu.values.astype(float)
    return ages_seen, mu_vals


def apply_age_level_bias(age: np.ndarray, pred_star: np.ndarray, ages_seen: np.ndarray, mu_vals: np.ndarray) -> np.ndarray:
    if ages_seen.size == 0:
        return pred_star
    mu_interp = np.interp(age, ages_seen, mu_vals)
    return pred_star - mu_interp


def compute_mae_sums_on_loader(model, loader, device):
    """Return (sum of abs error, n) for DDP all_reduce before computing MAE."""
    model.eval()
    abs_sum, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            age = batch["age"].float().to(device, non_blocking=True)
            sex = batch["sex"].to(device, non_blocking=True)
            out = model(img, sex)
            pred = out[:, Config.median_quantile_idx]
            abs_sum += torch.sum(torch.abs(pred - age)).item()
            n += img.size(0)
    return abs_sum, n


# ---------------- main ----------------
def main():
    local_rank, rank, world_size, device = setup_ddp()

    torch.manual_seed(Config.seed + rank)
    np.random.seed(Config.seed + rank)

    if is_main_process():
        log0("==> load csv:", Config.csv_path)
    df = pd.read_csv(Config.csv_path)
    data_dicts = build_data_dicts(df)
    if is_main_process():
        log0("usable samples:", len(data_dicts))

    # Split
    train_ids, val_ids, test_ids = build_or_load_random_split(data_dicts, device)
    train_files = [d for d in data_dicts if d["pid"] in train_ids]
    val_files   = [d for d in data_dicts if d["pid"] in val_ids]
    test_files  = [d for d in data_dicts if d["pid"] in test_ids]

    precache_xform = get_precache_transform()
    cache_root = os.path.join(Config.output_dir, "monai_cache")
    os.makedirs(cache_root, exist_ok=True)
    train_dataset, val_dataset, test_dataset = build_cached_datasets(
        train_files, val_files, test_files,
        precache_xform, cache_root, rank, device
    )

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True) if dist.is_initialized() else None
    val_sampler   = torch.utils.data.distributed.DistributedSampler(val_dataset,   shuffle=False) if dist.is_initialized() else None
    test_sampler  = torch.utils.data.distributed.DistributedSampler(test_dataset,  shuffle=False) if dist.is_initialized() else None

    dl_common = dict(
        batch_size=Config.batch_size,
        num_workers=Config.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_init_fn,
        persistent_workers=Config.num_workers > 0,
        prefetch_factor=2,
    )
    train_loader = DataLoader(train_dataset, sampler=train_sampler, shuffle=False if train_sampler else True, **dl_common)

    val_loader   = DataLoader(
        val_dataset,
        sampler=val_sampler,
        shuffle=False,
        batch_size=Config.batch_size,
        num_workers=Config.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_init_fn,
        persistent_workers=False,
        prefetch_factor=2,
    )
    test_loader  = DataLoader(
        test_dataset,
        sampler=test_sampler,
        shuffle=False,
        batch_size=Config.batch_size,
        num_workers=Config.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_init_fn,
        persistent_workers=False,
        prefetch_factor=2,
    )

    # ====== model / optimizer ======
    model = MultiStreamMedNeXtQuantileRegressor().to(device)

    if dist.is_initialized():
        model = DDP(model, device_ids=[device.index], output_device=device.index, find_unused_parameters=False)

    loss_fn = QuantileLoss(Config.quantiles).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.base_lr,
        weight_decay=Config.weight_decay,
    )

    # Convert epoch-granularity T_0 to step granularity.
    steps_per_epoch = max(1, len(train_loader))
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=Config.cos_T0 * steps_per_epoch,
        T_mult=Config.cos_Tmult,
        eta_min=Config.cos_eta_min,
    )

    best_val = float("inf")
    best_ckpt = os.path.join(Config.output_dir, "best_model.pth")

    for epoch in range(1, Config.total_epochs + 1):
        if dist.is_initialized():
            train_sampler.set_epoch(epoch)
            if val_sampler is not None:
                val_sampler.set_epoch(epoch)

        model.train()
        t0 = time.time()
        run_loss, n_batch = 0.0, 0

        for step, batch in enumerate(train_loader):
            img = batch["image"].to(device, non_blocking=True)
            age = batch["age"].float().to(device, non_blocking=True)
            sex = batch["sex"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            preds = model(img, sex)
            loss = loss_fn(preds, age)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Step-wise schedule using the global step index.
            global_step = (epoch - 1) * steps_per_epoch + step
            scheduler.step(global_step)

            run_loss += loss.item()
            n_batch += 1

        # === Validation: aggregate abs_err_sum and count ===
        model_for_eval = model.module if isinstance(model, DDP) else model
        abs_sum_local, count_local = compute_mae_sums_on_loader(model_for_eval, val_loader, device)
        if dist.is_initialized():
            t = torch.tensor([abs_sum_local, count_local], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            abs_sum, total_count = t.tolist()
        else:
            abs_sum, total_count = abs_sum_local, count_local
        val_mae = abs_sum / max(total_count, 1)

        if is_main_process():
            dt = time.time() - t0
            cur_lr = optimizer.param_groups[0]["lr"]
            log0(f"[{epoch}/{Config.total_epochs}] loss={run_loss/max(n_batch,1):.4f} val_mae={val_mae:.4f} lr={cur_lr:.2e} time={dt:.1f}s")
            if val_mae < best_val:
                best_val = val_mae
                torch.save({
                    "epoch": epoch,
                    "model_state": model_for_eval.state_dict(),
                    "val_mae": best_val,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                }, best_ckpt)
                log0("  -> saved best")

    # ====== test + two-step correction + full metrics (rank0 only) ======
    if is_main_process() and os.path.exists(best_ckpt):
        state = torch.load(best_ckpt, map_location=device)
        (model.module if isinstance(model, DDP) else model).load_state_dict(state["model_state"])
        base_model = model.module if isinstance(model, DDP) else model
        base_model.eval()

        val_loader_eval = DataLoader(
            val_dataset,
            batch_size=Config.batch_size,
            shuffle=False,
            num_workers=Config.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=False,
        )
        test_loader_eval = DataLoader(
            test_dataset,
            batch_size=Config.batch_size,
            shuffle=False,
            num_workers=Config.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=False,
        )

        def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            ss_res = float(np.sum((y_true - y_pred) ** 2))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            if ss_tot == 0.0:
                return float("nan")
            return float(1.0 - ss_res / ss_tot)

        def _pearsonr_np(x: np.ndarray, y: np.ndarray) -> float:
            if x.size < 2:
                return float("nan")
            vx = x - x.mean()
            vy = y - y.mean()
            denom = float(np.sqrt(np.sum(vx * vx) * np.sum(vy * vy)))
            if denom == 0.0:
                return float("nan")
            return float(np.sum(vx * vy) / denom)

        # 1) val forward pass
        val_ages, val_preds = [], []
        with torch.no_grad():
            for b in val_loader_eval:
                x = b["image"].to(device)
                y = b["age"].float().to(device)
                s = b["sex"].to(device)
                q = base_model(x, s)
                p = q[:, Config.median_quantile_idx]
                val_ages.append(y.cpu().numpy())
                val_preds.append(p.cpu().numpy())
        val_ages = np.concatenate(val_ages, axis=0)
        val_preds = np.concatenate(val_preds, axis=0)

        # 2) fit two-step bias correction on the validation set
        alpha, beta = fit_sample_level_bias(val_ages, val_preds)
        val_pred_star = apply_sample_level_bias(val_ages, val_preds, alpha, beta)
        ages_seen, mu_vals = fit_age_level_bias(val_ages, val_pred_star, bin_years=1.0)

        # 3) test forward pass
        test_ages, test_preds = [], []
        with torch.no_grad():
            for b in test_loader_eval:
                x = b["image"].to(device)
                y = b["age"].float().to(device)
                s = b["sex"].to(device)
                q = base_model(x, s)
                p = q[:, Config.median_quantile_idx]
                test_ages.append(y.cpu().numpy())
                test_preds.append(p.cpu().numpy())
        test_ages = np.concatenate(test_ages, axis=0)
        test_preds = np.concatenate(test_preds, axis=0)

        # RAW
        mae_raw = compute_mae(test_ages, test_preds)
        rmse_raw = _rmse(test_ages, test_preds)
        r2_raw = _r2(test_ages, test_preds)
        pearson_raw = _pearsonr_np(test_ages, test_preds)

        # sample-level
        test_pred_star = apply_sample_level_bias(test_ages, test_preds, alpha, beta)
        mae_sample = compute_mae(test_ages, test_pred_star)
        rmse_sample = _rmse(test_ages, test_pred_star)
        r2_sample = _r2(test_ages, test_pred_star)
        pearson_sample = _pearsonr_np(test_ages, test_pred_star)

        # sample + age-level (two-step)
        test_pred_two = apply_age_level_bias(test_ages, test_pred_star, ages_seen, mu_vals)
        mae_two = compute_mae(test_ages, test_pred_two)
        rmse_two = _rmse(test_ages, test_pred_two)
        r2_two = _r2(test_ages, test_pred_two)
        pearson_two = _pearsonr_np(test_ages, test_pred_two)

        log0("==== TEST REPORT (rank0) ====")
        log0(f"RAW      : MAE={mae_raw:.4f} RMSE={rmse_raw:.4f} R2={r2_raw:.4f} Pearson={pearson_raw:.4f}")
        log0(f"SAMPLE   : MAE={mae_sample:.4f} RMSE={rmse_sample:.4f} R2={r2_sample:.4f} Pearson={pearson_sample:.4f}")
        log0(f"TWO-STEP : MAE={mae_two:.4f} RMSE={rmse_two:.4f} R2={r2_two:.4f} Pearson={pearson_two:.4f}")

        out_json = {
            "raw": {
                "mae": mae_raw, "rmse": rmse_raw, "r2": r2_raw, "pearson": pearson_raw,
            },
            "sample_level": {
                "mae": mae_sample, "rmse": rmse_sample, "r2": r2_sample,
                "pearson": pearson_sample, "alpha": alpha, "beta": beta,
            },
            "two_step": {
                "mae": mae_two, "rmse": rmse_two, "r2": r2_two, "pearson": pearson_two,
                "ages_seen": ages_seen.tolist(), "mu_vals": mu_vals.tolist(),
            },
        }
        with open(os.path.join(Config.output_dir, "test_bias_correction_report.json"), "w") as f:
            json.dump(out_json, f, indent=2)

    ddp_barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
