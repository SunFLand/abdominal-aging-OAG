# -*- coding: utf-8 -*-
"""
Inference with a released compartment age model.

Loads a trained checkpoint, runs the same preprocessing as training, predicts
compartment age for each participant, applies the released two-step bias
correction, and writes a CSV with the predicted age and the predicted age gap
(predicted age minus chronological age).

The model architecture is imported from train_compartment_age_model.py, so the
two files must sit in the same directory.

Usage
-----
    python predict_compartment_age.py \
        --checkpoint weights/<compartment>_best_model.pth \
        --correction weights/<compartment>_test_bias_correction_report.json \
        --csv ./data/participants.csv \
        --out ./output/<compartment>_predictions.csv \
        --target-label <INT>
"""

import os, json, argparse
import numpy as np
import pandas as pd
import torch

from train_compartment_age_model import (
    Config, MultiStreamMedNeXtQuantileRegressor,
    build_data_dicts, get_precache_transform,
    apply_sample_level_bias, apply_age_level_bias,
)
from monai.data import PersistentDataset, Dataset, DataLoader


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="path to best_model.pth")
    ap.add_argument("--correction", default=None,
                    help="path to test_bias_correction_report.json (optional; "
                         "if omitted, only RAW predicted age is written)")
    ap.add_argument("--csv", default=Config.csv_path)
    ap.add_argument("--image-dir", default=Config.image_dir)
    ap.add_argument("--mask-dir", default=Config.mask_dir)
    ap.add_argument("--out", default="./output/predictions.csv")
    ap.add_argument("--target-label", type=int, default=Config.target_label,
                    help="integer label of the target compartment in the masks")
    ap.add_argument("--batch-size", type=int, default=Config.batch_size)
    return ap.parse_args()


def main():
    args = parse_args()
    Config.csv_path = args.csv
    Config.image_dir = args.image_dir
    Config.mask_dir = args.mask_dir
    Config.target_label = args.target_label

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(Config.csv_path)
    data_dicts = build_data_dicts(df)
    print(f"usable samples: {len(data_dicts)}")

    xform = get_precache_transform()
    cache_dir = "./output/infer_cache"
    os.makedirs(cache_dir, exist_ok=True)
    base = PersistentDataset(data_dicts, xform, cache_dir=cache_dir)
    loader = DataLoader(Dataset(base, transform=None),
                        batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = MultiStreamMedNeXtQuantileRegressor().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()

    pids, ages, preds = [], [], []
    with torch.no_grad():
        for b in loader:
            x = b["image"].to(device)
            y = b["age"].float().numpy()
            s = b["sex"].to(device)
            q = model(x, s)
            p = q[:, Config.median_quantile_idx].cpu().numpy()
            pids.extend([str(z) for z in b["pid"]])
            ages.extend(y.tolist())
            preds.extend(p.tolist())

    ages = np.asarray(ages, dtype=float)
    preds = np.asarray(preds, dtype=float)

    out = pd.DataFrame({"pid": pids, "chronological_age": ages,
                        "predicted_age_raw": preds})

    if args.correction and os.path.exists(args.correction):
        with open(args.correction) as f:
            corr = json.load(f)
        alpha = corr["sample_level"]["alpha"]
        beta = corr["sample_level"]["beta"]
        # The age-bin correction block is stored under "two_step" or, in older
        # reports, under "age_level"; accept either.
        step2 = corr.get("two_step", corr.get("age_level", {}))
        ages_seen = np.asarray(step2["ages_seen"], dtype=float)
        mu_vals = np.asarray(step2["mu_vals"], dtype=float)

        pred_star = apply_sample_level_bias(ages, preds, alpha, beta)
        pred_corr = apply_age_level_bias(ages, pred_star, ages_seen, mu_vals)
        out["predicted_age_corrected"] = pred_corr
        out["predicted_age_gap"] = pred_corr - ages
    else:
        out["predicted_age_gap_raw"] = preds - ages

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"saved: {args.out}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
