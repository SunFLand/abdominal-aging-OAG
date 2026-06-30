# Abdominal MRI compartment age models (Overall Aging Gap)

Model training and inference code accompanying the manuscript:

> **Associations of 3D abdominal MRI-derived composite and compartment-specific
> aging with disease, mortality and lifestyle.**

This repository provides the deep-learning model used to estimate biological age
for each abdominal compartment from a single 3D abdominal Dixon MRI acquisition,
together with the released model weights. The same architecture is trained
independently for each of the eight compartments (liver, pancreas, left kidney,
right kidney, spleen, visceral fat, subcutaneous fat, skeletal muscle); the
compartment is selected at runtime through the segmentation label and input
paths, so only a single, compartment-agnostic training script is provided.

The compartment-mean Overall Aging Gap (OAG) and the downstream statistical
analyses are described in the manuscript Methods. Individual-level UK Biobank
imaging and health data are not included here and must be obtained directly from
UK Biobank (see Data availability below).

## Contents

```
src/
  train_compartment_age_model.py   Training (single-GPU or multi-GPU DDP)
  predict_compartment_age.py       Inference + predicted age gap from a checkpoint
weights/
  liver_best_model.pth              liver_bias_correction.json
  pancreas_best_model.pth           pancreas_bias_correction.json
  left_kidney_best_model.pth        left_kidney_bias_correction.json
  right_kidney_best_model.pth       right_kidney_bias_correction.json
  spleen_best_model.pth             spleen_bias_correction.json
  visceral_fat_best_model.pth       visceral_fat_bias_correction.json
  subcutaneous_fat_best_model.pth   subcutaneous_fat_bias_correction.json
  skeletal_muscle_best_model.pth    skeletal_muscle_bias_correction.json
requirements.txt
```

## Model

- Four-stream stem over the four Dixon channels (in-phase, opposed-phase, water, fat)
- Cross-attention fusion across the four streams
- MedNeXt encoder stages with concurrent spatial-and-channel squeeze-and-excitation (scSE)
- DAFT conditioning on sex
- Quantile-regression head (0.1 / 0.5 / 0.9); the 0.5 quantile is the point estimate
- Training: AdamW + CosineAnnealingWarmRestarts, quantile (pinball) loss
- Predicted age is de-biased with a two-step correction (sample-level linear +
  age-bin mean) fit on the validation set; the **predicted age gap** is the
  corrected predicted age minus chronological age

## Requirements

```
python >= 3.9
torch >= 2.0
monai >= 1.3
numpy
pandas
```

Install with:

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended for training; inference runs on CPU or GPU.

## Expected data layout

The code expects, per participant `pid`:

```
<image_dir>/<pid>/inp.nii.gz     in-phase Dixon
<image_dir>/<pid>/opp.nii.gz     opposed-phase Dixon
<image_dir>/<pid>/wat.nii.gz     water
<image_dir>/<pid>/fat.nii.gz     fat
<mask_dir>/<pid>/prd.nii.gz      compartment segmentation mask (integer labels)
```

and a participant CSV with at least the columns `Participant ID`, `Scan Age`,
`Sex` (0 = female, 1 = male). Segmentation masks can be produced with any
abdominal multi-organ/tissue segmentation pipeline (the manuscript used publicly
available tools cited in the Methods). The mask is binarized as
`mask == target_label` and used to crop the field of view, so you must set
`target_label` to the integer label of the compartment you are modelling.

## Training

1. Edit the `Config` class in `src/train_compartment_age_model.py`:
   - `csv_path`, `image_dir`, `mask_dir`, `output_dir`
   - `target_label` — the integer label of the target compartment in your masks
2. Run:

```bash
# single GPU
python src/train_compartment_age_model.py

# multi-GPU (e.g. 4 GPUs) via DistributedDataParallel
torchrun --nproc_per_node=4 src/train_compartment_age_model.py
```

The script writes a fixed 80/10/10 train/validation/test split
(`fixed_random_split_seed42_8_1_1.json`), the best checkpoint
(`best_model.pth`), and a test report with the two-step bias-correction
parameters (`test_bias_correction_report.json`) to `output_dir`. Repeat once per
compartment, changing `target_label` and the paths.

## Inference

```bash
# example: liver
python src/predict_compartment_age.py \
    --checkpoint weights/liver_best_model.pth \
    --correction weights/liver_bias_correction.json \
    --csv ./data/participants.csv \
    --image-dir ./data/images \
    --mask-dir ./data/masks \
    --target-label <INT> \
    --out ./output/liver_predictions.csv
```

Set `--target-label` to the integer label of the corresponding compartment in
your segmentation masks, and repeat for each of the eight compartments.

The output CSV contains, per participant, the chronological age, the corrected
predicted age, and the predicted age gap. The Overall Aging Gap is the
unweighted mean of the eight compartment predicted age gaps (see Methods).

## Released weights

Per-compartment checkpoints and their bias-correction parameter files are in
`weights/`. Each checkpoint is a PyTorch `state_dict` saved under the
`model_state` key and is loaded by `predict_compartment_age.py`. The weights are
trained on UK Biobank imaging data and are released for non-commercial research
reproduction only.

## Data availability

Individual-level UK Biobank imaging and health data are not redistributed in
this repository. They are available to approved researchers through the UK
Biobank Access Management System (https://www.ukbiobank.ac.uk). Derived Overall
Aging Gap and compartment predicted age gaps used in the statistical analyses
will be returned to UK Biobank for use by approved researchers upon publication.

## Citation

If you use this code or the released weights, please cite the manuscript above.
A versioned release of this repository will be archived on Zenodo with a citable
DOI on publication.

## License

See `LICENSE`.
