# Project Artifact Summary

## Push Status

These files are **committed locally** in Git commit `9dfbc99`, but they were **not pushed to GitHub yet** because `git push` failed on authentication.

## Best Model For App / Demo

This is the main fine-tuned YOLO model that produced the accepted metrics:

- Model: `outputs/training_runs_soccana_ball_focus_v2/best/weights/best.pt`
- Bundle zip: `outputs/model_exports/soccana_ball_focus_v2_best_bundle.zip`

### Metrics for this model

- all: `P=0.850 R=0.801 mAP50=0.835`
- Player: `P=0.924 R=0.915 mAP50=0.951`
- Ball: `P=0.761 R=0.655 mAP50=0.681`
- Referee: `P=0.864 R=0.833 mAP50=0.873`

### Evaluation files for this model

- `outputs/evaluation/ball_focus_best_official_test.json`
- `outputs/evaluation/ball_focus_v2_app_fullframe_test.json`
- `outputs/evaluation/tiled_ball_full_test.json`

### Confusion matrix files for this model

- `outputs/evaluation/confusion_matrices/ball_focus_best/confusion_matrix.png`
- `outputs/evaluation/confusion_matrices/ball_focus_best/confusion_matrix_normalized.png`
- `outputs/evaluation/confusion_matrices/ball_focus_best/P_curve.png`
- `outputs/evaluation/confusion_matrices/ball_focus_best/R_curve.png`
- `outputs/evaluation/confusion_matrices/ball_focus_best/PR_curve.png`
- `outputs/evaluation/confusion_matrices/ball_focus_best/F1_curve.png`

### Sample validation images

- `outputs/evaluation/confusion_matrices/ball_focus_best/val_batch0_labels.jpg`
- `outputs/evaluation/confusion_matrices/ball_focus_best/val_batch0_pred.jpg`
- `outputs/evaluation/confusion_matrices/ball_focus_best/val_batch1_labels.jpg`
- `outputs/evaluation/confusion_matrices/ball_focus_best/val_batch1_pred.jpg`
- `outputs/evaluation/confusion_matrices/ball_focus_best/val_batch2_labels.jpg`
- `outputs/evaluation/confusion_matrices/ball_focus_best/val_batch2_pred.jpg`

## Official Configs Kept

### Raw baseline path

- Dataset config: `configs/soccana_raw.yaml`
- Training config: `configs/training_soccana_raw.yaml`

### Best-performing path

- Dataset config: `configs/soccana_ball_focus_best.yaml`
- Training config: `configs/training_soccana_ball_focus_best.yaml`
- Inference config: `configs/inference_soccana_best.yaml`

## Raw Baseline Model Status

There is **no raw trained checkpoint present** in `outputs/` right now.

That means:

- there is **no raw `.pt` model file** currently committed
- there is **no raw confusion matrix image** currently committed
- only the raw baseline configs are present

Raw baseline note:

- `outputs/evaluation/confusion_matrices/raw_baseline/README.md`

## Other Fine-Tuned YOLO Checkpoints Present Locally

These exist in the repo locally:

- `outputs/training_runs_soccana_ball_focus_v1/best/weights/best.pt`
- `outputs/training_runs_soccana_ball_focus_v2/best/weights/best.pt`
- `outputs/training_runs_soccana_ball_focus_v3_proto20/best2/weights/best.pt`
- `outputs/training_runs_soccana_ball_focus_p2_warmstart_proto20/soccana_ball_focus_v2_yolov8s_p2_warmstart/weights/best.pt`
- `outputs/training_runs_soccana_ball_only_v1_proto20_fixed/yolov8s/weights/best.pt`
- `outputs/training_runs_soccana_ball_only_v1_proto20_fixed/yolov8s2/weights/best.pt`
- `outputs/training_runs_soccana_weighted_v2_quick50/yolov8s3/weights/best.pt`
- `outputs/training_runs_soccana_weighted_v2_quick50/yolov8s4/weights/best.pt`
- `outputs/training_runs_soccana_weighted_v2_quick50/yolov8s5/weights/best.pt`

The one intended for use is:

- `outputs/training_runs_soccana_ball_focus_v2/best/weights/best.pt`

## What Is Already Included In The Local Commit

The local commit includes:

- the best fine-tuned YOLO `.pt` model
- the zipped export bundle
- the main evaluation JSON files
- the best confusion matrix images
- the cleaned official configs

## What Still Needs To Be Done

To get everything onto GitHub, run a successful authenticated push:

```bash
git push https://BlazeWild@github.com/BlazeWild/construction-ppe-compliance.git main
```

When prompted:

- Username: `BlazeWild`
- Password: use your GitHub Personal Access Token
