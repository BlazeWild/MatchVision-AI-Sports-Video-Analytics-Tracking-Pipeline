"""Custom Ultralytics trainer with class-weighted detection loss.

This adds per-class weighting to the classification loss term so minority classes
can receive higher penalty when misclassified.
"""

from __future__ import annotations

import logging
from typing import Sequence

import torch

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import make_anchors, v8DetectionLoss

LOGGER = logging.getLogger(__name__)


class ClassWeightedV8DetectionLoss(v8DetectionLoss):
    """v8 detection loss with per-class weights on BCE classification term."""

    def __init__(self, model, class_weights: Sequence[float], tal_topk: int = 10):
        super().__init__(model=model, tal_topk=tal_topk)
        weights = torch.tensor(list(class_weights), dtype=torch.float32, device=self.device)
        if weights.numel() != self.nc:
            raise ValueError(
                f"class_weights length ({weights.numel()}) must equal number of classes ({self.nc})."
            )

        # Normalize to mean=1 to preserve rough loss scale stability.
        weights = weights / weights.mean().clamp(min=1e-6)
        self.class_weights = weights.view(1, 1, -1)

        LOGGER.info("Using class-weighted detection loss with normalized weights=%s", weights.tolist())

    def __call__(self, preds, batch):
        """Calculate weighted sum of box/cls/dfl loss multiplied by batch size."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pred boxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Weighted classification loss
        cls_loss = self.bce(pred_scores, target_scores.to(dtype))
        cls_loss = cls_loss * self.class_weights
        loss[1] = cls_loss.sum() / target_scores_sum

        # Box + DFL
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes,
                target_scores,
                target_scores_sum,
                fg_mask,
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return loss.sum() * batch_size, loss.detach()


class ClassWeightedDetectionModel(DetectionModel):
    """Detection model that injects class-weighted criterion."""

    def __init__(self, cfg="yolov8n.yaml", ch=3, nc=None, verbose=True, class_weights=None):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self._class_weights = class_weights

    def init_criterion(self):
        if getattr(self, "end2end", False):
            return super().init_criterion()
        if self._class_weights is None:
            return super().init_criterion()
        return ClassWeightedV8DetectionLoss(self, class_weights=self._class_weights)


class ClassWeightedDetectionTrainer(DetectionTrainer):
    """Custom trainer wrapper for class-weighted loss."""

    CLASS_WEIGHTS: list[float] | None = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = ClassWeightedDetectionModel(
            cfg or self.args.model,
            nc=self.data["nc"],
            verbose=verbose and RANK == -1,
            class_weights=self.CLASS_WEIGHTS,
        )
        if weights:
            model.load(weights)
        return model
