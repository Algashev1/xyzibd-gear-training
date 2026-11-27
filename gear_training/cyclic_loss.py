"""Pose loss with a shared cyclic tooth index shift across the two rings."""
import numpy as np
import torch
from ultralytics.utils.loss import v8PoseLoss
from ultralytics.utils.ops import xyxy2xywh

TEETH = 8


def cyclic_order():
    tooth = np.arange(TEETH)
    return np.array([np.r_[(tooth + shift) % TEETH, TEETH + (tooth + shift) % TEETH]
                     for shift in range(TEETH)])


class CyclicToothLoss(v8PoseLoss):
    """Accept the least-cost equivalent assignment for each prediction."""

    def __init__(self, model):
        super().__init__(model)
        if tuple(self.kpt_shape) != (16, 3):
            raise ValueError(f"The 16-tooth layout requires kpt_shape [16, 3], found {self.kpt_shape}")
        self.orders = torch.as_tensor(cyclic_order(), device=self.device)

    def calculate_keypoints_loss(self, masks, target_gt_idx, keypoints, batch_idx,
                                 stride_tensor, target_bboxes, pred_kpts):
        if not masks.any():
            return 0, 0
        selected = self._select_target_keypoints(keypoints, batch_idx, target_gt_idx, masks)[masks]
        target_bboxes /= stride_tensor
        stride = stride_tensor.view(1, -1).expand_as(masks)[masks]
        selected[..., :2] /= stride[:, None, None]
        area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
        prediction = pred_kpts[masks]
        with torch.no_grad():
            candidates = selected[:, self.orders, :]
            visible = candidates[..., 2] != 0
            sqdist = ((prediction[:, None, :, :2] - candidates[..., :2]) ** 2).sum(-1)
            denominator = 8 * self.keypoint_loss.sigmas.square() * (area[:, None, :] + 1e-9)
            location = (((1 - torch.exp(-sqdist / denominator)) * visible).sum(-1)
                        / visible.sum(-1).clamp_min(1))
            logits = prediction[:, None, :, 2].expand_as(visible)
            confidence = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, visible.to(logits.dtype), reduction="none").mean(-1)
            choice = (self.hyp.pose * location + self.hyp.kobj * confidence).argmin(-1)
        target = selected[torch.arange(len(selected), device=self.device)[:, None], self.orders[choice]]
        visible = target[..., 2] != 0
        return self.keypoint_loss(prediction, target, visible, area), self.bce_pose(prediction[..., 2], visible.float())


def configure_cyclic_loss(trainer):
    trainer.model.criterion = CyclicToothLoss(trainer.model)
