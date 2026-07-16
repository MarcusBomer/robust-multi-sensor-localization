"""Keypoint masking for dynamic objects (geometry + optional YOLO boxes)."""

from __future__ import annotations

import cv2
import numpy as np


def mask_image_from_boxes(
    shape_hw: tuple[int, int],
    boxes_xyxy: np.ndarray,
    *,
    expand_px: int = 0,
) -> np.ndarray:
    """Build uint8 mask (255 = keep, 0 = reject) excluding rectangular regions.

    Parameters
    ----------
    shape_hw :
        ``(H, W)`` image shape.
    boxes_xyxy :
        ``(N, 4)`` with ``x1, y1, x2, y2`` in pixel coordinates (float or int).
    expand_px :
        Dilate each box symmetrically by this many pixels.
    """
    h, w = shape_hw
    mask = np.full((h, w), 255, dtype=np.uint8)
    if boxes_xyxy.size == 0:
        return mask
    for row in boxes_xyxy.reshape(-1, 4):
        x1, y1, x2, y2 = [float(x) for x in row]
        x1 -= expand_px
        y1 -= expand_px
        x2 += expand_px
        y2 += expand_px
        xi1 = int(max(0, np.floor(x1)))
        yi1 = int(max(0, np.floor(y1)))
        xi2 = int(min(w - 1, np.ceil(x2)))
        yi2 = int(min(h - 1, np.ceil(y2)))
        if xi2 >= xi1 and yi2 >= yi1:
            mask[yi1 : yi2 + 1, xi1 : xi2 + 1] = 0
    return mask


def filter_keypoints_by_mask(
    keypoints: list[cv2.KeyPoint],
    mask_keep: np.ndarray,
) -> tuple[list[cv2.KeyPoint], list[int]]:
    """Return keypoints whose integer coordinates lie on ``mask_keep > 0``.

    Returns
    -------
    filtered, indices :
        Subset of keypoints and their original indices (for descriptor rows).
    """
    kept: list[cv2.KeyPoint] = []
    idxs: list[int] = []
    h, w = mask_keep.shape[:2]
    for i, kp in enumerate(keypoints):
        u, v = int(round(kp.pt[0])), int(round(kp.pt[1]))
        if 0 <= u < w and 0 <= v < h and int(mask_keep[v, u]) > 0:
            kept.append(kp)
            idxs.append(i)
    return kept, idxs
