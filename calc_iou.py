#!/usr/bin/env python3
"""
calc_iou.py

Computes the Intersection over Union (IoU / Jaccard index) per
anatomical class between a predicted segmentation and its manually
annotated ground truth.

    IoU = TP / (TP + FP + FN)

Usage
-----
    python calc_iou.py <ground_truth.nii.gz> <prediction.nii.gz> \\
        [--classes "1:Muscles,2:Esophagus,3:Brain,4:Eyes,5:ExCuticle,6:InCuticle"]

If the two volumes do not share the same shape, the prediction is
resampled onto the ground truth's geometry using nearest-neighbor
interpolation (appropriate for label maps).

Note: IoU and Dice are related by IoU = Dice / (2 - Dice) for a single
measurement, but this relationship does NOT hold when averaging across
multiple classes or specimens (the conversion is non-linear). Always
compute the metric you need directly rather than converting an average.
"""

import argparse

import numpy as np
import SimpleITK as sitk

DEFAULT_CLASSES = "1:Muscles,2:Esophagus,3:Brain,4:Eyes,5:ExCuticle,6:InCuticle"


def parse_classes(classes_str: str) -> dict:
    classes = {}
    for pair in classes_str.split(","):
        label, name = pair.split(":")
        classes[int(label)] = name
    return classes


def calc_iou(gt_path: str, pred_path: str, classes: dict) -> None:
    print(f"Ground truth : {gt_path}")
    print(f"Prediction   : {pred_path}")

    gt = sitk.ReadImage(gt_path)
    pred = sitk.ReadImage(pred_path)
    gt_arr = sitk.GetArrayFromImage(gt)
    pred_arr = sitk.GetArrayFromImage(pred)

    if gt_arr.shape != pred_arr.shape:
        print(f"Shape mismatch - GT: {gt_arr.shape}, Pred: {pred_arr.shape}. "
              f"Resampling prediction onto ground truth geometry.")
        pred_resampled = sitk.Resample(
            pred, gt, sitk.Transform(), sitk.sitkNearestNeighbor, 0
        )
        pred_arr = sitk.GetArrayFromImage(pred_resampled)

    print("\n=== IoU score per class ===")
    scores = []
    for label, name in classes.items():
        gt_mask = gt_arr == label
        pred_mask = pred_arr == label
        intersection = np.sum(gt_mask & pred_mask)
        union = np.sum(gt_mask | pred_mask)
        if union == 0:
            print(f"{name}: N/A (absent from both volumes)")
        else:
            iou = intersection / union
            scores.append(iou)
            print(f"{name}: {iou:.4f}")

    if scores:
        print(f"\n=== Global mean IoU: {np.mean(scores):.4f} ===")
    else:
        print("\nNo class present in either volume; cannot compute a mean.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-class IoU between a ground truth "
                    "and a predicted segmentation."
    )
    parser.add_argument("ground_truth", help="Path to the ground truth label map (.nii.gz)")
    parser.add_argument("prediction", help="Path to the predicted segmentation (.nii.gz)")
    parser.add_argument("--classes", default=DEFAULT_CLASSES,
                         help='Class definitions as "label:name,label:name,...". '
                              f'Default: "{DEFAULT_CLASSES}"')
    args = parser.parse_args()

    calc_iou(args.ground_truth, args.prediction, parse_classes(args.classes))


if __name__ == "__main__":
    main()
