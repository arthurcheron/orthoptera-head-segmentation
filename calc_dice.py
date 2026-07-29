#!/usr/bin/env python3
"""
calc_dice.py

Computes the Dice Similarity Coefficient (DSC) per anatomical class
between a predicted segmentation and its manually annotated ground
truth.

    DSC = (2 x TP) / (2 x TP + FP + FN)

Usage
-----
    python calc_dice.py <ground_truth.nii.gz> <prediction.nii.gz> \\
        [--classes "1:Muscles,2:Esophagus,3:Brain,4:Eyes,5:ExCuticle,6:InCuticle"]

If the two volumes do not share the same shape, the prediction is
resampled onto the ground truth's geometry using nearest-neighbor
interpolation (appropriate for label maps).
"""

import argparse
import sys

import numpy as np
import SimpleITK as sitk

DEFAULT_CLASSES = "1:Muscles,2:Esophagus,3:Brain,4:Eyes,5:ExCuticle,6:InCuticle"


def parse_classes(classes_str: str) -> dict:
    classes = {}
    for pair in classes_str.split(","):
        label, name = pair.split(":")
        classes[int(label)] = name
    return classes


def calc_dice(gt_path: str, pred_path: str, classes: dict) -> None:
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

    print("\n=== Dice score per class ===")
    scores = []
    for label, name in classes.items():
        gt_mask = gt_arr == label
        pred_mask = pred_arr == label
        intersection = np.sum(gt_mask & pred_mask)
        total = np.sum(gt_mask) + np.sum(pred_mask)
        if total == 0:
            print(f"{name}: N/A (absent from both volumes)")
        else:
            dice = 2 * intersection / total
            scores.append(dice)
            print(f"{name}: {dice:.4f}")

    if scores:
        print(f"\n=== Global mean Dice: {np.mean(scores):.4f} ===")
    else:
        print("\nNo class present in either volume; cannot compute a mean.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-class Dice score between a ground truth "
                    "and a predicted segmentation."
    )
    parser.add_argument("ground_truth", help="Path to the ground truth label map (.nii.gz)")
    parser.add_argument("prediction", help="Path to the predicted segmentation (.nii.gz)")
    parser.add_argument("--classes", default=DEFAULT_CLASSES,
                         help='Class definitions as "label:name,label:name,...". '
                              f'Default: "{DEFAULT_CLASSES}"')
    args = parser.parse_args()

    calc_dice(args.ground_truth, args.prediction, parse_classes(args.classes))


if __name__ == "__main__":
    main()
