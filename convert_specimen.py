#!/usr/bin/env python3
"""
convert_specimen.py

Converts a raw micro-CT image (.nrrd) and its manually annotated
segmentation (label map, .nrrd) into the NIfTI format (.nii.gz)
required by nnU-Net, applying a specimen-specific label remapping.

This script is part of a pipeline for automated 3D anatomical
segmentation of insect heads from micro-CT scans using nnU-Net
(Isensee et al., 2021).

Usage
-----
    python convert_specimen.py \\
        <image.nrrd> <segmentation_label.nrrd> \\
        <output_dir> <case_id> \\
        [--remap "old1:new1,old2:new2,..."]

Example
-------
    python convert_specimen.py \\
        "specimen_01/image cropped.nrrd" \\
        "specimen_01/Segmentation-label.nrrd" \\
        "nnUNet_raw/Dataset001_Insect" case_001 \\
        --remap "1:1,2:2,3:3,4:4,5:5,6:6,7:0"

If --remap is omitted, the identity mapping is used (label X stays X),
except that label 0 is always mapped to 0 (background).

Output
------
    <output_dir>/imagesTr/<case_id>_0000.nii.gz
    <output_dir>/labelsTr/<case_id>.nii.gz

The raw image is resampled onto the geometry of the segmentation
(linear interpolation), while the segmentation itself is preserved
as-is (nearest-neighbor semantics, since it is already a label map).
"""

import argparse
import os
import sys

import numpy as np
import SimpleITK as sitk


def parse_remap(remap_str: str) -> dict:
    """Parse a remap string like '1:1,2:2,7:0' into a dict {old: new}."""
    remapping = {0: 0}
    if not remap_str:
        return remapping
    for pair in remap_str.split(","):
        old, new = pair.split(":")
        remapping[int(old)] = int(new)
    return remapping


def combine_layers(arr: np.ndarray) -> np.ndarray:
    """
    Collapse a multi-layer segmentation export (4D array, one layer
    per segment) into a single 3D label map, in case the file was
    exported by 3D Slicer with segments stored as separate layers
    instead of a flat label map.
    """
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4 and arr.shape[0] <= 10:
        combined = np.zeros(arr.shape[1:], dtype=np.uint8)
        for layer in range(arr.shape[0]):
            mask = arr[layer] > 0
            combined[mask] = arr[layer][mask]
        return combined
    if arr.ndim == 4 and arr.shape[3] <= 10:
        combined = np.zeros(arr.shape[:3], dtype=np.uint8)
        for layer in range(arr.shape[3]):
            mask = arr[:, :, :, layer] > 0
            combined[mask] = arr[:, :, :, layer][mask]
        return combined
    return arr


def convert_specimen(image_path: str, seg_path: str, output_dir: str,
                      case_id: str, remap_str: str = "") -> None:
    remapping = parse_remap(remap_str)

    images_dir = os.path.join(output_dir, "imagesTr")
    labels_dir = os.path.join(output_dir, "labelsTr")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    img = sitk.ReadImage(image_path)
    seg = sitk.ReadImage(seg_path)

    seg_arr = combine_layers(sitk.GetArrayFromImage(seg))

    remapped = np.zeros_like(seg_arr, dtype=np.uint8)
    for old_val, new_val in remapping.items():
        remapped[seg_arr == old_val] = new_val

    seg_out = sitk.GetImageFromArray(remapped)
    seg_out.SetSpacing(seg.GetSpacing())
    seg_out.SetOrigin(seg.GetOrigin())
    seg_out.SetDirection(seg.GetDirection())

    # Resample the raw image onto the segmentation's geometry
    img_resampled = sitk.Resample(
        img, seg, sitk.Transform(), sitk.sitkLinear, 0
    )

    out_image_path = os.path.join(images_dir, f"{case_id}_0000.nii.gz")
    out_label_path = os.path.join(labels_dir, f"{case_id}.nii.gz")

    sitk.WriteImage(img_resampled, out_image_path)
    sitk.WriteImage(seg_out, out_label_path)

    print(f"Image  : {out_image_path}")
    print(f"Label  : {out_label_path}")
    print(f"Remap  : {remapping}")
    print("Conversion done.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a raw NRRD image + segmentation label map "
                    "to nnU-Net-ready NIfTI files with label remapping."
    )
    parser.add_argument("image", help="Path to the raw image (.nrrd)")
    parser.add_argument("segmentation",
                         help="Path to the segmentation label map (.nrrd)")
    parser.add_argument("output_dir",
                         help="nnU-Net raw dataset directory "
                              "(e.g. nnUNet_raw/Dataset001_Insect)")
    parser.add_argument("case_id",
                         help="Case identifier (e.g. specimen_001)")
    parser.add_argument("--remap", default="",
                         help='Label remapping, e.g. "1:1,2:2,7:0". '
                              "If omitted, identity mapping is used "
                              "(label 0 always maps to 0).")
    args = parser.parse_args()

    if not os.path.isfile(args.image):
        sys.exit(f"Error: image file not found: {args.image}")
    if not os.path.isfile(args.segmentation):
        sys.exit(f"Error: segmentation file not found: {args.segmentation}")

    convert_specimen(args.image, args.segmentation, args.output_dir,
                      args.case_id, args.remap)


if __name__ == "__main__":
    main()
