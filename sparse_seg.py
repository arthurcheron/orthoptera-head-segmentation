#!/usr/bin/env python3
"""
sparse_seg.py

Generates a sparse version of a predicted segmentation, keeping only
one slice out of every N along the coronal and/or sagittal planes.

This is the first step of a semi-automatic annotation workflow: rather
than manually annotating a new specimen from scratch, the current
model's prediction is thinned out into a sparse set of seed slices,
which the user then corrects in 3D Slicer before using "Grow from
Seeds" to interpolate a complete, corrected segmentation for the
whole volume. This substantially reduces manual annotation time for
new specimens.

Usage
-----
    python sparse_seg.py <input_segmentation.nii.gz> <output_sparse.nii.gz> \\
        [--step 10] [--axes coronal,sagittal]

Example
-------
    python sparse_seg.py specimen_pred.nii.gz specimen_sparse.nii.gz --step 10

Notes
-----
Axis convention (SimpleITK array indexing, z-y-x order after
GetArrayFromImage):
    axis 0 (array dim 0) = axial   (z)
    axis 1 (array dim 1) = coronal (y)
    axis 2 (array dim 2) = sagittal (x)
"""

import argparse
import os
import sys

import numpy as np
import SimpleITK as sitk

AXIS_MAP = {"axial": 0, "coronal": 1, "sagittal": 2}


def sparse_seg(input_file: str, output_file: str, step: int, axes: list) -> None:
    img = sitk.ReadImage(input_file)
    arr = sitk.GetArrayFromImage(img)

    sparse_arr = np.zeros_like(arr)

    for axis_name in axes:
        axis = AXIS_MAP[axis_name]
        n_slices = arr.shape[axis]
        for idx in range(0, n_slices, step):
            slicer = [slice(None)] * arr.ndim
            slicer[axis] = idx
            sparse_arr[tuple(slicer)] = arr[tuple(slicer)]

    out = sitk.GetImageFromArray(sparse_arr)
    out.CopyInformation(img)

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    sitk.WriteImage(out, output_file)

    print(f"Sparse segmentation saved: {output_file}")
    print(f"Step: 1 slice every {step}, axes: {', '.join(axes)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a sparse segmentation (seed slices only) "
                    "from a full predicted segmentation, for use with "
                    "3D Slicer's Grow from Seeds tool."
    )
    parser.add_argument("input_file", help="Path to the full predicted segmentation (.nii.gz)")
    parser.add_argument("output_file", help="Path to save the sparse segmentation (.nii.gz)")
    parser.add_argument("--step", type=int, default=10,
                         help="Keep one slice every N slices (default: 10)")
    parser.add_argument("--axes", default="coronal,sagittal",
                         help="Comma-separated list of axes to keep seed slices on: "
                              "axial, coronal, sagittal (default: coronal,sagittal)")
    args = parser.parse_args()

    if not os.path.isfile(args.input_file):
        sys.exit(f"Error: input file not found: {args.input_file}")

    axes = [a.strip().lower() for a in args.axes.split(",")]
    invalid = [a for a in axes if a not in AXIS_MAP]
    if invalid:
        sys.exit(f"Error: invalid axis name(s) {invalid}. "
                 f"Valid options: {list(AXIS_MAP.keys())}")

    sparse_seg(args.input_file, args.output_file, args.step, axes)


if __name__ == "__main__":
    main()
