#!/usr/bin/env python3
"""
predict.py

Runs nnU-Net inference on a single 3D image, producing an automated
multi-class anatomical segmentation.

This script is part of a pipeline for automated 3D anatomical
segmentation of insect heads from micro-CT scans using nnU-Net v2
(Isensee et al., 2021).

Usage
-----
    python predict.py <input_image.nii.gz> <output_segmentation.nii.gz> \\
        --model-folder <path_to_nnUNetTrainer_folder> \\
        [--checkpoint checkpoint_best.pth] [--fold 0] [--cpu]

Example
-------
    python predict.py specimen_0000.nii.gz specimen_pred.nii.gz \\
        --model-folder "nnUNet_results/Dataset009_AllLoxo/nnUNetTrainer__nnUNetPlans__3d_fullres"

Notes
-----
- The model folder must follow the standard nnU-Net results structure:
    <model_folder>/dataset.json
    <model_folder>/plans.json
    <model_folder>/fold_<N>/checkpoint_best.pth
- Use --cpu (equivalent to perform_everything_on_device=False) if you
  encounter GPU memory errors or driver timeout crashes on very large
  volumes -- inference will be slower but more stable.
"""

import argparse
import os
import sys

import numpy as np
import SimpleITK as sitk
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


def predict(input_file: str, output_file: str, model_folder: str,
            checkpoint_name: str = "checkpoint_best.pth",
            fold: int = 0, use_cpu_fallback: bool = False) -> None:

    print(f"Input        : {input_file}")
    print(f"Output       : {output_file}")
    print(f"Model folder : {model_folder}")

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=not use_cpu_fallback,
        device=torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu"),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )

    predictor.initialize_from_trained_model_folder(
        model_folder,
        use_folds=(fold,),
        checkpoint_name=checkpoint_name,
    )

    img_ref = sitk.ReadImage(input_file)
    result = predictor.predict_single_npy_array(
        sitk.GetArrayFromImage(img_ref)[np.newaxis].astype(np.float32),
        {"spacing": list(reversed(img_ref.GetSpacing()))},
        None,
        None,
        False,
    )

    out = sitk.GetImageFromArray(result.astype(np.uint8))
    out.CopyInformation(img_ref)
    sitk.WriteImage(out, output_file)

    print(f"Segmentation saved: {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run nnU-Net inference on a single 3D image."
    )
    parser.add_argument("input_file", help="Path to the input image (.nii.gz)")
    parser.add_argument("output_file", help="Path to save the predicted segmentation (.nii.gz)")
    parser.add_argument("--model-folder", required=True,
                         help="Path to the nnUNetTrainer results folder "
                              "(containing dataset.json, plans.json, fold_X/)")
    parser.add_argument("--checkpoint", default="checkpoint_best.pth",
                         help="Checkpoint filename (default: checkpoint_best.pth)")
    parser.add_argument("--fold", type=int, default=0, help="Fold to use (default: 0)")
    parser.add_argument("--cpu", action="store_true",
                         help="Force intermediate results to be moved to CPU/RAM "
                              "instead of kept on GPU (slower, but more stable on "
                              "large volumes or unstable GPU drivers)")
    args = parser.parse_args()

    if not os.path.isfile(args.input_file):
        sys.exit(f"Error: input file not found: {args.input_file}")
    if not os.path.isdir(args.model_folder):
        sys.exit(f"Error: model folder not found: {args.model_folder}")

    predict(args.input_file, args.output_file, args.model_folder,
            args.checkpoint, args.fold, args.cpu)


if __name__ == "__main__":
    main()
