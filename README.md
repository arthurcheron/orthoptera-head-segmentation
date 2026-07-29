# Orthoptera Head Segmentation — Scripts

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21617087.svg)](https://doi.org/10.5281/zenodo.21617087)

Python scripts for automated 3D segmentation of orthopteran head anatomy
in micro-CT volumes, using [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)
v2. Developed during an M1 AETPF internship (Université
Paris-Saclay) at the Laboratory of Insect Physiology, Faculty of
Agriculture, Kyoto University.

## Trained models

The trained model checkpoints (ModelB, ModelC) are archived separately
on Zenodo, with the full performance summary and citation information:

**[https://doi.org/10.5281/zenodo.21617087](https://doi.org/10.5281/zenodo.21617087)**

## Scripts

| Script | Purpose |
|---|---|
| `convert_specimen.py` | Convert raw NRRD image + segmentation to nnU-Net-ready NIfTI, with label remapping |
| `predict.py` | Run inference with a trained model |
| `calc_dice.py` | Compute per-class Dice score against ground truth |
| `calc_iou.py` | Compute per-class IoU (Jaccard index) against ground truth |
| `sparse_seg.py` | Generate sparse seed segmentations for semi-automatic annotation via 3D Slicer's Grow from Seeds |

## Requirements

- Python 3.9+
- nnU-Net v2.7.0 or compatible
- SimpleITK
- NumPy
- PyTorch (for `predict.py`; CUDA-capable GPU recommended)

## Usage

Each script can be run standalone from the command line. See the
docstring at the top of each `.py` file for detailed usage, arguments,
and examples.

Example:
```bash
python predict.py input_volume.nii.gz output_segmentation.nii.gz \
    --model-folder "ModelB/nnUNetTrainer__nnUNetPlans__3d_fullres"
```

## Citation

If you use these scripts, please cite the associated model archive:

```
Chéron, Arthur. (2026). nnU-Net models for automated 3D anatomical
segmentation of Orthoptera heads. Zenodo.
DOI: 10.5281/zenodo.21617087
```

Please also cite the underlying framework:

> Isensee, F., Jaeger, P.F., Kohl, S.A., Petersen, J., Maier-Hein, K.H.
> (2021). nnU-Net: a self-configuring method for deep learning-based
> biomedical image segmentation. *Nature Methods*, 18(2), 203–211.
> https://doi.org/10.1038/s41592-020-01008-z

## License

MIT License.

## Contact

Arthur Chéron
Laboratory of Insect Physiology, Faculty of Agriculture, Kyoto University
Supervisor: Takahiro Ohde, Assistant Professor


Script development for data conversion, label remapping, and metric
computation was carried out with the assistance of the conversational AI
Claude (Anthropic).
