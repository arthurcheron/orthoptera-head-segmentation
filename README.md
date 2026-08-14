# nnU-Net models for automated 3D anatomical segmentation of Orthoptera heads

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21617087.svg)](https://doi.org/10.5281/zenodo.21617087)

## Description

These models perform automated multi-class segmentation of six anatomical
structures in micro-CT volumes of orthopteran heads: Muscles, Esophagus,
Brain, Eyes, External Cuticle (ExCuticle), and Internal Cuticle (InCuticle).

Two models are provided, corresponding to two different training strategies
applied to the same final dataset (20 specimens: 8 *Gryllus bimaculatus*,
6 *Loxoblemmus equestris*, 6 *Loxoblemmus doenitzi*):

- **ModelB** — Sequential fine-tuning strategy. A base model was trained
  from scratch on *G. bimaculatus* specimens, then progressively
  fine-tuned on *L. equestris* and finally on *L. doenitzi* specimens.
- **ModelC** — Simultaneous from-scratch training on all three species
  combined from the start (no fine-tuning steps).

Both models achieve comparable performance (global Dice ≈ 0.77), with no
statistically significant difference between the two strategies (paired
Wilcoxon signed-rank test, n = 24, p = 0.243).

## Species covered

- *Gryllus bimaculatus*
- *Loxoblemmus equestris*
- *Loxoblemmus doenitzi*

Preliminary qualitative testing also suggests reasonable generalization to
morphologically atypical individuals (strong sexual dimorphism, gene
knockdown phenotype), though this has not been formally quantified due to
the absence of ground truth for those specimens.

## Requirements

- nnU-Net v2.7.0 or compatible
- Python 3.9+
- PyTorch (CUDA-capable GPU strongly recommended for training; inference
  can run on CPU but will be slower)

## Usage

1. Install nnU-Net v2 following the official documentation.
2. Place the model folder (e.g. `ModelB/`) inside your `nnUNet_results`
   directory, following the standard nnU-Net folder structure:
   ```
   nnUNet_results/DatasetXXX_Name/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_best.pth
   ```
3. Run inference using `nnUNetv2_predict` or the `nnUNetPredictor` Python
   API, pointing to the model folder. A ready-to-use prediction script is
   provided (`predict.py`, see below).

### Example (Python API)

```bash
python predict.py input_volume.nii.gz output_segmentation.nii.gz \
    --model-folder "ModelB/nnUNetTrainer__nnUNetPlans__3d_fullres"
```

## Files included (per model)

| File | Description |
|---|---|
| `checkpoint_best.pth` | Trained model weights |
| `dataset.json` | Class definitions |
| `plans.json` | Network architecture and preprocessing configuration |
| `dataset_fingerprint.json` | Dataset statistics used for normalization |

## Associated scripts

The following Python scripts (available in the companion GitHub
repository) were used throughout this project and are provided for
reproducibility:

| Script | Purpose |
|---|---|
| `convert_specimen.py` | Convert raw NRRD image + segmentation to nnU-Net-ready NIfTI, with label remapping |
| `predict.py` | Run inference with a trained model |
| `calc_dice.py` | Compute per-class Dice score against ground truth |
| `calc_iou.py` | Compute per-class IoU (Jaccard index) against ground truth |
| `sparse_seg.py` | Generate sparse seed segmentations for semi-automatic annotation via 3D Slicer's Grow from Seeds |

GitHub repository: [https://github.com/arthurcheron/orthoptera-head-segmentation]

## Training data

Specimens were stained with 1% Lugol's solution (I₂) for 48 hours and
scanned via X-ray micro-computed tomography (voxel size 0.0015–0.0044s mm
depending on species/specimen), following a protocol adapted from
Yoneda et al. (2025).

Scanners used:
- VoxelWorks VWHTA-23003 (Kyoto University), 80 kV, 100 µA
- Bruker SKYSCAN 1272 (National Institute for Basic Biology), 50 kV, 80 µA

## Performance summary

### Global mean Dice (4 validation specimens)

| Model | *G. bimaculatus* | *L. equestris* | *L. doenitzi* | Global |
|---|---|---|---|---|
| ModelB | 0.76 | 0.79 | 0.77 | 0.7715 |
| ModelC | 0.75 | 0.79 | 0.77 | 0.7664 |

### Dice by anatomical class (validation set, ModelB)

| Class | Dice |
|---|---|
| Muscles | 0.85 |
| Esophagus | 0.80 |
| Brain | 0.86 |
| Eyes | 0.94 |
| ExCuticle | 0.71 |
| InCuticle | 0.47 |

InCuticle (internal cuticle) remains the most challenging class across all
model versions, likely due to its thinness (sometimes below voxel
resolution) and textural similarity to adjacent muscle tissue.

### Zero-shot generalization beyond Orthoptera (qualitative)

ModelB was also tested, without any retraining, on micro-CT volumes of
*Camponotus pennsylvanicus* (Hymenoptera) and *Coniopteryx pygmaea*
(Neuroptera). Muscle and cuticle tissue were partially recognized
throughout the body, while positionally specific structures (brain, eyes,
esophagus) were not correctly localized, indicating that generalization
beyond Orthoptera is primarily texture-driven rather than position-driven.

## Citation

If you use these models, please cite:


CHÉRON, Arthur; MORITA, Shinichi; MORIMOTO, Naoki; OHDE, Takahiro. A
Generalizable Deep Learning Model for Automated 3D Segmentation of
Orthopteran Head Anatomy in Micro-CT. bioRxiv. 2026. Available from
DOI: [https://doi.org/10.64898/2026.08.12.744546](https://doi.org/10.64898/2026.08.12.744546)

The trained models are archived separately on Zenodo:
DOI: 10.5281/zenodo.21617087

Please also cite the underlying framework:

ISENSEE, Fabian; JAEGER, Paul F.; KOHL, Simon A. A.; PETERSEN, Jens; MAIER-
HEIN, Klaus H. nnU-Net: a self-configuring method for deep learning-based biomed-
ical image segmentation. Nature Methods. 2021, vol. 18, pp. 203–211. Available from
DOI: 10.1038/s41592-020-01008-z


## License

This work is licensed under CC BY 4.0. You are free to share and adapt
this material for any purpose, provided appropriate credit is given.

## Contact

Arthur Chéron arthur.chrn[.a.t.]gmail.com
Intern in Laboratory of Insect Physiology, Department of Applied Biosciences, Graduate School of Agriculture, Kyoto University.
Supervisor: Takahiro Ohde, Assistant Professor ohde.nu[.a.t.]gmail.com


Python script development for data conversion, label remapping, and
metric computation was carried out with the assistance of the
conversational AI Claude (Anthropic).
