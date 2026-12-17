# Dental Radiography Classification with Vision Transformers

Work of my undergraduate thesis for my B.Sc. in Information Systems at the Federal University of Uberlândia (UFU), expected Feb 2027.

This is an ablation study over the public notebook [Dental X-ray Classification Transfer Learning](https://www.kaggle.com/code/dipuk0506/dental-x-ray-classification-transfer-learning/notebook), where I applied training techniques such as data augmentation and class-imbalance handling are tested one variable at a time, with fixed seeds and validation macro-F1 as the main metric.

- **Task:** 5-class classification of dental X-rays (Cavity, Fillings, Impacted Tooth, Implant, Normal).
- **Model:** `vit_tiny_patch16_224` (timm), fine-tuned with transfer learning.
- **Data:** [Dental Radiography (More balanced subset)](https://www.kaggle.com/code/dipuk0506/dental-radiography-more-balanced-subset/notebook), derived from [Dental Radiography Segmentation](https://www.kaggle.com/datasets/abbasseifossadat/dental-radiography-segmentation) and, originally, [Dental Radiography](https://www.kaggle.com/datasets/imtkaggleteam/dental-radiography). 6,788 training, 840 validation and 758 test images.
- **Stack:** Python · PyTorch 1.12 (CUDA 11.3) · timm · scikit-learn · pandas · matplotlib · seaborn

**Status:** in progress.

## Why ViT-Tiny
Training runs on a GTX 1660 SUPER with 6 GB of VRAM, where the original notebook's `vit_large` runs out of memory. To fit, the project uses `vit_tiny_patch16_224`, batch size 2 with gradient accumulation (15 steps), mixed precision (AMP) and gradient checkpointing.

## Repository structure
- `dental-x-ray-classification-transfer-learning.ipynb`: the full pipeline (data loading, training, evaluation and experiment logging).
- `results/new-results/experiments_log.csv`: one row per run, with seed, validation/test macro-F1 and per-class recall.
- `results/new-results/<epochs>/<run>/seed<N>/`: training history, confusion matrix and loss/accuracy curves for each run.
- `results/previous-results/`: early runs, before the current protocol.

## How to run
Dependencies are pinned with pip-tools: edit `requirements.in`, then `pip-compile requirements.in -o requirements-windows.txt` and `pip-sync requirements-windows.txt`. The notebook expects the dataset at `./original-dataset`.

## Results
<after the defense>