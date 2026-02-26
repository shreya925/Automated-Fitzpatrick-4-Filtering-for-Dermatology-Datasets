# fitzpatrick_classifier/__init__.py
"""
Lesion-Robust Fitzpatrick Skin Tone Classifier
================================================
A fairness-aware dermatological skin tone estimation pipeline using
Inception-v3 with lesion suppression preprocessing.

Modules:
  data/dataset.py        - Dataset, transforms, lesion suppression
  models/inception_skin.py - Model architecture
  training/losses.py     - Loss functions
  training/trainer.py    - Training loop
  evaluation/evaluator.py - Metrics, fairness analysis, ablation
  train.py               - Main entrypoint
"""
__version__ = "1.0.0"
