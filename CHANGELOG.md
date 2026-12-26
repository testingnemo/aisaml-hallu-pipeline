# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

- Fixed train/val/test pair leakage with group splitting and filtered degenerate TQA contexts.
- Documented HaluEval/TruthfulQA label-noise and length-confounding audit.
- Rebuilt adversarial_test.csv with deduplicated facts, varied templates, and label=0 hard negatives.
- Added length-matched HaluEval control slice to test for length confounding.
- Added Unicode sanitization and upgraded numeric/entity mismatch heuristics.
- Added internal context-contradiction signal, optional question-aware verification, and max-risk sentence pooling.
- Retrained and calibrated meta-classifier on leakage-free splits with val-tuned HITL triage thresholds.
- Added feature-space PGD adversarial training and unseen-attack-family holdout comparison.
