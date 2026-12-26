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
- Updated evaluation suite with per-subgroup metrics, calibration (ECE/Brier), bootstrap CIs, and ASR.
- Added white-box FGSM/PGD, black-box substitute transferability, poisoning/backdoor, and adaptive text evasion evaluations.
- Generated evaluation, calibration, robustness, and decision-boundary figures plus FP/FN error analysis.
- Added optional OOD zero-shot check and split conformal prediction wrapper.
- Fixed double model-loading in app/app.py default_threshold().
- Replaced hardcoded batch output path with per-request tempfiles and added batch preview table.
- Added question input, 3-tier HITL verdict, signal contributions, preset examples, and adaptive attack templates to Gradio UI.
- Added pytest test suite, Makefile, pinned requirements, and .repomixignore hygiene.
- Completed full AISAML-aligned technical report with embedded figures and verified metrics.
- Updated README.md with reproducible commands and final verified benchmark metrics.
