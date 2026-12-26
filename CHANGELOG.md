# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

- Fixed train/val/test pair leakage with group splitting and filtered degenerate TQA contexts.
- Documented HaluEval/TruthfulQA label-noise and length-confounding audit.
- Rebuilt adversarial_test.csv with deduplicated facts, varied templates, and label=0 hard negatives.
- Added length-matched HaluEval control slice to test for length confounding.
