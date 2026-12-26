# Ablation Study

| Stage | #Features | Val F1 | Threshold | Test Acc | Test Prec | Test Recall | Test F1 | Test ROC-AUC | ADR | ASR |
|---|---|---|---|---|---|---|---|---|---|---|
| NLI-only | 4 | 0.795 | 0.37 | 0.809 | 0.840 | 0.767 | 0.801 | 0.837 | 0.736 | 0.264 |
| +Consistency | 6 | 0.800 | 0.30 | 0.804 | 0.804 | 0.804 | 0.804 | 0.855 | 0.741 | 0.259 |
| +Heuristics | 11 | 0.873 | 0.39 | 0.857 | 0.826 | 0.906 | 0.864 | 0.931 | 1.000 | 0.000 |
| Full Meta-Classifier | 12 | 0.876 | 0.30 | 0.860 | 0.833 | 0.903 | 0.867 | 0.933 | 1.000 | 0.000 |
