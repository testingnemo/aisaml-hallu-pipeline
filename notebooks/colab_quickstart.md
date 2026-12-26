# Google Colab Quickstart (Free CPU / T4)

Paste these cells in order into a fresh Colab notebook.

**Cell 1 — clone or upload the repo** (if uploading `aisaml-hallu-pipeline.zip`):
```python
from google.colab import files
uploaded = files.upload()  # choose aisaml-hallu-pipeline.zip
!unzip -q aisaml-hallu-pipeline.zip
%cd aisaml-hallu-pipeline
```

**Cell 2 — install dependencies** (CPU-only or Colab T4 safe):
```python
!pip install -r requirements.txt -q
```

**Cell 3 — build the leakage-free clean + balanced adversarial datasets**
(also builds `halueval_length_matched.csv`):
```python
!python src/data_prep.py --out_dir data/processed
```

**Cell 4 — train & calibrate the multi-signal verifier (val-only tuning)**
Pass `--cache_dir /content/feat_cache` to reuse extracted features across runs:
```python
!python src/verifier.py --train --data_dir data/processed \
    --model_out models/meta_classifier.joblib \
    --val_report_out reports/val_model_selection.json \
    --cache_dir /content/feat_cache \
    --run_lofo
```
First run downloads two open-source models (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
and `sentence-transformers/all-MiniLM-L6-v2`) and caches them locally. GPU (T4) is
detected automatically when available.

**Cell 5 — run full evaluation, AISAML security suite, figures & OOD/conformal check**:
```python
!python src/evaluate.py --data_dir data/processed \
    --model_path models/meta_classifier.joblib \
    --out_dir reports \
    --cache_dir /content/feat_cache
```
Optional fast flags: `--skip_ablation`, `--skip_security`, `--skip_ood`.

**Cell 6 — run the automated test suite**:
```python
!pytest -v
```

**Cell 7 — launch the Gradio audit UI**:
```python
import subprocess, threading
def run_app():
    subprocess.run(["python", "app/app.py"])
threading.Thread(target=run_app, daemon=True).start()
```
Or simply run `!python app/app.py` in its own cell if you don't need the
notebook to stay interactive.
