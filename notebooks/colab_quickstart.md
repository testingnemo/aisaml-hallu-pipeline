# Google Colab Quickstart (Free CPU / T4)

Paste these cells in order into a fresh Colab notebook.

**Cell 1 — upload & unzip the repo** (if you downloaded `aisaml-hallu-pipeline.zip`):
```python
from google.colab import files
uploaded = files.upload()  # choose aisaml-hallu-pipeline.zip
!unzip -q aisaml-hallu-pipeline.zip
%cd aisaml-hallu-pipeline
```

**Cell 2 — install dependencies** (CPU-only, free tier safe):
```python
!pip install -r requirements.txt -q
```

**Cell 3 — build the clean + adversarial datasets**:
```python
!cd src && python data_prep.py --out_dir ../data/processed
```

**Cell 4 — train the multi-signal verifier**:
```python
!cd src && python verifier.py --train --data_dir ../data/processed --model_out ../models/meta_classifier.joblib
```
This step downloads two small open models on first run
(`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` and
`sentence-transformers/all-MiniLM-L6-v2`) — both run fine on CPU or a free
T4 and are cached afterward.

**Cell 5 — run evaluation + ablation**:
```python
!cd src && python evaluate.py --data_dir ../data/processed --model_path ../models/meta_classifier.joblib --report_dir ../reports
```
Pass `--skip_ablation` here if you just want the headline metrics fast; the
full 4-stage ablation retrains the classifier 4 times (features only — the
NLI/embedding models are loaded once and reused) and takes a few minutes on
CPU for this data size.

**Cell 6 — launch the Gradio audit UI** (gives you a public *.gradio.live
link in Colab):
```python
import subprocess, threading
def run_app():
    subprocess.run(["python", "app/app.py"])
threading.Thread(target=run_app, daemon=True).start()
```
Or simply run `!python app/app.py` in its own cell if you don't need the
notebook to stay interactive.

## CPU/T4 memory tips
- `max_seq_len: 256` and the batch sizes in `config.yaml` are already tuned
  for the Colab free tier; lower `nli_batch_size`/`embed_batch_size` further
  if you see OOM warnings on a very constrained runtime.
- `max_rows_per_source` caps how many TruthfulQA/HaluEval items are pulled —
  lower it for an even faster first pass.
