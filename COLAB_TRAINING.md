# Train Kids Coach in Google Colab

1. Upload `Train_KidsCoach.ipynb` at [Google Colab](https://colab.research.google.com/).
2. Choose **Runtime → Change runtime type → GPU**, then run the notebook in order.
3. When prompted, upload `KidsCoach_Training.zip`.
4. Review the held-out metrics, then download `KidsCoach_Results.zip` from the last cell. Keep a copy outside Colab because runtime files are temporary.

The notebook calls the existing Batch 2 CLI. It uses a maximum of 15 epochs, validation macro F1, early stopping with patience 4, and a conservative CUDA batch size. EMNIST Letters contains both uppercase and lowercase glyphs. The independent evaluation combines the official EMNIST test partition with held-out synthetic shapes. The robustness reports describe synthetic inputs.

## Import the result on Windows

Use the existing CPU environment if available. Run these commands from the local Kids Coach repository root.

```powershell
$py = 'C:\Users\MSI\kct\Scripts\python.exe'
& $py -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)"
```

If PyTorch is missing or the command reports a CUDA build, install the CPU pair from the official wheel index in the same environment:

```powershell
& $py -m pip install 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu' --index-url https://download.pytorch.org/whl/cpu
& $py -m pip check
& $py -c "import torch, torchvision; assert torch.version.cuda is None; print(torch.__version__, torchvision.__version__)"
```

If the existing environment is missing altogether, create it first using `& 'C:\Python312\python.exe' -m venv C:\Users\MSI\kct`, install the CPU pair above, and then install the local app dependencies with `& $py -m pip install -r req.txt` and verify with `& $py -m pip check`.

Extract the output into a new staging directory. Review `metrics.json` before activating the candidate:

```powershell
$staging = Join-Path $PWD ('artifacts\colab-import-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
Expand-Archive -LiteralPath (Join-Path $env:USERPROFILE 'Downloads\KidsCoach_Results.zip') -DestinationPath $staging
$candidate = Join-Path $staging 'models\candidate_quality_cnn_v2.pth'
$report = Join-Path $staging 'artifacts\evaluation\metrics.json'
$metrics = Get-Content -Raw -LiteralPath $report | ConvertFrom-Json
$metrics.overall
$metrics.letters
$metrics.shapes
& $py train_quality_model.py activate --checkpoint $candidate --report $report
```

Activation checks the checkpoint metadata and report SHA-256, then writes `models/quality_cnn_v2.pth`. It preserves the legacy `models/quality_cnn.pth`. Serve the matching Colab reports by setting the report directory before starting the API. The following example uses the local demo SQLite database:

```powershell
New-Item -ItemType Directory -Force artifacts/smoke | Out-Null
$env:KIDS_COACH_DATABASE_URL = 'sqlite:///./artifacts/smoke/kidcoach.db'
$env:KIDS_COACH_EVALUATION_DIR = Split-Path -Parent $report
& $py -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Start Vite with npm.cmd run dev from kid-drawing-coach and open its printed URL. If a previous API occupies port 8000, a separately started Vite frontend may still point to that older process. Confirm `/api/model/status` on port 8000 reports both `loaded` and `evaluation_artifacts_available` as true.
