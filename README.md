# Kids Coach · Visual Recognition & Model Training

This foundation snapshot provides mouse, touch and MediaPipe camera drawing with independent strokes. Mouse and touch remain available with the camera off. The camera supports point, pinch and continuous modes, calibration and tracking diagnostics.

## Run locally

Use Python 3.12, a CPU PyTorch/torchvision pair and the packages in `req.txt`, plus Node.js 22 or newer. See `COLAB_TRAINING.md` for Python setup and model activation.

With your Python environment active, run these from the repository root:

```powershell
New-Item -ItemType Directory -Path local -Force | Out-Null
$env:KIDS_COACH_DATABASE_URL = 'sqlite:///./local/kidcoach.db'
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Use your existing database URL instead if you have saved attempts there. In a second terminal:

```powershell
Set-Location kid-drawing-coach
npm ci
npm run dev
```

Open the URL printed by Vite. The bundled checkpoint and evaluation report use architecture v1 and preprocessing v2. Confirm the match at `/api/model/status`. Vision Lab shows actual preprocessing, layer activations, predictions, saliency and the saved report. This snapshot's numeric attempt score is the classifier's target probability scaled to 100, retained for compatibility. Drawing quality and interaction scoring arrive in Increment 2. Historical attempts are readable.

```powershell
python -m unittest discover -s tests -v
Push-Location kid-drawing-coach
npm run test:strokes
npm run build
Pop-Location
```
