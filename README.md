# NeuroTrace · Kids Coach
## Launch on Windows
From the repository root, run:
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
```

The launcher uses `C:\Users\MSI\kct\Scripts\python.exe` with CPU PyTorch and the installed Vite dependencies. It checks the database, verifies the active model and report, and prints the frontend URL, API docs URL, process IDs, and log directory. Default ports are 5173 and 8000. Occupied ports are skipped. Existing processes are left running.

Requirements are Python 3.12, the packages in `req.txt`, CPU PyTorch/torchvision, and Node.js 22 or newer with the frontend dependencies installed. See [COLAB_TRAINING.md](COLAB_TRAINING.md) for CPU environment setup. Run `npm.cmd ci` from `kid-drawing-coach` only when frontend dependencies need to be restored.

Set `KIDS_COACH_DATABASE_URL` to choose an existing database. The default is local MySQL. If the MySQL port is offline and no override is set, the launcher uses the existing `artifacts/smoke/kidcoach.db` SQLite file when present. Browser access defaults to loopback origins. For a separately hosted frontend, set `KIDS_COACH_CORS_ORIGINS` to the comma-separated exact origins.

## Current model and application
React and TypeScript capture pointer and MediaPipe hand strokes. FastAPI uses the same PyTorch CNN architecture and preprocessing contract as training. The geometric rubric and interaction analysis run independently. SQLAlchemy stores attempt history in MySQL or SQLite. Vision Lab shows the actual tensors, gradients, and digest-matched reports.

The activated Colab checkpoint uses architecture v1 and preprocessing v2 (28 × 28, float32, white ink on black). The epoch 5 checkpoint scored **93.76% accuracy**, **93.76% balanced accuracy**, and **93.66% macro F1** across 24,000 held-out examples. Accuracy was 92.81% on EMNIST Letters and 99.97% on synthetic shapes. EMNIST merges uppercase and lowercase variants. The report’s expected calibration error was 0.69 percentage points. The synthetic rejection cutoff accepted 76.38% of scribbles and 62.13% of incomplete examples. These results do not establish performance on children’s webcam drawings.

See `artifacts/evaluation/` for per-class results, calibration, and robustness. [DEMO_GUIDE.md](DEMO_GUIDE.md) covers the live walkthrough and manual webcam checks.

## Verify
& 'C:\Users\MSI\kct\Scripts\python.exe' -m unittest discover -s tests -v
Push-Location kid-drawing-coach
npm.cmd run test:strokes
npm.cmd run build
Pop-Location
### Windows CUDA training
$kcPy = 'C:\Users\MSI\kc\Scripts\python.exe'
& $kcPy -m unittest discover -s tests -v
& $kcPy -u train_quality_model.py smoke --device cuda --batch-size 128
New-Item -ItemType Directory -Path artifacts/evaluation -Force | Out-Null
& $kcPy -u train_quality_model.py train --data-root data --download --device cuda --epochs 15 --batch-size 128 --learning-rate 0.001 --patience 4 --workers 0 --seed 42 2>&1 | Tee-Object artifacts/evaluation/training.log
& $kcPy -u train_quality_model.py evaluate --data-root data --download --device cuda --batch-size 128 --workers 0
Stop if the CUDA smoke test fails. On an out-of-memory error, retry with a
smaller batch size. The class-balance strategy determines the shape sample count
from EMNIST training class counts.

## Drawing assessment

`POST /api/attempts` returns the existing fields and an `evaluation` object.
The score uses the `geometry-v1` rubric with initial heuristic weights of
30% structure, 25% stroke completeness, 15% proportions, 15% smoothness,
and 15% excess ink control. The rubric, spatial tolerance, and success
threshold require empirical validation on annotated drawings.

Geometry uses upright teaching centerlines, selected variants, uniform scale
and translation, and a tolerance of 0.045 in the unit comparison frame.
The geometric correctness status is separate from CNN prediction and confidence.
It is conservative for ambiguous drawings. A successful attempt needs a
correct match, sufficient quality, and no diagnosed unfinished outline or stroke.
The response includes the original, reference, and geometric overlay PNGs.
CNN saliency remains available separately at `POST /api/explain` when a model
is loaded. Historical rows without a scoring version are labeled legacy.

## Vision Lab

Open **Vision Lab** from the navigation. Inspect a reference or the current
coach drawing. Choose an architecture layer to see its dimensions and, once a
compatible checkpoint is activated, its measured activations. Choose a saliency
mode before inspecting to request actual input gradients. The Robustness
Laboratory runs seeded comparisons on demand. Geometry and normalized inputs
work without a checkpoint.

The evaluation viewer reads the existing Batch 2 report in
`artifacts/evaluation/`. To read the reports extracted from Colab, point the
API at that extracted evaluation directory before starting it:

```powershell
$env:KIDS_COACH_EVALUATION_DIR = (Resolve-Path 'artifacts/colab-import-<timestamp>/artifacts/evaluation').Path
```

The viewer identifies smoke reports and checks report SHA-256 against the
active checkpoint. Experiments and report viewing do not save student attempts.

## Observable interaction difficulty

`POST /api/attempts` accepts optional `interaction_input` with counts for
corrections, undos and restarts, input mode, and elapsed-time tracking events.
A correction is an undo followed by new ink. Restart retains edit counts and
resets the trajectory and timing for the final take. The response and attempt
history expose `interaction.version = "interaction-v2"` for new attempts. Older
interaction records stay readable with their original version. Missing observations
remain unavailable. Legacy mood and stress fields are retained for older
clients. New rows have no mood inference and use zero only as the legacy
numeric stress sentinel. Historical stress is never used by the new analytics.

The initial heuristic weights are 25% edits/restarts, 20% repeated unsuccessful
attempts, 25% missing/extra strokes, 15% stationary pauses relative to personal
history, and 15% recent quality change. Coverage is the sum of weights with
sufficient observations. A score requires at least two signals covering 45%,
with available weights renormalized. Category boundaries are 30 and 60.
Edit pressure is capped at one more action than the reference's estimated
stroke count. Total elapsed time is not a difficulty signal.

Timing uses same-stroke point gaps no longer than 350 ms. A measured pause is
at least 750 ms with successive sampled movement below 0.3% of the canvas
longest edge. Pen-up and tracking gaps are excluded. Relative pause scoring
requires at least two seconds of observed camera strokes, three comparable
personal observations, and a pause fraction more than ten percentage points
above baseline. Accurate completions get no pause penalty. A hand-tracking gap
is reported after about 320 ms of sustained loss during webcam use. Camera
permission, readiness, failure, intentional stop and submission are distinct.
An interruption during active ink can make geometry unreliable for estimating
difficulty on an unfinished attempt. Reliable edit counts still contribute.
Coverage and unavailable reasons describe the evidence used for each estimate.

Practice insights compare the same target and scoring version for changes.
Recurring errors need at least two observations across three attempts.
Changes compare the first two and most recent two comparable attempts in the
window. Difficulty trends also require the same available signal set.
These thresholds and weights require empirical validation on real annotated
practice. Evidence coverage is an availability measure, not calibrated confidence.

Optional FER is off by default. An operator can enable it before starting the
API with `$env:KIDS_COACH_EXPERIMENTAL_FER = '1'`. The client requests explicit
guardian self-attestation for each take before capturing up to three temporary
frames from the existing hand-tracking camera. The API requires the consent
flag and limits each encoded frame to 128 KiB. It discards frames and does not
save expression labels. Unusable input produces an unavailable experimental
result. Expression labels do not feed geometry, difficulty, or coaching.

## Quality CNN training and evaluation

Run from the repository root in Python 3.10+ with a PyTorch build that matches
your CPU or CUDA device.
python -m pip install -r req.txt
python train_quality_model.py smoke --device cpu

The offline smoke run uses small font and shape fixtures to exercise training,
checkpoint loading, evaluation, and plots. It writes to `artifacts/smoke/`.
Its checkpoint cannot be activated. Smoke scores only verify the pipeline.

### Full local run

```powershell
python train_quality_model.py train --data-root data --download --seed 42 --epochs 25 --batch-size 128 --learning-rate 0.001 --validation-fraction 0.10 --patience 6 --lr-patience 2 --device auto --workers 0
python train_quality_model.py evaluate --data-root data --batch-size 128 --device auto --workers 0 --robustness-samples 200
```

`--download` permits torchvision to fetch the EMNIST archive if needed. Omit it
when the dataset is already local. Training uses a seeded, class-stratified
sample-level holdout from the official training partition. Final evaluation
opens the official test partition. Keep test results out of hyperparameter
selection. Windows defaults to zero data-loader workers. Seeds and deterministic
PyTorch kernels support repeat runs on the same software and hardware.

EMNIST Letters merges uppercase and lowercase glyphs into 26 case-insensitive
classes. Uppercase-only accuracy cannot be measured from these merged labels.
Synthetic shapes use separate seeded train, validation, and test streams.
Each shape class receives the median letter-class sample count in its partition,
giving approximately equal class representation with ordinary cross-entropy.
Procedural samples vary in pose, vertex geometry, noise, short pen gaps, and stroke
width. Batch 1 preprocessing normalizes global position and size.
[NIST EMNIST Letters documentation](https://www.nist.gov/itl/products-and-services/emnist-dataset)

Training uses AdamW. Validation macro F1 controls checkpoint selection,
learning-rate scheduling, and early stopping. The candidate is saved at
`models/candidate_quality_cnn_v2.pth`. Evaluation exports `metrics.json`,
`training_history.json`, `classification_report.csv`, `confusion_matrix.png`,
`learning_curves.png`, `calibration.png`, `robustness_results.json`, and
`dataset_preview.png` under `artifacts/evaluation/`.

Letter and shape scores filter by the true input family and retain all 30
possible predictions. Calibration uses unscaled max-softmax ECE with 15
equal-width bins, negative log likelihood, and multiclass Brier score.
Synthetic robustness tests compare paired clean, mild, medium, and high
severity samples. Blank, scribble, and incomplete inputs are separate rejection
challenges. False acceptance uses a cutoff fixed at the fifth percentile of
in-distribution validation confidence. This cutoff is diagnostic only.
Robustness results do not measure generalization to children's air drawings.

### Activate a reviewed candidate

Review the full evaluation against your deployment criteria before activating.

```powershell
python train_quality_model.py activate --checkpoint models/candidate_quality_cnn_v2.pth --report artifacts/evaluation/metrics.json
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Activation checks the full report against the exact candidate's SHA-256 digest
and publishes it as `models/quality_cnn_v2.pth`. Restart any running API
instance to load it. The legacy `models/quality_cnn.pth` remains available.
