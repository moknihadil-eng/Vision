# Kids Coach implementation status

## Final stabilization

- Fixed the stale default API on port 8000. It was an earlier Kids Coach process with no Vision Lab routes, while the digest-matched checkpoint was already active on port 8001. Default frontend traffic now reaches the restarted kct backend on port 8000.
- `GET /api/model/status` exposes model, preprocessing, device, class count, and matched report availability. Checkpoint initialization failures log their traceback locally. Standard attempts and Vision Lab use the same CNN tensor and prediction helpers.
- Import inventory lives in `artifacts/colab-import-20261203-020639/`, with the candidate, label map, preprocessing metadata, and training configuration under `models/`. The active file is `models/quality_cnn_v2.pth`. Active reports in `artifacts/evaluation/` include metrics, per-class CSV, history, confusion matrix, learning curves, calibration, robustness, and dataset preview.
- Verified the recovered services at `http://127.0.0.1:5173/` and `http://127.0.0.1:8000`. The live attempt and inspection endpoints returned identical confidence for a reference A. Chromium submitted a separate QA drawing and displayed real recognition, feature maps, and the matched report. All 45 Python tests and the Vite production build passed. The CPU reference O was predicted as Circle, a remaining limitation of the trained model.

- Imported and digest-verified the full Colab result. CPU serving uses `models/quality_cnn_v2.pth`, architecture v1, preprocessing v2, and 424,414 parameters. Reports and preprocessing metadata are in `artifacts/evaluation/`. The legacy checkpoint is preserved.
- The epoch 5 checkpoint scored 93.7625% accuracy and balanced accuracy, 93.6649% macro F1, and 0.6942 percentage points expected calibration error on 24,000 held-out EMNIST and synthetic samples. Letter accuracy was 92.8077%. Synthetic shape accuracy was 99.9688%. The closest classes by lowest reported F1 were I (0.6446), L (0.7527), G (0.8164), and Q (0.8470). High combined synthetic perturbation reduced accuracy to 86.5%. Synthetic scribble and incomplete false-accept rates were 76.375% and 62.125%. Real air-drawn validation remains pending.
- `start.ps1` checks the existing kct environment, database connectivity, model compatibility, and service responses. It prints ports, process IDs, and logs. With local MySQL offline it reused the existing SQLite file. Browser CORS defaults to loopback and allows explicitly configured origins.
- Incorrect attempts with measured excess ink can point to the orange overlay instead of giving a generic reference prompt. Score and pass calculations retain their existing rubric. See `DEMO_GUIDE.md` for a walkthrough and the outstanding physical webcam checks.
- The Vision Lab report uses enough precision to display 99.97% synthetic shape accuracy instead of rounding it to 100%. Final verification passed 45 Python tests, seven frontend tracking tests, and the TypeScript/Vite build. An isolated trained-model API smoke covered drawing variants, tracking interruption, persistence, analytics, CORS, activations, saliency, and report matching. The live browser passed trained Vision Lab checks and MediaPipe replay with camera permission fallback.

## Batch 1 complete

- Camera and pointer input use the same stroke recorder. See webcam stabilization below for current gesture defaults and tracking behavior.
- `POST /api/attempts` and `POST /api/explain` accept optional `canvas_width` and `canvas_height`, with a square default for older callers. The browser sends its 500×300 backing dimensions. Points are normalized `{x,y,t,stroke_id?}` with finite coordinates in [0,1], elapsed monotonic seconds, and nonnegative integer stroke IDs. Every ID transition breaks the path. Consecutive missing/null IDs form a legacy stroke.
- Preprocessing v2 uses physical canvas geometry, a centered 24 px content frame and antialiased stroke rendering. The shared tensor conversion produces float32 `[1,28,28]` in [0,1] with white ink on black. Training transposes raw EMNIST, centers raster samples and applies mild geometric augmentation. No handwriting flips are used. Orientation is covered by real K/J samples from the TFDS EMNIST Letters visualization.
- Without a compatible model, geometric scoring is available and CNN saliency returns HTTP 503.

## Batch 2 complete

- Architecture v1 in `vision/model.py` is shared by serving and training. Class order is A–Z, circle, square, triangle, star. Checkpoints include architecture/preprocessing versions, class mapping, training configuration, best epoch, validation metrics, epoch history, and weights. Serving rejects incompatible and smoke checkpoints.
- EMNIST Letters merges uppercase and lowercase variants. The official training set is stratified by class for train/validation. The official test set is used for final evaluation. Each shape class has the median letter-class sample count for its split. Distinct deterministic streams separate synthetic train, validation, test, robustness, and rejection samples.
- AdamW training uses macro F1 for checkpoint selection, plateau scheduling, and early stopping. Evaluation exports classification, calibration, robustness, learning curves, and dataset preview. The rejection cutoff comes from validation confidence and is diagnostic. Robustness results are synthetic.
- Full artifacts go to `artifacts/evaluation/`. Explicit activation publishes `models/quality_cnn_v2.pth` after checking the exact candidate digest. The legacy checkpoint is preserved.

## Batch 3 complete

- `geometry-v1` grades structure, completeness, proportions, smoothness, and excess ink using an initial 30/25/15/15/15 heuristic rubric. Upright templates cover all 30 targets, with selected variants. Alignment preserves aspect and orientation. Geometric correctness and CNN prediction are separate. Wrong, uncertain, and diagnosed incomplete attempts cannot pass.
- `POST /api/attempts` retains its original fields and adds `evaluation` with component scores, evidence codes, and the original, reference, and error-overlay PNGs. `GET /api/attempts/history` adds `scoring_version`; prior records default to `legacy`. No migration is required. Saliency stays at `POST /api/explain`.
- The coach displays the rubric, prediction if available, and a green/red/orange/gray overlay legend. The student dashboard distinguishes scoring versions.

## Batch 4 complete

- Interaction integration now writes `interaction-v2`. A single empty landmark callback or a near-instant cursor/filter reset used to flag a loss during ink, and the estimator discarded both edit and geometry signals. Sustained gaps and unexpected device failures now drive the warning. Hand gaps still end strokes promptly to avoid connecting lines. Manual stop and normal completion close camera observation without recording a loss.
- New attempts retain actual mouse, touch, pen and camera modes, measured loss count/duration, final stroke count, geometric measurements, and reasons for unavailable signals. The original weights and minimum evidence gate are preserved. Older v1 records remain readable and are separate from v2 difficulty trends.
- Verified on the restarted API and SQLite with persisted responses. A first valid mouse drawing gave 50% coverage and 0/100 difficulty. Three undos gave 37.5/100. A 33 ms dropout and intentional exit both recorded zero losses. A confirmed 600 ms loss recorded one loss and retained 50% coverage for a completed drawing. Browser replay separately verified a real MediaPipe loss, recovery, submission, and track cleanup. Physical camera conditions remain unverified.

- `interaction-v1` estimates observable difficulty from edits/restarts, repeat outcomes, stroke errors, personal pause baseline, and same-target progression. The initial weights are 25/20/25/15/15, with at least two observed signals and 45% coverage required. Coverage is not confidence. Tracking interruptions and pen-up are excluded from pauses, and accurate completion is never penalized for pausing.
- Attempts accept optional `interaction_input` and return versioned `interaction` and transient `experimental_expression`. The existing `extra_json` stores metrics and recommendations. No migration or snapshot storage. Historical stress fields are legacy only. History and dashboard report geometry, difficulty, and reliability separately.
- Student insights report recurring errors only with repeated evidence. Trends compare matching targets and scoring versions. FER is lazy-loaded only when the operator enables it and the guardian consents. Missing expression frames remain unavailable.

## Colab training handoff

- Open `Train_KidsCoach.ipynb` in a Colab GPU runtime and upload `KidsCoach_Training.zip`. The package contains only the current training source, configuration and instructions. The notebook exports the evaluated candidate and matching reports as `KidsCoach_Results.zip`.
- See `COLAB_TRAINING.md` for CPU inference setup and digest-checked local activation. The final stabilization section records the imported Colab checkpoint.

## Webcam stabilization

- The installed MediaPipe Hands graph, WASM, and model assets are served from the app origin in Vite development and production. Camera permission, SDK initialization, inference, and hand detection are reported separately. Camera access and gesture drawing work without the API or a CNN checkpoint.
- Point-to-draw is the default. It uses PIP/DIP joint angles and projected finger reach in aspect-correct 3D coordinates. Point and palm-normalized pinch modes have configurable hysteresis and debounce. Continuous mode uses an explicit ink switch. Pen-up and preview show a live cursor. The camera and canvas share a mirrored, aspect-preserving mapping with an adjustable usable region.
- Optional calibration overlays the actual landmarks and guides the fingertip through four positions. Diagnostics show observed tracking FPS, callback latency, available handedness, raw/smoothed coordinates, gesture/pen state, stroke and loss counts, and the active tuning controls. One stream survives calibration and restarts, with serial inference and track cleanup on camera off or unmount.
- Seven frontend unit tests, TypeScript, and the production build passed. Chromium replayed a prerecorded pointing-hand sample through real MediaPipe in dev and production. It verified local assets, calibration landmarks, hand detection, pen-up cursor, point and continuous ink, tracking-loss stroke separation, mouse/touch ink, permission-error reporting, and stream release.
- Physical webcam checks remain. Open **Calibrate camera**, grant camera permission, and follow the targets with each hand. Test point/bend, pinch/release, continuous on/off, and leaving/re-entering the frame. Check cursor feel and FPS at your usual distance and lighting.

## Verification and remaining work

### Batch 6 · NeuroTrace redesign

- The frontend has separate Kids Playground, Supervisor Dashboard, and Vision Lab views. `kid-drawing-coach/src/product.ts` defines the product name. Shared controls and CSS tokens cover all three modes.
- Playground practice uses the existing trajectory and camera engine, with an offline dotted guide, undo, clear, focus mode, and progressive feedback. Sound is opt-in. The student profile persists in this browser. Technical camera controls and optional guardian consent are disclosed on demand.
- Mastery requires at least two passes among the latest three attempts for the same target scored with `geometry-v1`. A personal-best milestone requires a gain of at least five points over the previous best for that target and version. Daily progress and stored badges use backend gamification. Recommendations revisit the last unmastered target, then an untried one.
- The supervisor filters saved history and history-derived metrics by student, date, and exercise. Server insights are labeled as recent student-wide evidence because that endpoint provides no date or exercise filters. The historical recognition rate describes geometric target matching. CNN classification and confidence appear separately where the model supplies them.
- Vision Lab retains real architecture, activation, input, saliency, geometry, robustness, and report views. Practice, geometry, and historical analytics work with the CNN unavailable.
- Verification includes 44 backend tests, seven stroke and tracking tests, the TypeScript/Vite production build, and Chromium against isolated FastAPI/SQLite. Browser checks covered 320–1440 px layouts, mouse undo, touch submission, saved history, and lab states. Real MediaPipe processed a prerecorded hand frame and verified calibration, the index cursor, and track cleanup. Camera starts on request. Physical webcam and trained-checkpoint testing remain pending.
- The design skill’s landing-page gate flagged the app’s compact multi-panel layout and other design rules. The responsive checks and screenshot review were performed on the actual application.

### Batch 5B · Vision Lab

- The separate Vision Lab entry contains CNN Explorer, Robustness Laboratory, and Model Evaluation. It can use a reference sample or the current coach trajectory and never saves an attempt.
- `POST /api/vision/inspect` returns the canonical 28×28 input and actual architecture metadata before activation. With compatible weights it returns activations for the selected layer, top-five softmax probabilities, and optional predicted/target input gradients. Feature maps use layer-wide 8-bit display quantization. Inspection walks request-local tensors and the legacy saliency endpoint now uses input-only gradients too.
- `POST /api/vision/compare` applies seeded physical-canvas transforms and compares both drawings with the existing geometric scorer and, if available, the CNN. Missing segments and out-of-frame samples split strokes. Translation and scale can be normalized away by preprocessing.
- `GET /api/vision/evaluation` reads the existing report files under `artifacts/evaluation` or the configured `KIDS_COACH_EVALUATION_DIR`. It flags unmatched digests, labels smoke/synthetic results, and serves only allowlisted plots. Lab requests are capped at 512 KB and 4,096 points, with per-client and concurrent work limits.
- Verified 44 backend tests, TypeScript/Vite build, and production Chromium with an isolated API. Browser checks covered geometry without a checkpoint, layer selection, measured comparisons and reset, and empty/smoke reports with real saved plots. CNN tensors and gradient safety were tested with temporary fixtures. A trained checkpoint and full report were unavailable.

### Earlier verification

- Batch 3 passes 25 backend tests, two frontend tracking tests, and the TypeScript/Vite build. Live Uvicorn with SQLite verified startup, FER initialization, CORS, correct/wrong attempt submission, history, and the no-checkpoint saliency response. Batch 2 offline smoke reports are under `artifacts/smoke/`.
- The isolated app environment at `C:\Users\MSI\kct` passes `pip check` and the FER blank-frame smoke. Python 3.12.3, NumPy 1.26.4, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, and OpenCV contrib 4.11.0 were verified. Global Python and drivers were untouched.
- Local inference uses CPU PyTorch. Full training and held-out evaluation were performed in Colab. The legacy checkpoint remains preserved.
- Backend: `python -m unittest discover -s tests -v`.
- Frontend from `kid-drawing-coach`: `npm ci`, `npm run test:strokes` (Node 22+), `npm run build`.
- Batch 4 passed 35 backend tests, four frontend tests, and the TypeScript/Vite production build. Live Uvicorn/SQLite verified FER-off submissions, improvement, recurring stroke errors, and versioned stats/history. No dependencies were reinstalled and no model was retrained. Behavioral thresholds and camera telemetry still require real-world validation.
- See README for Windows setup, launch, training, evaluation, and activation. Live webcam and MySQL deployment remain unverified. The rubric requires validation on annotated real drawings.
