import { useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type PointerEvent, type ReactNode, type RefObject } from 'react';
import { HAND_CONNECTIONS, type Results } from '@mediapipe/hands';
import { DEFAULT_GESTURE, HandPen, StrokeRecorder, TrackingGap, TRACKING_TIMEOUT_MS,
  type DrawingMode, type PenStatus, type Position } from '../drawing/handPen';
import { canvasPosition, containRect, DEFAULT_AREA, drawingRect, previewPosition,
  type DrawingArea } from '../drawing/cameraGeometry';
import { openHandCamera, type CameraOptions, type CameraStage } from '../drawing/handCamera';
import { DRAWING_CANVAS, type InputMode, type TrackingEvent, type TrackingState, type TrajectoryPoint } from '../types';
import { Button, Notice } from './Kit';

export type DrawingControls = { undoStroke: () => boolean; getTrajectory: () => TrajectoryPoint[] };

type Props = {
  active: boolean;
  resetKey: number;
  startedAt: number;
  onTrajectoryChange: (points: TrajectoryPoint[]) => void;
  controls?: RefObject<DrawingControls | null>;
  cameraVideoRef?: RefObject<HTMLVideoElement | null>;
  onTrackingEvent?: (event: TrackingEvent) => void;
  onInputMode?: (mode: InputMode) => void;
  guide?: ReactNode;
  disabled?: boolean;
};

const size = { width: DRAWING_CANVAS.canvas_width, height: DRAWING_CANVAS.canvas_height };
const waypoints = [{ x: .23, y: .23 }, { x: .77, y: .23 }, { x: .77, y: .77 }, { x: .23, y: .77 }];
const penLabels: Record<PenStatus, string> = { 'pen-up': 'Pen up', 'pen-down': 'Pen down', 'tracking-lost': 'Pen up' };
const modeHints = { point: 'Extend your index finger to draw. Bend it to lift the pen.',
  pinch: 'Bring your thumb and index finger together to draw. Separate them to lift the pen.',
  continuous: 'Turn Camera drawing on or off to control the pen.' };
const insideUnit = (n: number) => Math.max(0, Math.min(1, n));
const fmt = (value: number | undefined, digits = 1) => value !== undefined && Number.isFinite(value) ? value.toFixed(digits) : '—';
const xy = (p?: Position) => p ? `${fmt(p.x, 3)}, ${fmt(p.y, 3)}` : '—';

function Slider({ label, value, min, max, step, set }: {
  label: string; value: number; min: number; max: number; step: number; set: (value: number) => void;
}) {
  return <label style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6 }}>
    {label} <input type="range" min={min} max={max} step={step} value={value} onChange={event => set(Number(event.target.value))} />
    <output>{value}</output>
  </label>;
}

type Diagnostics = {
  fps: number; latency?: number; handedness?: string; raw?: Position; smooth?: Position;
  gesture: string; pinch?: number; bend?: number; strokes: number; losses: number;
};
const idleDiagnostics: Diagnostics = { fps: 0, gesture: 'No hand', strokes: 0, losses: 0 };

export default function FingerDrawingCanvas(props: Props) {
  const { active, resetKey, startedAt } = props;
  const localVideoRef = useRef<HTMLVideoElement>(null);
  const videoRef = props.cameraVideoRef ?? localVideoRef;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const dot = useRef<HTMLSpanElement>(null);
  const recorder = useRef(new StrokeRecorder());
  const handPen = useRef(new HandPen());
  const pointer = useRef<number | null>(null);
  const previousStop = useRef(Promise.resolve());
  const latest = useRef({ props, gesture: DEFAULT_GESTURE, camera: { detection: .55, tracking: .5 }, area: DEFAULT_AREA, calibrating: false });
  const penRef = useRef<PenStatus>('pen-up');
  const telemetry = useRef<TrackingState | null>(null);
  const trackingGap = useRef(new TrackingGap());
  const usedCameraInk = useRef(false);
  const lastTracked = useRef<number | undefined>(undefined);
  const lastSample = useRef<ReturnType<HandPen['update']>>(undefined);
  const lastPublish = useRef(0);
  const fpsTimes = useRef<number[]>([]);
  const stats = useRef<Diagnostics>({ ...idleDiagnostics });
  const waypoint = useRef(0);

  const [pen, setPen] = useState<PenStatus>('pen-up');
  const [stage, setStage] = useState<CameraStage>('off');
  const [error, setError] = useState('');
  const [detected, setDetected] = useState(false);
  const [handLost, setHandLost] = useState(false);
  const [cameraEnabled, setCameraEnabled] = useState(false);
  const [calibrating, setCalibrating] = useState(false);
  const [generation, setGeneration] = useState(0);
  const [gesture, setGesture] = useState(DEFAULT_GESTURE);
  const [camera, setCamera] = useState<CameraOptions>({ detection: .55, tracking: .5 });
  const [area, setArea] = useState(DEFAULT_AREA);
  const [step, setStep] = useState(0);
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);
  const [diagnostics, setDiagnostics] = useState(idleDiagnostics);
  const wantsCamera = !props.disabled && (calibrating || (active && cameraEnabled));

  useLayoutEffect(() => { latest.current = { props, gesture, camera, area, calibrating }; });

  function showPen(next: PenStatus) {
    if (penRef.current !== next) {
      penRef.current = next;
      setPen(next);
    }
  }

  function track(state: TrackingState, interrupted = false, at = performance.now()) {
    if (!latest.current.props.active || telemetry.current === state) return;
    telemetry.current = state;
    const current = latest.current.props;
    current.onTrackingEvent?.({ state, t: Math.max(0, (at - current.startedAt) / 1000),
      during_stroke: interrupted });
  }

  function paint(point: TrajectoryPoint, previous?: TrajectoryPoint) {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    const x = point.x * size.width, y = point.y * size.height;
    ctx.beginPath();
    if (previous) {
      ctx.strokeStyle = '#111827'; ctx.lineWidth = 4; ctx.lineCap = 'round';
      ctx.moveTo(previous.x * size.width, previous.y * size.height);
      ctx.lineTo(x, y); ctx.stroke();
    } else {
      ctx.fillStyle = '#111827';
      ctx.arc(x, y, 2, 0, Math.PI * 2); ctx.fill();
    }
  }

  function publish(now = performance.now()) {
    lastPublish.current = now;
    latest.current.props.onTrajectoryChange(recorder.current.points.slice());
  }

  function draw(position: Position, at: number, input: InputMode) {
    const { point, previous } = recorder.current.append(position, at);
    paint(point, previous);
    if (!previous) {
      stats.current.strokes++;
      if (input === 'camera') usedCameraInk.current = true;
      latest.current.props.onInputMode?.(input);
    }
    if (!previous || performance.now() - lastPublish.current >= 100) publish();
  }

  function liftCameraPen() {
    handPen.current.lift();
    if (pointer.current !== null) return;
    recorder.current.endStroke();
    if (penRef.current === 'pen-down') publish();
    showPen('pen-up');
  }

  function clearOverlay() {
    const layer = overlay.current;
    if (layer) layer.getContext('2d')?.clearRect(0, 0, layer.width, layer.height);
    if (dot.current) dot.current.hidden = true;
  }

  function loseHand() {
    lastTracked.current = undefined;
    lastSample.current = undefined;
    fpsTimes.current = [];
    setDetected(false);
    handPen.current.reset();
    liftCameraPen();
    stats.current.gesture = 'No hand';
    stats.current.raw = stats.current.smooth = undefined;
    stats.current.pinch = stats.current.bend = undefined;
    stats.current.handedness = undefined;
    clearOverlay();
  }

  function checkTrackingGap(now: number, missedAt?: number) {
    const current = latest.current;
    if (!current.props.active || current.calibrating || pointer.current !== null || !usedCameraInk.current) return;
    if (missedAt !== undefined) trackingGap.current.start(missedAt, penRef.current === 'pen-down');
    const loss = trackingGap.current.confirm(now);
    if (loss) {
      stats.current.losses++;
      setHandLost(true);
      track('lost', loss.duringStroke, loss.at);
    }
  }

  function renderPreview(landmarks: Results['multiHandLandmarks'][number] | undefined, position?: Position) {
    const layer = overlay.current, video = videoRef.current;
    const ctx = layer?.getContext('2d');
    if (!ctx || !layer || !video?.videoWidth || !video.videoHeight) return;
    const source = { width: video.videoWidth, height: video.videoHeight };
    const view = containRect(source, layer);
    const roi = drawingRect(source, size, latest.current.area);
    const corner = previewPosition({ x: roi.left / source.width, y: roi.top / source.height }, view);
    const edge = previewPosition({ x: (roi.left + roi.width) / source.width, y: (roi.top + roi.height) / source.height }, view);
    ctx.clearRect(0, 0, layer.width, layer.height);
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 3; ctx.setLineDash([9, 6]);
    ctx.strokeRect(corner.x, corner.y, edge.x - corner.x, edge.y - corner.y);
    ctx.setLineDash([]);
    const target = waypoints[waypoint.current];
    if (latest.current.calibrating && target) {
      ctx.beginPath();
      ctx.arc(corner.x + target.x * (edge.x - corner.x), corner.y + target.y * (edge.y - corner.y), 13, 0, 2 * Math.PI);
      ctx.strokeStyle = '#fbbf24'; ctx.stroke();
    }
    if (!landmarks) return;
    if (latest.current.calibrating) {
      const points = landmarks.map(p => previewPosition({ x: 1 - p.x, y: p.y }, view));
      ctx.strokeStyle = '#34d399'; ctx.lineWidth = 3; ctx.beginPath();
      for (const [i, j] of HAND_CONNECTIONS) {
        const a = points[i], b = points[j];
        if (a && b) { ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); }
      }
      ctx.stroke();
      ctx.fillStyle = '#f8fafc';
      for (const p of points) {
        ctx.beginPath(); ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI); ctx.fill();
      }
    }
    if (position) {
      const p = previewPosition(position, view);
      ctx.beginPath(); ctx.arc(p.x, p.y, 10, 0, 2 * Math.PI);
      ctx.fillStyle = '#fbbf24'; ctx.fill();
      ctx.strokeStyle = '#111827'; ctx.stroke();
    }
  }

  function handleFrame(results: Results, at: number, latency: number) {
    const video = videoRef.current;
    if (!video?.videoWidth || !video.videoHeight) return;
    stats.current.latency = latency;
    const landmarks = results.multiHandLandmarks?.[0];
    const now = performance.now();
    if (lastTracked.current !== undefined && now - lastTracked.current >= TRACKING_TIMEOUT_MS) {
      checkTrackingGap(now, lastTracked.current);
      loseHand();
    }
    const previousTip = lastSample.current?.raw, tip = landmarks?.[8];
    if (previousTip && tip && Math.hypot(1 - tip.x - previousTip.x,
        (tip.y - previousTip.y) * video.videoHeight / video.videoWidth) > .30) loseHand();
    const current = latest.current;
    const sample = handPen.current.update(landmarks, at, video.videoWidth / video.videoHeight, current.gesture);
    if (!sample) {
      checkTrackingGap(now, lastTracked.current === undefined ? undefined : now);
      if (lastTracked.current !== undefined) loseHand();
      renderPreview(undefined);
      return;
    }
    if (sample.gap && lastTracked.current !== undefined && pointer.current === null) {
      recorder.current.endStroke();
    }
    checkTrackingGap(now);
    trackingGap.current.reset();
    if (lastTracked.current === undefined) {
      setDetected(true);
      setHandLost(false);
    }
    lastTracked.current = now;
    lastSample.current = sample;
    fpsTimes.current.push(now);
    while (fpsTimes.current[0] < now - 1000) fpsTimes.current.shift();
    const source = { width: video.videoWidth, height: video.videoHeight };
    const usable = drawingRect(source, size, current.area);
    const pos = canvasPosition(sample.smoothed, source, usable);
    const rawPos = canvasPosition(sample.raw, source, usable);
    const target = waypoints[waypoint.current];
    if (current.calibrating && target && pos.inside &&
        Math.hypot((pos.x - target.x) * size.width / size.height, pos.y - target.y) < .13) {
      setStep(++waypoint.current);
    }
    renderPreview(landmarks, sample.smoothed);
    // A raw tip outside the area lifts promptly even while the smoothed cursor catches up.
    const down = current.props.active && at >= current.props.startedAt && !current.calibrating && pointer.current === null &&
      sample.down && pos.inside && rawPos.inside;
    if (dot.current) {
      dot.current.hidden = false;
      dot.current.style.left = `${100 * insideUnit(pos.x)}%`;
      dot.current.style.top = `${100 * insideUnit(pos.y)}%`;
      dot.current.style.backgroundColor = down ? '#16a34a' : '#2563eb';
    }
    if (pointer.current === null && !current.calibrating) {
      track('tracked');
      if (down) {
        showPen('pen-down');
        draw(pos, at, 'camera');
      } else {
        recorder.current.endStroke();
        if (penRef.current === 'pen-down') publish();
        showPen('pen-up');
      }
    }
    const label = results.multiHandedness?.[0]?.label;
    // Legacy Hands labels assume selfie input. Inference receives the unmirrored camera.
    stats.current.handedness = label === 'Left' ? 'Right' : label === 'Right' ? 'Left' : undefined;
    stats.current.raw = sample.raw;
    stats.current.smooth = sample.smoothed;
    stats.current.pinch = sample.pinch;
    stats.current.bend = sample.bend;
    stats.current.gesture = !pos.inside || !rawPos.inside ? 'Outside drawing area'
      : sample.pending ? 'Debouncing' : sample.down ? 'Active' : 'Inactive';
  }

  useLayoutEffect(() => {
    releasePointer();
    recorder.current.reset(startedAt);
    canvasRef.current?.getContext('2d')?.clearRect(0, 0, size.width, size.height);
    stats.current.strokes = stats.current.losses = 0;
    telemetry.current = null;
    trackingGap.current.reset();
    usedCameraInk.current = false;
    setHandLost(false);
    handPen.current.lift();
    showPen('pen-up');
    if (lastSample.current && !latest.current.calibrating) track('tracked');
  }, [resetKey, startedAt]);

  useLayoutEffect(() => {
    if (!active) {
      releasePointer();
      setGesture(current => current.manualInk ? { ...current, manualInk: false } : current);
    }
    liftCameraPen();
  }, [active, calibrating, gesture.mode, gesture.manualInk, area]);

  useEffect(() => {
    if (props.disabled) setCalibrating(false);
  }, [props.disabled]);

  function releasePointer() {
    const id = pointer.current, canvas = canvasRef.current;
    pointer.current = null;
    if (id !== null && canvas?.hasPointerCapture(id)) canvas.releasePointerCapture(id);
  }

  useImperativeHandle(props.controls, () => ({
    getTrajectory: () => recorder.current.points.slice(),
    undoStroke() {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx || !latest.current.props.active || !recorder.current.undoStroke()) return false;
      releasePointer();
      handPen.current.lift();
      showPen('pen-up');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      let previous: TrajectoryPoint | undefined;
      for (const point of recorder.current.points) {
        paint(point, previous?.stroke_id === point.stroke_id ? previous : undefined);
        previous = point;
      }
      stats.current.strokes = new Set(recorder.current.points.map(point => point.stroke_id)).size;
      publish();
      return true;
    },
  }));

  useEffect(() => {
    const video = videoRef.current;
    if (!wantsCamera || !video) {
      setStage('off');
      setHandLost(false);
      trackingGap.current.reset();
      loseHand();
      return;
    }
    setError('');
    const stop = openHandCamera(video, {
      options: () => latest.current.camera,
      stage: (next, message, failure) => {
        setStage(next);
        if (next === 'error') {
          setError(message ?? 'Camera unavailable');
          const interrupted = failure === 'interrupted' && usedCameraInk.current;
          if (pointer.current === null) {
            track(interrupted ? 'interrupted' : failure === 'permission_denied' ? failure : 'unavailable',
              interrupted && penRef.current === 'pen-down');
          }
          trackingGap.current.reset();
          loseHand();
        }
        if (next === 'permission') track('permission');
        if (next === 'loading') track('initializing');
        if (next === 'ready') track('ready');
      },
      frame: handleFrame,
    }, previousStop.current);
    const watchdog = window.setInterval(() => {
      const now = performance.now();
      if (lastTracked.current !== undefined && now - lastTracked.current >= TRACKING_TIMEOUT_MS) {
        checkTrackingGap(now, lastTracked.current);
        loseHand();
      } else checkTrackingGap(now);
    }, 80);
    return () => {
      window.clearInterval(watchdog);
      previousStop.current = stop();
    };
  }, [wantsCamera, generation, videoRef]);

  useEffect(() => {
    if (!diagnosticsOpen) return;
    function measure() {
      const now = performance.now();
      fpsTimes.current = fpsTimes.current.filter(time => time >= now - 1000);
      const count = fpsTimes.current.length;
      const period = count > 1 ? fpsTimes.current[count - 1] - fpsTimes.current[0] : 0;
      setDiagnostics({ ...stats.current, fps: period > 0 ? (count - 1) * 1000 / period : 0 });
    }
    measure();
    const timer = window.setInterval(measure, 250);
    return () => window.clearInterval(timer);
  }, [diagnosticsOpen]);

  function drawPointer(event: PointerEvent<HTMLCanvasElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const input = event.pointerType;
    draw({ x: (event.clientX - bounds.left) / bounds.width, y: (event.clientY - bounds.top) / bounds.height },
      performance.now(), input === 'mouse' || input === 'touch' || input === 'pen' ? input : 'pointer');
  }

  function endPointer(event: PointerEvent<HTMLCanvasElement>) {
    if (pointer.current !== event.pointerId) return;
    pointer.current = null;
    recorder.current.endStroke();
    handPen.current.lift();
    publish();
    showPen('pen-up');
  }

  function changeArea(key: keyof DrawingArea, value: number) {
    setArea(previous => ({ ...previous, [key]: value }));
    waypoint.current = 0;
    setStep(0);
  }

  const readiness = stage === 'off' ? 'Camera off'
    : stage === 'permission' ? 'Waiting for camera permission'
    : stage === 'loading' ? 'Loading hand tracking'
    : stage === 'error' ? 'Camera tracking unavailable'
    : detected ? 'Hand detected' : handLost ? 'Hand temporarily lost' : 'Camera ready · looking for a hand';
  const selectMode = (value: DrawingMode) => setGesture(current => ({ ...current, mode: value, manualInk: false }));

  return <section className="nt-capture" aria-label="Drawing canvas and camera">
    <div className="nt-capture-controls">
      <div className="nt-capture-status" role="status"><i className={detected || !wantsCamera ? 'ready' : ''} />{wantsCamera ? readiness : 'Mouse or touch ready'}{wantsCamera && ` · ${penLabels[pen]}`}</div>
      <Button disabled={props.disabled} onClick={() => {
        trackingGap.current.reset();
        if (!calibrating && wantsCamera) track('ready');
        if (calibrating && !cameraEnabled) track('stopped');
        waypoint.current = 0; setStep(0); setCalibrating(!calibrating);
      }}>{calibrating ? 'Close calibration' : 'Calibrate camera'}</Button>
      {active && <Button onClick={() => {
        if (wantsCamera) track('stopped');
        trackingGap.current.reset();
        setCalibrating(false);
        setCameraEnabled(!wantsCamera);
      }}>
        {wantsCamera ? 'Turn camera off' : 'Turn camera on'}
      </Button>}
      {wantsCamera && stage === 'error' && <Button onClick={() => setGeneration(value => value + 1)}>Retry camera</Button>}
    </div>
    {wantsCamera && <div className="nt-capture-controls">
      <label>Camera gesture{' '}
        <select value={gesture.mode} onChange={event => selectMode(event.target.value as DrawingMode)}>
          <option value="point">Point-to-draw</option>
          <option value="pinch">Pinch-to-draw</option>
          <option value="continuous">Continuous</option>
        </select>
      </label>
      {gesture.mode === 'continuous' && <button type="button" aria-pressed={gesture.manualInk} disabled={!active}
        onClick={() => setGesture(current => ({ ...current, manualInk: !current.manualInk }))}>
        Camera drawing {gesture.manualInk ? 'on' : 'off'}
      </button>}
    </div>}
    {stage === 'error' && <Notice kind="error">{error} You can still draw with a mouse or touch.</Notice>}
    <div className={wantsCamera ? 'nt-capture-grid has-camera' : 'nt-capture-grid'}>
      <div hidden={!wantsCamera} className="nt-camera-preview">
        <h3>{calibrating ? 'Camera calibration' : 'Camera preview'}</h3>
        <div style={{ position: 'relative', aspectRatio: '4 / 3', background: '#111827', overflow: 'hidden', borderRadius: 8 }}>
          <video ref={videoRef} aria-label="Mirrored hand camera" muted autoPlay playsInline style={{
            position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain', transform: 'scaleX(-1)',
          }} />
          <canvas ref={overlay} width={560} height={420} aria-label="Hand landmark preview" style={{
            position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none',
          }} />
        </div>
        {calibrating && <div style={{ fontSize: 13, marginTop: 6 }}>
          <p>{step < waypoints.length ? `Move your fingertip to the yellow circle. ${step} of 4 reached.` : 'All four positions reached.'}</p>
          <Slider label="Usable area" min={.45} max={1} step={.05} value={area.scale} set={value => changeArea('scale', value)} />
          <Slider label="Horizontal position" min={0} max={1} step={.05} value={area.horizontal} set={value => changeArea('horizontal', value)} />
          <Slider label="Vertical position" min={0} max={1} step={.05} value={area.vertical} set={value => changeArea('vertical', value)} />
          <Button tone="primary" onClick={() => { setCameraEnabled(true); setCalibrating(false); }}>Start drawing</Button>
        </div>}
      </div>
      <div className="nt-drawing-surface">
        {props.guide && <div className="nt-guide" aria-hidden="true">{props.guide}</div>}
        <canvas ref={canvasRef} width={size.width} height={size.height} aria-label="Drawing surface"
          onPointerDown={event => {
            if (!active || pointer.current !== null || event.button !== 0) return;
            liftCameraPen();
            trackingGap.current.reset();
            pointer.current = event.pointerId;
            track('pointer');
            event.currentTarget.setPointerCapture(event.pointerId);
            showPen('pen-down');
            drawPointer(event);
          }}
          onPointerMove={event => { if (active && pointer.current === event.pointerId) drawPointer(event); }}
          onPointerUp={event => {
            if (active && pointer.current === event.pointerId) drawPointer(event);
            endPointer(event);
          }}
          onPointerCancel={endPointer} onLostPointerCapture={endPointer}
          style={{ display: 'block', position: 'relative', width: '100%', height: 'auto', touchAction: 'none' }} />
        <span ref={dot} aria-hidden="true" data-hand-cursor hidden style={{
          position: 'absolute', width: 12, height: 12, pointerEvents: 'none',
          border: '2px solid white', borderRadius: '50%', transform: 'translate(-50%, -50%)', boxShadow: '0 0 0 1px #111827',
        }} />
      </div>
    </div>
    {wantsCamera && <small>{modeHints[gesture.mode]} Mouse and touch are also available.</small>}
    <details className="nt-camera-diagnostics" onToggle={event => setDiagnosticsOpen(event.currentTarget.open)}>
      <summary>Advanced hand tracking diagnostics</summary>
      {diagnosticsOpen && <div style={{ fontSize: 13 }}>
        <p>Detection: {readiness} · Hand: {diagnostics.handedness ?? '—'} · Pen: {penLabels[pen]}</p>
        <p>Tracking FPS: {fmt(diagnostics.fps)} · Last inference: {fmt(diagnostics.latency)} ms</p>
        <p>Raw fingertip: {xy(diagnostics.raw)} · Smoothed: {xy(diagnostics.smooth)} (mirrored frame fractions)</p>
        <p>Gesture: {diagnostics.gesture} · Pinch ratio: {fmt(diagnostics.pinch, 2)} · Index angle: {fmt(diagnostics.bend, 0)}°</p>
        <p>Strokes: {diagnostics.strokes} · Tracking losses: {diagnostics.losses}</p>
        <Slider label="Detection threshold" min={.25} max={.95} step={.05} value={camera.detection} set={detection => setCamera(c => ({ ...c, detection }))} />
        <Slider label="Tracking threshold" min={.25} max={.95} step={.05} value={camera.tracking} set={tracking => setCamera(c => ({ ...c, tracking }))} />
        <Slider label="Gesture debounce (ms)" min={0} max={200} step={5} value={gesture.debounceMs} set={debounceMs => setGesture(g => ({ ...g, debounceMs }))} />
        <Slider label="Point activation angle" min={gesture.point.release + 1} max={175} step={1} value={gesture.point.activation}
          set={activation => setGesture(g => ({ ...g, point: { ...g.point, activation } }))} />
        <Slider label="Point release angle" min={100} max={gesture.point.activation - 1} step={1} value={gesture.point.release}
          set={release => setGesture(g => ({ ...g, point: { ...g.point, release } }))} />
        <Slider label="Pinch activation ratio" min={.15} max={Number((gesture.pinch.release - .01).toFixed(2))} step={.01} value={gesture.pinch.activation}
          set={activation => setGesture(g => ({ ...g, pinch: { ...g.pinch, activation } }))} />
        <Slider label="Pinch release ratio" min={Number((gesture.pinch.activation + .01).toFixed(2))} max={.85} step={.01} value={gesture.pinch.release}
          set={release => setGesture(g => ({ ...g, pinch: { ...g.pinch, release } }))} />
        <Slider label="Smoothing cutoff (Hz)" min={.5} max={8} step={.1} value={gesture.smoothing.cutoff}
          set={cutoff => setGesture(g => ({ ...g, smoothing: { ...g.smoothing, cutoff } }))} />
        <Slider label="Smoothing speed response" min={0} max={10} step={.5} value={gesture.smoothing.beta}
          set={beta => setGesture(g => ({ ...g, smoothing: { ...g.smoothing, beta } }))} />
      </div>}
    </details>
  </section>;
}
