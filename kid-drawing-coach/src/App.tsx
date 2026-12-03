import { useEffect, useRef, useState } from 'react';
import { createAttempt, getAttemptsHistory, getFeatures } from './api';
import FingerDrawingCanvas, { type DrawingControls } from './components/FingerDrawingCanvas';
import ProjectOverview from './components/ProjectOverview';
import VisionLab from './components/VisionLab';
import WebcamMoodTracker from './components/WebcamMoodTracker';
import { DRAWING_CANVAS, type AttemptHistoryItem, type AttemptResponse, type TrajectoryPoint } from './types';

const letters = [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'];
const shapes = ['CIRCLE', 'SQUARE', 'TRIANGLE', 'STAR'];

export default function App() {
  const [tab, setTab] = useState('draw');
  const [name, setName] = useState('Amine');
  const [age, setAge] = useState('');
  const [kind, setKind] = useState<'LETTER' | 'SHAPE'>('LETTER');
  const [label, setLabel] = useState('A');
  const [run, setRun] = useState(() => ({ id: 0, wall: Date.now(), clock: performance.now() }));
  const [result, setResult] = useState<AttemptResponse | null>(null);
  const [history, setHistory] = useState<AttemptHistoryItem[]>([]);
  const [historyReady, setHistoryReady] = useState(false);
  const [hasInk, setHasInk] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [saved, setSaved] = useState({ kind, label, trajectory: [] as TrajectoryPoint[] });
  const [enableExpression, setEnableExpression] = useState(false);
  const [consent, setConsent] = useState(false);
  const [snapshots, setSnapshots] = useState<string[]>([]);
  const controls = useRef<DrawingControls>(null);
  const video = useRef<HTMLVideoElement>(null);
  const counters = useRef({ undos: 0, corrections: 0, awaitingInk: false, points: 0 });
  const submitting = useRef(false);

  useEffect(() => {
    let live = true;
    getFeatures().then(flags => { if (live) setEnableExpression(flags.experimental_expression); }).catch(() => {});
    return () => { live = false; };
  }, []);

  useEffect(() => {
    if (tab !== 'history' || !name.trim()) return;
    let live = true;
    getAttemptsHistory(name.trim()).then(items => {
      if (live) { setHistory(items); setHistoryReady(true); }
    }).catch(() => { if (live) setError('Could not read saved attempts.'); });
    return () => { live = false; };
  }, [tab, name]);

  function restart() {
    const wall = Date.now(), clock = performance.now();
    setRun(previous => ({id: previous.id + 1, wall, clock}));
    setResult(null);
    setHasInk(false);
    setError('');
    setConsent(false);
    setSnapshots([]);
    counters.current = { undos: 0, corrections: 0, awaitingInk: false, points: 0 };
  }

  function navigate(next: string) {
    if (next === tab) return;
    const trajectory = controls.current?.getTrajectory();
    if (trajectory?.length) setSaved({kind, label, trajectory});
    restart();
    setHistoryReady(false);
    setTab(next);
  }

  async function submit() {
    if (submitting.current || result) return;
    const trajectory = controls.current?.getTrajectory() ?? [];
    if (!trajectory.length || !name.trim()) return;
    const ended = new Date(run.wall + performance.now() - run.clock).toISOString();
    const { undos, corrections } = counters.current;
    submitting.current = true;
    setBusy(true);
    setError('');
    try {
      setResult(await createAttempt({
        user_name: name.trim(), user_age: age === '' ? null : Number(age),
        item_type: kind, item_label: label, started_at: new Date(run.wall).toISOString(), ended_at: ended,
        num_corrections: corrections, num_undos: undos, face_mood: null, drawing_base64: null,
        face_expression_consent: consent, face_snapshots: snapshots, trajectory, ...DRAWING_CANVAS,
      }));
      setSaved({kind, label, trajectory});
    } catch {
      setError('Your drawing is still on the canvas. Check the API and try again.');
    } finally {
      submitting.current = false;
      setConsent(false);
      setSnapshots([]);
      setBusy(false);
    }
  }

  return <div className="app-root"><main className="screen">
    <h1>Kids Coach</h1>
    <nav aria-label="Main navigation" className="home-buttons">
      {Object.entries({draw: 'Drawing coach', history: 'Saved attempts', vision: 'Vision Lab', project: 'Project overview'}).map(([key, text]) =>
        <button key={key} type="button" aria-current={tab === key ? 'page' : undefined} disabled={busy} onClick={() => navigate(key)}>{text}</button>)}
    </nav>
    {(tab === 'draw' || tab === 'history') && <div className="card foundation-options">
      <label>Student <input value={name} maxLength={100} onChange={e => { setName(e.target.value); setHistoryReady(false); }} disabled={busy} /></label>
      <label>Age <input type="number" min={1} max={120} value={age} onChange={e => setAge(e.target.value)} disabled={busy} /></label>
    </div>}
    {tab === 'draw' && <section className="card">
      <div className="foundation-options">
        <label>Exercise <select value={kind} disabled={busy} onChange={e => {
          const next = e.target.value as typeof kind; setKind(next); setLabel(next === 'LETTER' ? 'A' : 'CIRCLE'); restart();
        }}><option value="LETTER">Letter</option><option value="SHAPE">Shape</option></select></label>
        <label>Target <select value={label} disabled={busy} onChange={e => { setLabel(e.target.value); restart(); }}>
          {(kind === 'LETTER' ? letters : shapes).map(value => <option key={value}>{value}</option>)}
        </select></label>
      </div>
      <h2>Draw {label}</h2>
      <FingerDrawingCanvas active={!busy && !result} disabled={busy || Boolean(result)}
        resetKey={run.id} startedAt={run.clock} controls={controls} cameraVideoRef={video}
        onTrajectoryChange={points => {
          const current = counters.current;
          if (current.awaitingInk && points.length > current.points) { current.corrections++; current.awaitingInk = false; }
          current.points = points.length;
          setHasInk(points.length > 0);
        }} />
      <div className="actions-row">
        <button disabled={!hasInk || busy || Boolean(result)} onClick={() => {
          if (controls.current?.undoStroke()) { counters.current.undos++; counters.current.awaitingInk = true; }
        }}>Undo</button>
        <button disabled={busy} onClick={restart}>{result ? 'Draw again' : 'Clear'}</button>
        <button disabled={busy || !hasInk || !!result || !name.trim()} onClick={() => void submit()}>{busy ? 'Checking drawing…' : 'Submit drawing'}</button>
      </div>
      {enableExpression && <details><summary>Guardian settings</summary>
        <label><input type="checkbox" checked={consent} disabled={busy || Boolean(result)} onChange={e => {
          setConsent(e.target.checked); if (!e.target.checked) setSnapshots([]);
        }} /> I am the parent or guardian and consent to up to three temporary camera snapshots for this attempt.</label>
        <WebcamMoodTracker active={!busy && !result} consent={consent} resetKey={run.id} onSnapshotsChange={setSnapshots} videoRef={video} />
      </details>}
      {result && <div role="status"><p>{result.coach_comment}</p>{result.recognition && <p>
        Recognition {result.recognition.predicted_label} · {(result.recognition.predicted_confidence * 100).toFixed(2)}% CNN confidence
      </p>}{result.experimental_expression && <p>Experimental camera label {result.experimental_expression}</p>}</div>}
    </section>}
    {tab === 'history' && <section className="card"><h2>Saved attempts</h2>
      {!historyReady && !error && <p>Loading saved attempts…</p>}
      {historyReady && !history.length && <p>No attempts for this student.</p>}
      <ul>{history.map(row => <li key={row.id}>{row.item_label} · {new Date(row.started_at).toLocaleString()} · {row.success ? 'Completed' : 'Saved'} · {row.scoring_version ?? 'legacy'}</li>)}</ul>
    </section>}
    {tab === 'vision' && <VisionLab trajectory={saved.trajectory} itemType={saved.kind} itemLabel={saved.label} />}
    {tab === 'project' && <ProjectOverview />}
    {error && <p role="alert">{error}</p>}
  </main></div>;
}
