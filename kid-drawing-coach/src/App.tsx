import { useEffect, useRef, useState } from 'react';
import { createAttempt, getAttemptsHistory, getFeatures, getStudentInsights } from './api';
import { adjacentExercise, attemptKey, exerciseKey, exerciseName, exerciseProgress, isCurrent, letters, type Exercise } from './exercises';
import { PRODUCT_NAME } from './product';
import { DRAWING_CANVAS, type AttemptHistoryItem, type AttemptResponse, type InputMode, type StudentInsightsResponse, type TrackingEvent, type TrajectoryPoint } from './types';
import FingerDrawingCanvas, { type DrawingControls } from './components/FingerDrawingCanvas';
import DrawingEvaluation, { drawingStrength } from './components/DrawingEvaluation';
import PracticeLayout from './components/PracticeLayout';
import Playground from './components/Playground';
import StudentsDashboard from './components/StudentDashboard';
import VisionLab from './components/VisionLab';
import ProjectOverview from './components/ProjectOverview';
import WebcamMoodTracker from './components/WebcamMoodTracker';
import { ExerciseMark } from './components/ExerciseMark';
import { Button, Dialog, Icon } from './components/Kit';

type Mode = 'playground' | 'supervisor' | 'vision';
type Profile = { name: string; age: number | '' };
type StudentData = { name: string; history: AttemptHistoryItem[]; insights: StudentInsightsResponse | null; failed: boolean };
const modes = [
  { id: 'playground', label: 'Kids Playground', icon: 'home' },
  { id: 'supervisor', label: 'Supervisor Dashboard', icon: 'chart' },
  { id: 'vision', label: 'Vision Lab', icon: 'lab' },
] as const;

function readPreference(key: string) {
  try { return window.localStorage.getItem(key); } catch { return null; }
}
function savePreference(key: string, value: string) {
  try { window.localStorage.setItem(key, value); } catch { /* Preferences remain available for this session. */ }
}
function getProfile(): Profile {
  try {
    const saved = JSON.parse(readPreference('neurotrace.profile') ?? 'null');
    if (typeof saved?.name === 'string' && saved.name.trim()) return { name: saved.name, age: typeof saved.age === 'number' ? saved.age : '' };
  } catch { /* Use the prior default for a new browser. */ }
  return { name: 'Amine', age: 8 };
}
function locationMode(): Mode {
  const mode = location.hash.slice(1);
  if (mode === 'supervisor') return mode;
  return mode === 'vision' || mode.startsWith('vision-') ? 'vision' : 'playground';
}
const captureTelemetry = () => ({
  corrections: 0, undos: 0, restarts: 0, pendingCorrection: false, pointCount: 0,
  modes: new Set<InputMode>(), events: [] as TrackingEvent[], overflow: false,
});

function ProfileDialog({ profile, save, close }: { profile: Profile; save: (value: Profile) => void; close: () => void }) {
  const [draft, setDraft] = useState(profile);
  return <Dialog title="Student profile" onClose={close}>
    <p>Use the same name to find your saved drawings.</p>
    <form onSubmit={event => {
      event.preventDefault();
      if (draft.name.trim()) save({ ...draft, name: draft.name.trim() });
    }}>
      <label>Student name <input autoFocus required maxLength={100} value={draft.name} onChange={event => setDraft({ ...draft, name: event.target.value })} /></label>
      <label>Age <input type="number" min={1} max={120} value={draft.age} onChange={event => setDraft({ ...draft, age: event.target.value === '' ? '' : Number(event.target.value) })} /></label>
      <Button tone="primary" type="submit">Save student profile</Button>
    </form>
  </Dialog>;
}

export default function App() {
  const [profile, setProfile] = useState(getProfile);
  const [profileOpen, setProfileOpen] = useState(false);
  const [muted, setMuted] = useState(() => readPreference('neurotrace.sound') !== 'on');
  const [mode, setMode] = useState(locationMode);
  const [exercise, setExercise] = useState<Exercise>(letters[0]);
  const [practicing, setPracticing] = useState(false);
  const [run, setRun] = useState({ id: 0, wall: 0, clock: 0 });
  const [hasInk, setHasInk] = useState(false);
  const [savedDrawing, setSavedDrawing] = useState({ exercise: letters[0], points: [] as TrajectoryPoint[] });
  const [result, setResult] = useState<AttemptResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [milestone, setMilestone] = useState<string | null>(null);
  const [studentData, setStudentData] = useState<StudentData | null>(null);
  const [revision, refreshProgress] = useState(0);
  const [labFromDrawing, setLabFromDrawing] = useState(false);
  const [expressionEnabled, setExpressionEnabled] = useState(false);
  const [expressionConsent, setExpressionConsent] = useState(false);
  const [faceSnapshots, setFaceSnapshots] = useState<string[]>([]);
  const cameraVideoRef = useRef<HTMLVideoElement>(null);
  const drawingControls = useRef<DrawingControls>(null);
  const telemetry = useRef(captureTelemetry());
  const submitting = useRef(false);
  const main = useRef<HTMLElement>(null);
  const initialPage = useRef(true);

  const data = studentData?.name === profile.name ? studentData : null;
  const history = data?.history ?? [];

  useEffect(() => {
    document.title = PRODUCT_NAME;
    const sync = () => {
      const next = locationMode();
      if (next !== 'playground') {
        setPracticing(false);
        setExpressionConsent(false);
        setFaceSnapshots([]);
      }
      setMode(next);
    };
    window.addEventListener('popstate', sync);
    return () => window.removeEventListener('popstate', sync);
  }, []);

  useEffect(() => {
    if (initialPage.current) { initialPage.current = false; return; }
    main.current?.querySelector('h1')?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }, [mode, practicing, exercise]);

  useEffect(() => {
    let active = true;
    Promise.allSettled([getAttemptsHistory(profile.name), getStudentInsights(profile.name)]).then(([attempts, insights]) => {
      if (!active) return;
      setStudentData({
        name: profile.name, history: attempts.status === 'fulfilled' ? attempts.value : [],
        insights: insights.status === 'fulfilled' ? insights.value : null,
        failed: attempts.status === 'rejected' || insights.status === 'rejected',
      });
    });
    return () => { active = false; };
  }, [profile.name, revision]);

  useEffect(() => {
    let active = true;
    getFeatures().then(flags => { if (active) setExpressionEnabled(flags.experimental_expression); }).catch(() => {});
    return () => { active = false; };
  }, []);

  function sound(message: string) {
    if (muted || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(message));
  }

  function recordCurrentDrawing() {
    const points = drawingControls.current?.getTrajectory();
    if (points?.length) setSavedDrawing({ exercise, points });
  }

  function navigate(next: Mode, useDrawing = false) {
    if (submitting.current) return;
    recordCurrentDrawing();
    if (practicing) {
      setPracticing(false);
      setExpressionConsent(false);
      setFaceSnapshots([]);
    }
    setLabFromDrawing(useDrawing);
    setMode(next);
    const hash = next === 'playground' ? '' : `#${next}`;
    if (location.hash !== hash) window.history.pushState(null, '', hash || location.pathname + location.search);
  }

  function start(next: Exercise, restart = false) {
    if (submitting.current) return;
    if (!restart) recordCurrentDrawing();
    const previous = restart ? telemetry.current : null;
    telemetry.current = {
      ...captureTelemetry(), corrections: previous?.corrections ?? 0, undos: previous?.undos ?? 0,
      restarts: previous ? previous.restarts + 1 : 0,
    };
    const wall = Date.now(), clock = performance.now();
    setRun(current => ({ id: current.id + 1, wall, clock }));
    setExercise(next);
    setPracticing(true);
    setHasInk(false);
    setExpressionConsent(false);
    setFaceSnapshots([]);
    setResult(null);
    setError(null);
    if (!restart) sound(`Let’s draw ${exerciseName(next)}.`);
  }

  function updateProfile(next: Profile) {
    if (next.name !== profile.name) {
      setPracticing(false);
      setMilestone(null);
      setSavedDrawing({ exercise: letters[0], points: [] });
      setExpressionConsent(false);
      setFaceSnapshots([]);
      setStudentData(null);
    }
    setProfile(next);
    savePreference('neurotrace.profile', JSON.stringify(next));
    setProfileOpen(false);
  }

  async function finish() {
    if (submitting.current || result) return;
    const points = drawingControls.current?.getTrajectory() ?? [];
    if (!points.length) return;
    submitting.current = true;
    const current = telemetry.current;
    const elapsedMs = performance.now() - run.clock;
    const inputModes = [...current.modes];
    const trackingComplete = !current.overflow && current.events.length < 512;
    const consent = expressionEnabled && expressionConsent;
    setBusy(true);
    setError(null);
    setExpressionConsent(false);
    setFaceSnapshots([]);
    try {
      const response = await createAttempt({
        user_name: profile.name, user_age: profile.age === '' ? null : profile.age,
        item_type: exercise.type, item_label: exercise.label, trajectory: points, ...DRAWING_CANVAS,
        started_at: new Date(run.wall).toISOString(),
        ended_at: new Date(run.wall + elapsedMs).toISOString(),
        num_corrections: current.corrections, num_undos: current.undos,
        face_mood: null, drawing_base64: null, face_expression_consent: consent, face_snapshots: consent ? faceSnapshots : [],
        interaction_input: {
          corrections: current.corrections, undos: current.undos, restarts: current.restarts,
          tracking_events: trackingComplete ? [...current.events, { state: 'completed', t: elapsedMs / 1000 }] : [],
          tracking_events_complete: trackingComplete,
          input_mode: inputModes.length > 1 ? 'mixed' : inputModes[0] ?? null,
          input_modes: inputModes,
        },
      });
      const key = exerciseKey(exercise);
      const previous = history.filter(attempt => isCurrent(attempt) && attemptKey(attempt) === key);
      const newMastery = response.success && !exerciseProgress(history).mastered.has(key) && previous.slice(0, 2).some(attempt => attempt.success);
      const improved = previous.length && response.score >= Math.max(...previous.map(attempt => attempt.score)) + 5;
      const achievement = response.evaluation?.scoring_version === 'geometry-v1' && data && !data.failed
        ? newMastery ? `${exerciseName(exercise)} mastered` : improved ? `New personal best for ${exerciseName(exercise)}` : null
        : null;
      setMilestone(achievement);
      setResult(response);
      setSavedDrawing({ exercise, points });
      sound(drawingStrength(response) || (response.success ? 'You completed the challenge!' : 'Your drawing is saved.'));
      refreshProgress(value => value + 1);
    } catch {
      setError('We couldn’t save your drawing. Your lines are still here. Try submitting again.');
    } finally {
      submitting.current = false;
      setBusy(false);
    }
  }

  return <>
    <a className="nt-skip" href="#main-content" onClick={event => {
      event.preventDefault();
      main.current?.focus();
    }}>Skip to content</a>
    <header className="nt-header">
      <div className="nt-header-inner">
        <Button tone="quiet" className="nt-brand" disabled={busy} onClick={() => navigate('playground')}><span className="nt-brand-mark"><Icon name="trace" size={24} /></span>{PRODUCT_NAME}</Button>
        <nav aria-label="Main navigation" className="nt-main-nav">
          {modes.map(item => <Button tone="quiet" key={item.id} disabled={busy} aria-current={mode === item.id ? 'page' : undefined}
            onClick={() => navigate(item.id)}><Icon name={item.icon} size={18} /><span>{item.label}</span></Button>)}
        </nav>
        <div className="nt-header-actions">
          <Button tone="quiet" className="nt-sound" aria-label={muted ? 'Turn sound on' : 'Mute sound'} onClick={() => {
            setMuted(!muted);
            savePreference('neurotrace.sound', muted ? 'on' : 'off');
            if (!muted) window.speechSynthesis?.cancel();
          }}><Icon name={muted ? 'muted' : 'sound'} size={19} /></Button>
          <Button tone="quiet" className="nt-profile" disabled={busy} onClick={() => setProfileOpen(true)} aria-label={`Student profile, ${profile.name}`}>
            <span className="nt-avatar">{profile.name.slice(0, 1).toUpperCase()}</span><span>{profile.name}</span>
          </Button>
        </div>
      </div>
    </header>
    <main id="main-content" ref={main} tabIndex={-1}>
      {mode === 'playground' && (practicing
        ? <PracticeLayout exercise={exercise} hasInk={hasInk} busy={busy} completed={Boolean(result)} error={error}
          goHome={() => navigate('playground')} onPick={start} clear={() => start(exercise, true)} submit={() => void finish()}
          undo={() => { if (drawingControls.current?.undoStroke()) { telemetry.current.undos++; telemetry.current.pendingCorrection = true; } }}
          renderCanvas={guide => <FingerDrawingCanvas active={!busy && !result} disabled={busy || Boolean(result)}
            resetKey={run.id} startedAt={run.clock} controls={drawingControls} cameraVideoRef={cameraVideoRef}
            guide={guide && !result ? <ExerciseMark exercise={exercise} dotted /> : undefined}
            onTrajectoryChange={points => {
              const current = telemetry.current;
              if (current.pendingCorrection && points.length > current.pointCount) {
                current.corrections++;
                current.pendingCorrection = false;
              }
              current.pointCount = points.length;
              setHasInk(points.length > 0);
            }}
            onInputMode={input => telemetry.current.modes.add(input)}
            onTrackingEvent={event => {
              if (submitting.current) return;
              const current = telemetry.current;
              if (current.events.length < 512) current.events.push(event);
              else current.overflow = true;
            }}
          />}
          feedback={result && <DrawingEvaluation result={result} exercise={exercise} milestone={milestone}
            retry={() => start(exercise)} next={() => start(adjacentExercise(exercise, 1))} openLab={() => navigate('vision', true)} />}
          guardian={expressionEnabled && <details className="nt-guardian"><summary>Guardian settings</summary>
            <label className="nt-consent"><input type="checkbox" checked={expressionConsent} disabled={busy || Boolean(result)}
              onChange={event => { setExpressionConsent(event.target.checked); if (!event.target.checked) setFaceSnapshots([]); }} />
              I am the parent or guardian and consent to up to three temporary camera snapshots for this attempt.
            </label>
            <WebcamMoodTracker active={!busy && !result} consent={expressionConsent}
              resetKey={run.id} onSnapshotsChange={setFaceSnapshots} videoRef={cameraVideoRef} />
          </details>}
        />
        : <Playground name={profile.name} history={history} insights={data?.insights ?? null}
          busy={!data} failed={data?.failed ?? false} milestone={milestone} onStart={start} />)}
      {mode === 'supervisor' && <StudentsDashboard name={profile.name} age={profile.age} onStudentChange={updateProfile} />}
      {mode === 'vision' && <div className="nt-page nt-lab-page" data-enter>
        <VisionLab trajectory={savedDrawing.points} itemType={savedDrawing.exercise.type} itemLabel={savedDrawing.exercise.label} preferDrawing={labFromDrawing} />
        <details className="nt-project"><summary>Project and scoring notes</summary><ProjectOverview /></details>
      </div>}
    </main>
    {profileOpen && <ProfileDialog profile={profile} save={updateProfile} close={() => setProfileOpen(false)} />}
  </>;
}
