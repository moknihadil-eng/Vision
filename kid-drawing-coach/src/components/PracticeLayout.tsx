import { useEffect, useRef, useState, type ReactNode } from 'react';
import { adjacentExercise, exerciseName, type Exercise } from '../exercises';
import { ExerciseMark } from './ExerciseMark';
import { Button, Card, Icon, Notice } from './Kit';

export default function PracticeLayout({ exercise, hasInk, busy, completed, error, goHome, onPick, undo, clear, submit, renderCanvas, feedback, guardian }: {
  exercise: Exercise; hasInk: boolean; busy: boolean; completed: boolean; error: string | null;
  goHome: () => void; onPick: (exercise: Exercise) => void; undo: () => void; clear: () => void; submit: () => void;
  renderCanvas: (guide: boolean) => ReactNode; feedback: ReactNode; guardian: ReactNode;
}) {
  const [guide, setGuide] = useState(false);
  const [focused, setFocused] = useState(false);
  const feedbackSlot = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (completed) feedbackSlot.current?.querySelector('h2')?.focus();
  }, [completed]);
  useEffect(() => {
    if (!focused) return;
    function escape(event: KeyboardEvent) { if (event.key === 'Escape') setFocused(false); }
    window.addEventListener('keydown', escape);
    return () => window.removeEventListener('keydown', escape);
  }, [focused]);
  const previous = adjacentExercise(exercise, -1);
  const next = adjacentExercise(exercise, 1);
  return <div className={`nt-page nt-practice${focused ? ' nt-focus-mode' : ''}`} data-enter>
    <nav className="nt-practice-nav" aria-label="Practice navigation">
      <Button tone="quiet" disabled={busy} onClick={goHome}><Icon name="back" />Playground</Button>
      <div className="nt-actions"><Button disabled={busy} onClick={() => onPick(previous)}><Icon name="back" size={16} />Previous</Button>
        <Button disabled={busy} onClick={() => onPick(next)}>Next<Icon name="arrow" size={16} /></Button></div>
    </nav>
    <div className="nt-practice-grid">
      <aside className="nt-target-side">
        <Card className="nt-target-card">
          <p className="nt-tag">{exercise.type === 'LETTER' ? 'Letter practice' : 'Shape practice'}</p>
          <h1 tabIndex={-1}>Draw {exerciseName(exercise)}</h1>
          <div className={`nt-target-mark ${exercise.type === 'SHAPE' ? 'shape' : ''}`}><ExerciseMark exercise={exercise} /></div>
          <p>Look at the example, then make it your own.</p>
        </Card>
        <div className="nt-practice-tip"><Icon name="hint" /><span>Want help getting started? Turn on the dotted guide.</span></div>
      </aside>
      <div className="nt-workspace">
        <Card className="nt-drawing-card">
          <div className="nt-section-head nt-drawing-head">
            <div><h2>Drawing board</h2><p>{completed ? 'Your submitted drawing' : 'Use your mouse, touch, or camera.'}</p></div>
            <Button aria-pressed={focused} onClick={() => setFocused(value => !value)}><Icon name="expand" size={18} />{focused ? 'Exit focus' : 'Focus mode'}</Button>
          </div>
          {renderCanvas(guide)}
          <div className="nt-drawing-toolbar">
            <div className="nt-actions">
              <Button disabled={!hasInk || busy || completed} onClick={undo}><Icon name="undo" size={17} />Undo</Button>
              <Button disabled={!hasInk || busy || completed} onClick={clear}><Icon name="clear" size={17} />Clear</Button>
              <Button disabled={busy || completed} aria-pressed={guide} onClick={() => setGuide(value => !value)}><Icon name="hint" size={17} />{guide ? 'Hide guide' : 'Show guide'}</Button>
            </div>
            <Button tone="primary" disabled={!hasInk || busy || completed} onClick={submit}><Icon name="check" size={19} />{busy ? 'Checking drawing…' : 'Submit drawing'}</Button>
          </div>
          {busy && <Notice kind="loading">Checking your lines and saving your drawing…</Notice>}
          {error && <Notice kind="error">{error}</Notice>}
          {guardian}
        </Card>
        <div ref={feedbackSlot}>{feedback}</div>
      </div>
    </div>
  </div>;
}
