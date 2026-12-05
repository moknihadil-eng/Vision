import type { AttemptHistoryItem, StudentInsightsResponse } from '../types';
import { DAILY_GOAL, exerciseName, exerciseProgress, letters, nextPractice, shapes, type Exercise } from '../exercises';
import CoachMascot from './CoachMascot';
import { ExerciseMark, ExercisePicker } from './ExerciseMark';
import { Button, Card, Icon, Notice, Progress } from './Kit';
import { useState } from 'react';

const categories = {
  letters: { title: 'Letter adventure', summary: 'Practice the lines and curves of the alphabet.', items: letters },
  shapes: { title: 'Shape adventure', summary: 'Draw outlines, corners, and curves.', items: shapes },
} as const;

export default function Playground({ name, history, insights, busy, failed, milestone, onStart }: {
  name: string; history: AttemptHistoryItem[]; insights: StudentInsightsResponse | null;
  busy: boolean; failed: boolean; milestone: string | null; onStart: (exercise: Exercise) => void;
}) {
  const [category, setCategory] = useState<keyof typeof categories>('letters');
  const { mastered } = exerciseProgress(history);
  const next = nextPractice(history);
  const game = insights?.gamification;
  const letterCount = [...mastered].filter(key => key.startsWith('LETTER:')).length;
  const shapeCount = [...mastered].filter(key => key.startsWith('SHAPE:')).length;
  const latestBadge = game?.badges.at(-1);
  const startLabel = history.length ? 'Continue learning' : 'Start practice';

  return <div className="nt-page nt-home" data-enter>
    <div className="nt-page-heading"><h1 tabIndex={-1}>Kids Playground</h1><p>Practice 26 letters and 4 shapes at your own pace.</p></div>
    <div className="nt-home-grid">
      <div className="nt-home-main">
        <section className="nt-welcome">
          <div className="nt-welcome-copy">
            <span className="nt-welcome-tag"><Icon name="star" size={16} /> Drawing practice</span>
            <h2>Hi, {name}!</h2>
            <p>What shall we draw today? {failed ? 'You can still start a challenge.' : next.reason}</p>
            <Button tone="primary" className="nt-welcome-action" onClick={() => onStart(next.exercise)}>{startLabel}<Icon name="arrow" /></Button>
          </div>
          <CoachMascot />
        </section>
        <section aria-labelledby="adventures">
          <div className="nt-section-head nt-adventure-heading"><div><h2 id="adventures">Choose an adventure</h2><p>Pick a path, then choose what to draw.</p></div></div>
          <div className="nt-adventure-grid">
            {(Object.entries(categories) as [keyof typeof categories, typeof categories[keyof typeof categories]][]).map(([key, info]) =>
              <button type="button" key={key} className={`nt-adventure nt-adventure-${key}`} aria-expanded={category === key} aria-controls="exercise-category"
                onClick={() => setCategory(key)}>
                <span className="nt-adventure-art" aria-hidden="true">{key === 'letters'
                  ? <><b>A</b><i>B</i></> : <><ExerciseMark exercise={shapes[2]} /><ExerciseMark exercise={shapes[0]} /></>}</span>
                <span className="nt-adventure-copy"><strong>{info.title}</strong><span>{info.summary}</span></span>
                <span className="nt-adventure-arrow"><Icon name="arrow" size={18} /></span>
              </button>)}
          </div>
          <Card className="nt-exercise-card">
            <div id="exercise-category" className="nt-section-head"><h3>{category === 'letters' ? 'Pick a letter' : 'Pick a shape'}</h3><span className="nt-tag">{categories[category].items.length} challenges</span></div>
            <ExercisePicker items={categories[category].items} mastered={mastered} onPick={onStart} />
          </Card>
        </section>
      </div>
      <aside className="nt-home-rail" aria-label="Learning progress">
        <Card>
          <div className="nt-section-head"><h2>My progress</h2><span className="nt-icon-tile mint"><Icon name="chart" /></span></div>
          {busy ? <Notice kind="loading">Loading progress…</Notice> : failed ? <Notice kind="error">Progress is unavailable right now.</Notice> : <>
            <div className="nt-progress-label"><strong>Today’s goal</strong><span>{game?.today_attempts ?? 0} / {DAILY_GOAL} drawings</span></div>
            <Progress label="Today’s drawing goal" value={game?.today_attempts ?? 0} max={DAILY_GOAL} />
            <div className="nt-progress-label"><strong>Letters mastered</strong><span>{letterCount} / {letters.length}</span></div>
            <Progress label="Letters mastered" value={letterCount} max={letters.length} />
            <div className="nt-progress-label"><strong>Shapes mastered</strong><span>{shapeCount} / {shapes.length}</span></div>
            <Progress label="Shapes mastered" value={shapeCount} max={shapes.length} />
            {game && <p className="nt-level"><Icon name="star" size={16} /> Level {game.level} <span>·</span> {game.stars} {game.stars === 1 ? 'star' : 'stars'}</p>}
          </>}
        </Card>
        <Card className={milestone ? 'nt-achievement nt-celebrate' : 'nt-achievement'}>
          <div className="nt-section-head"><h2>{milestone ? 'New milestone' : 'Achievements'}</h2><span className="nt-icon-tile gold"><Icon name="trophy" /></span></div>
          {milestone || latestBadge
            ? <><strong>{milestone || latestBadge}</strong>{game && game.badges.filter(badge => badge !== (milestone || latestBadge)).map(badge => <p key={badge} className="nt-badge"><Icon name="star" size={14} />{badge}</p>)}</>
            : <p>{busy || failed ? 'Achievements will appear when progress is available.' : 'Every drawing counts. Earn badges as you practice and improve.'}</p>}
        </Card>
        <Card className="nt-next-card">
          <h2>Next challenge</h2>
          <Button className="nt-next-action" onClick={() => onStart(next.exercise)}>
            <span className="nt-icon-tile violet"><ExerciseMark exercise={next.exercise} /></span>
            <span>Draw {exerciseName(next.exercise)}</span><Icon name="arrow" size={18} />
          </Button>
        </Card>
      </aside>
    </div>
  </div>;
}
