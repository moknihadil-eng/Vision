import { useEffect, useState } from 'react';
import { getAttemptsHistory, getStudentInsights, getUsersWithStats } from '../api';
import { attemptKey, exerciseKey, exerciseName, exerciseProgress, exercises, isCurrent } from '../exercises';
import type { AttemptHistoryItem, PracticeInsights, UserSummary } from '../types';
import { Button, Card, Icon, Metric, Notice, Progress } from './Kit';
import { trackingLabel } from './InteractionAnalysis';

const average = (values: number[]) => values.length ? values.reduce((total, value) => total + value, 0) / values.length : null;
const display = (value: number | null | undefined, suffix = '') => value == null ? 'Unavailable' : `${value.toFixed(1)}${suffix}`;
const dateTime = (value: string) => new Date(value).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
const shortDate = (value: string) => new Date(`${value}T12:00:00`).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
const errorLabels: Record<string, string> = {
  missing_stroke: 'Missing strokes', missing_sections: 'Missing sections', open_outline: 'Open outlines',
  excess_ink: 'Extra lines', proportion_mismatch: 'Proportion mismatch', different_glyph: 'Different target',
};

function Trend({ attempts, kind }: { attempts: AttemptHistoryItem[]; kind: 'quality' | 'difficulty' }) {
  const [selected, setSelected] = useState<number | null>(null);
  const days = new Map<string, number[]>();
  for (const row of attempts) {
    const value = kind === 'quality' ? row.score : row.interaction?.version === 'interaction-v2' ? row.interaction.score : null;
    if (value == null) continue;
    const day = row.started_at.slice(0, 10);
    days.set(day, [...(days.get(day) ?? []), value]);
  }
  const recent = [...days].sort(([a], [b]) => a.localeCompare(b)).slice(-16);
  if (!recent.length) return <Notice>{kind === 'quality' ? 'Current-rubric scores will appear here after a drawing is saved.' : 'No scored interaction observations match these filters.'}</Notice>;
  const dates = recent.map(([day]) => Date.parse(day));
  const span = dates.at(-1)! - dates[0];
  const points = recent.map(([day, values], index) => {
    const value = average(values)!;
    return { day, value, count: values.length, x: span ? 43 + (dates[index] - dates[0]) / span * 478 : 282, y: 154 - value * 1.35 };
  });
  const active = points[selected ?? points.length - 1] ?? points.at(-1)!;
  return <div className="nt-trend">
    <svg viewBox="0 0 552 183" aria-label={kind === 'quality' ? 'Drawing quality by day' : 'Observed difficulty by day'}>
      {[0, 25, 50, 75, 100].map(value => <g key={value}><line x1={43} x2={521} y1={154 - value * 1.35} y2={154 - value * 1.35} />
        <text x={2} y={158 - value * 1.35}>{value}</text></g>)}
      <polyline points={points.map(point => `${point.x},${point.y}`).join(' ')} />
      {points.map((point, index) => <g key={point.day} tabIndex={0} role="img"
        aria-label={`${shortDate(point.day)}: ${point.value.toFixed(1)} out of 100 across ${point.count} draws`}
        onFocus={() => setSelected(index)} onPointerEnter={() => setSelected(index)}>
        <title>{shortDate(point.day)} · {point.value.toFixed(1)} / 100 · {point.count} drawings</title>
        <circle cx={point.x} cy={point.y} r={point === active ? 6 : 4} />
      </g>)}
      <text x={points[0].x} y={177} textAnchor={points.length === 1 ? 'middle' : 'start'}>{shortDate(points[0].day)}</text>
      {points.length > 1 && <text x={521} y={177} textAnchor="end">{shortDate(points.at(-1)!.day)}</text>}
    </svg>
    <p className="nt-chart-reading">{shortDate(active.day)} <strong>{active.value.toFixed(1)} / 100</strong> · {active.count} {active.count === 1 ? 'drawing' : 'drawings'}</p>
  </div>;
}

export default function StudentsDashboard({ name, age, onStudentChange }: {
  name: string; age: number | ''; onStudentChange: (profile: { name: string; age: number | '' }) => void;
}) {
  const [roster, setRoster] = useState<UserSummary[]>([]);
  const [rosterError, setRosterError] = useState(false);
  const [snapshot, setSnapshot] = useState<{ name: string; history: AttemptHistoryItem[]; insights?: PracticeInsights; historyError: boolean; insightsError: boolean } | null>(null);
  const [refresh, setRefresh] = useState(0);
  const [period, setPeriod] = useState(0);
  const [exercise, setExercise] = useState('');
  const current = snapshot?.name === name ? snapshot : null;
  useEffect(() => {
    let active = true;
    getUsersWithStats().then(rows => { if (active) { setRoster(rows); setRosterError(false); } })
      .catch(() => { if (active) setRosterError(true); });
    return () => { active = false; };
  }, [refresh]);
  useEffect(() => {
    let active = true;
    Promise.allSettled([getAttemptsHistory(name), getStudentInsights(name)]).then(([history, insights]) => {
      if (!active) return;
      setSnapshot({
        name, history: history.status === 'fulfilled' ? history.value : [],
        insights: insights.status === 'fulfilled' ? insights.value?.practice : undefined,
        historyError: history.status === 'rejected', insightsError: insights.status === 'rejected',
      });
    });
    return () => { active = false; };
  }, [name, refresh]);

  const cutoff = Date.now() - period * 86400_000;
  const filtered = current?.history.filter(row => (!period || Date.parse(row.started_at.endsWith('Z') || /[+-]\d\d:\d\d$/.test(row.started_at)
    ? row.started_at : `${row.started_at}Z`) >= cutoff) && (!exercise || attemptKey(row) === exercise)) ?? [];
  const comparable = filtered.filter(isCurrent);
  const { recent, mastered } = exerciseProgress(filtered);
  const quality = average(comparable.map(row => row.score));
  const difficulty = average(filtered.flatMap(row => row.interaction?.version === 'interaction-v2' && row.interaction.score != null ? [row.interaction.score] : []));
  const statuses = filtered.flatMap(row => row.interaction?.version === 'interaction-v2' ? [row.interaction.tracking_status] : []);
  const camera = statuses.filter(status => status === 'observed' || status === 'limited');
  const interruptions = camera.filter(status => status === 'limited').length;
  const practice = current?.insights;

  return <div className="nt-page nt-supervisor" data-enter>
    <div className="nt-page-heading"><h1 tabIndex={-1}>Supervisor Dashboard</h1>
      <p>Review saved drawings, learning progress, and camera tracking for one student at a time.</p></div>
    <Card className="nt-dashboard-filters"><Icon name="user" />
      <label>Student<select value={name} onChange={event => {
        const student = roster.find(row => row.name === event.target.value);
        if (student) onStudentChange({ name: student.name, age: student.age ?? '' });
      }}>
        {!roster.some(row => row.name === name) && <option value={name}>{name}{age !== '' ? ` · age ${age}` : ''}</option>}
        {roster.map(row => <option key={row.name} value={row.name}>{row.name}</option>)}
      </select></label>
      <label>Date range<select value={period} onChange={event => setPeriod(Number(event.target.value))}>
        <option value={0}>All dates</option><option value={7}>Last 7 days</option><option value={30}>Last 30 days</option><option value={90}>Last 90 days</option>
      </select></label>
      <label>Exercise<select value={exercise} onChange={event => setExercise(event.target.value)}>
        <option value="">All exercises</option>{exercises.map(item => <option key={exerciseKey(item)} value={exerciseKey(item)}>{exerciseName(item)}</option>)}
      </select></label>
    </Card>
    {(rosterError || current?.historyError || current?.insightsError) && <Notice kind="error">
      Some student data could not load. <Button onClick={() => { setSnapshot(null); setRefresh(value => value + 1); }}>Retry</Button>
    </Notice>}
    {!current ? <Notice kind="loading">Loading student history…</Notice> : <>
      <div className="nt-metric-grid">
        <Metric label="Saved drawings" value={current.historyError ? 'Unavailable' : filtered.length} detail="All scoring versions in this view" />
        <Metric label="Mean drawing quality" value={display(quality, ' / 100')} detail="Current rubric, matching attempts" />
        <Metric label="Recent target recognition" value={display(practice?.recognition_success_rate, '%')} detail="Geometric target matching across recent student attempts" />
        <Metric label="Camera interruptions" value={camera.length ? `${interruptions} / ${camera.length}` : 'Unavailable'} detail="Current-version webcam attempts with confirmed hand or device interruptions" />
      </div>
      <div className="nt-dashboard-grid">
        <Card><h2>Drawing quality over time</h2><p>Daily averages for geometry-v1. Up to 16 measured days are shown.</p><Trend key={`quality:${name}:${period}:${exercise}`} attempts={comparable} kind="quality" /></Card>
        <Card><h2>Observed interaction difficulty</h2><p>{difficulty == null ? 'Difficulty requires sufficient observed drawing signals.' : `Average ${display(difficulty, ' / 100')} from scored observations. Higher values indicate more observed difficulty.`}</p>
          <Trend key={`difficulty:${name}:${period}:${exercise}`} attempts={filtered} kind="difficulty" /></Card>
        <Card><h2>Letter and shape mastery</h2><p>Mastery means passing at least two of the last three current-rubric attempts for a target in this view.</p>
          {(['LETTER', 'SHAPE'] as const).map(type => {
            const items = exercises.filter(item => item.type === type && (!exercise || exerciseKey(item) === exercise));
            const count = items.filter(item => mastered.has(exerciseKey(item))).length;
            const label = type === 'LETTER' ? 'Letter mastery' : 'Shape mastery';
            return items.length > 0 && <div className="nt-mastery-group" key={type}>
              <div className="nt-progress-label"><strong>{label}</strong><span>{current.historyError ? 'Unavailable' : `${count} / ${items.length}`}</span></div>
              {!current.historyError && <><Progress label={label} value={count} max={items.length} /><div className="nt-mastery-chips">
                {items.map(item => {
                  const key = exerciseKey(item);
                  const status = mastered.has(key) ? 'Mastered' : recent.has(key) ? 'In practice' : 'Unpracticed';
                  return <span key={key} className={status === 'Mastered' ? 'is-mastered' : ''} title={status} aria-label={`${exerciseName(item)}: ${status}`}>{exerciseName(item)}{status === 'Mastered' && ' ✓'}</span>;
                })}
              </div></>}
            </div>;
          })}
        </Card>
        <Card><h2>Recurring errors and recommendations</h2><p>These patterns use recent comparable student attempts across all exercises and dates.</p>
          {practice?.common_errors.length ? <ul className="nt-patterns">{practice.common_errors.map(row =>
            <li key={row.code}><span>{errorLabels[row.code] ?? row.code.replaceAll('_', ' ')}</span><strong>{row.count} attempts</strong></li>)}</ul>
            : <Notice>{current.insightsError ? 'Practice insights are unavailable.' : 'No recurring structural errors have been reported.'}</Notice>}
          {practice?.recommendations.map(item => <div className="nt-recommendation" key={item.code}><Icon name="hint" size={18} />
            <div>{item.message}<small>{Object.entries(item.evidence).map(([key, value]) => `${key.replaceAll('_', ' ')}: ${value}`).join(' · ')}</small></div>
          </div>)}
          {practice?.item_trends.filter(row => row.quality_change != null || row.difficulty_change != null).map(row =>
            <p className="nt-item-trend" key={`${row.item_type}:${row.label}`}><strong>{row.label}</strong> · {row.attempts} attempts
              {row.quality_change != null && ` · quality change ${row.quality_change.toFixed(1)} points`}
              {row.difficulty_change != null && ` · difficulty change ${row.difficulty_change.toFixed(1)} points`}
            </p>)}
        </Card>
      </div>
      <Card><div className="nt-section-head"><div><h2>Recent attempts</h2><p>{filtered.length ? `Showing the latest ${Math.min(filtered.length, 40)} of ${filtered.length} matching drawings.` : 'Saved drawings appear here.'}</p></div></div>
        {filtered.length ? <div className="nt-table-wrap" role="region" aria-label="Recent attempt history" tabIndex={0}><table>
          <thead><tr><th>Date</th><th>Exercise</th><th>Score</th><th>Rubric</th><th>Completion</th><th>Tracking</th><th>Difficulty</th></tr></thead>
          <tbody>{filtered.slice(0, 40).map(row => <tr key={row.id}>
            <td>{dateTime(row.started_at)}</td><th scope="row">{row.item_label}</th><td>{row.score.toFixed(1)}</td>
            <td><span className="nt-tag">{row.scoring_version === 'legacy' || !row.scoring_version ? 'Legacy' : row.scoring_version}</span></td>
            <td>{row.success ? 'Completed' : 'In practice'}</td>
            <td>{row.interaction ? trackingLabel(row.interaction) : 'Unavailable'}</td>
            <td>{row.interaction?.score == null ? 'Unavailable' : `${row.interaction.category} · ${row.interaction.score} (${row.interaction.version})`}</td>
          </tr>)}</tbody>
        </table></div> : <Notice>{current.historyError ? 'Attempt history is unavailable.' : current.history.length ? 'No attempts match these filters.' : 'This student has no saved drawings yet.'}</Notice>}
      </Card>
    </>}
  </div>;
}
