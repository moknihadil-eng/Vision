import { exerciseName, type Exercise } from '../exercises';
import type { AttemptResponse, ScoringDimension } from '../types';
import { InteractionAnalysis } from './InteractionAnalysis';
import { Button, Card, Icon, Progress } from './Kit';

const dimensions: [ScoringDimension, string, string][] = [
  ['structural_similarity', 'Structural similarity', 'Your lines follow the target’s outline.'],
  ['stroke_completeness', 'Completeness', 'You drew the main parts of the target.'],
  ['proportion_accuracy', 'Proportion accuracy', 'The width and height are close to the reference.'],
  ['stroke_smoothness', 'Smoothness', 'You kept the lines steady.'],
  ['excess_ink_control', 'Excess ink control', 'You kept extra marks to a minimum.'],
];

export function drawingStrength(result: AttemptResponse): string {
  const scores = result.evaluation?.components;
  if (!scores) return '';
  const best = dimensions.reduce((a, b) => scores[a[0]] >= scores[b[0]] ? a : b);
  return scores[best[0]] >= 75 ? best[2] : '';
}

export default function DrawingEvaluation({ result, exercise, milestone, retry, next, openLab }: {
  result: AttemptResponse; exercise: Exercise; milestone: string | null; retry: () => void; next: () => void; openLab: () => void;
}) {
  const evaluation = result.evaluation;
  const strength = drawingStrength(result);
  const tips = [...new Set(evaluation?.errors.map(item => item.message) ?? [])].slice(0, 2);
  const correction = evaluation?.overlay_image ?? evaluation?.reference_image;
  return <Card className={result.success ? 'nt-feedback nt-celebrate' : 'nt-feedback'}>
    <div className="nt-feedback-heading">
      <span className={`nt-icon-tile ${result.success ? 'gold' : 'violet'}`}><Icon name={result.success ? 'trophy' : 'pencil'} /></span>
      <div><h2 tabIndex={-1}>{result.success ? `You drew ${exerciseName(exercise)}!` : 'Your drawing is saved'}</h2>
        <p>{strength || (result.success ? 'Your drawing matched the challenge.' : 'You finished a practice drawing.')}</p></div>
    </div>
    {milestone && <p className="nt-milestone"><Icon name="star" size={18} />{milestone}</p>}
    {tips.length > 0 ? <div className="nt-feedback-tip"><strong>Try this next time</strong><ul>{tips.map(tip => <li key={tip}>{tip}</li>)}</ul></div>
      : !evaluation && result.coach_comment && <p>{result.coach_comment}</p>}
    {evaluation && <div className="nt-feedback-images">
      <figure><figcaption>Your drawing</figcaption><img src={evaluation.original_image} alt="Ink captured during this attempt" /></figure>
      {correction && <figure><figcaption>{evaluation.overlay_image ? 'Where to look' : 'Reference'}</figcaption>
        <img src={correction} alt={evaluation.overlay_image ? 'Drawing aligned with the reference and color-coded corrections' : 'Reference outline'} />
        {evaluation.overlay_image && <ul className="nt-overlay-key" aria-label="Drawing overlay legend">
          <li><i style={{background: '#15803d'}} />Matched</li><li><i style={{background: '#dc2626'}} />Missing</li>
          <li><i style={{background: '#c24c0c'}} />Extra</li><li><i style={{background: '#9ca3af'}} />Reference</li>
        </ul>}
      </figure>}
    </div>}
    <div className="nt-actions"><Button onClick={retry}><Icon name="undo" />Try again</Button>
      <Button tone="primary" onClick={next}>Next challenge<Icon name="arrow" /></Button>
    </div>
    <details className="nt-feedback-detail"><summary>Detailed analysis</summary>
      {evaluation ? <>
        <div className="nt-detail-summary">
          <p><strong>Drawing execution quality</strong><br />{evaluation.quality.toFixed(1)} / 100</p>
          <p><strong>Recognition result</strong><br />{evaluation.predicted_label?.split(':').at(-1) ?? 'Model unavailable'}</p>
          <p><strong>Recognition confidence</strong><br />{evaluation.predicted_confidence == null ? 'Unavailable' : `${(evaluation.predicted_confidence * 100).toFixed(1)}%`}</p>
        </div>
        <div className="nt-dimension-list">{dimensions.map(([key, label]) => <div key={key}>
          <div className="nt-progress-label"><strong>{label}</strong><span>{evaluation.components[key].toFixed(0)} / 100</span></div>
          <Progress label={label} value={evaluation.components[key]} />
        </div>)}</div>
        <Button tone="quiet" onClick={openLab}>Inspect in Vision Lab<Icon name="arrow" size={16} /></Button>
      </> : <p>Legacy score {result.score.toFixed(1)} / 100.</p>}
      {result.interaction && <InteractionAnalysis result={result.interaction} />}
      {result.experimental_expression && <p>Experimental expression label: {result.experimental_expression === 'UNKNOWN' ? 'Unavailable' : result.experimental_expression}</p>}
    </details>
  </Card>;
}
