import type { InteractionResult, PracticeInsights, Recommendation } from '../types';

const trackingText = {
  observed: 'Camera tracking observed',
  limited: 'Camera tracking interrupted',
  unavailable: 'Camera tracking unavailable',
  not_applicable: 'Camera tracking not applicable to this drawing',
  unknown: 'Tracking data unavailable',
};

const cameraStateText: Partial<Record<NonNullable<InteractionResult['camera_state']>, string>> = {
  permission: 'Waiting for camera permission',
  permission_denied: 'Camera permission denied',
  initializing: 'Camera was initializing',
  ready: 'Camera ready',
  tracked: 'Hand detected',
  lost: 'Hand was out of view at submission',
  interrupted: 'Camera disconnected or inference stopped unexpectedly',
  stopped: 'Camera stopped intentionally',
  completed: 'Camera session completed',
  unavailable: 'Camera could not initialize',
};

export function trackingLabel(result: InteractionResult) {
  if (result.version === 'interaction-v1' && result.tracking_status === 'limited') return 'Legacy camera reliability record';
  const state = result.camera_state && cameraStateText[result.camera_state];
  return state ? `${trackingText[result.tracking_status]} · ${state}` : trackingText[result.tracking_status];
}

const components: Record<string, string> = {
  corrections_restarts: 'Corrections and restarts',
  repeated_unsuccessful: 'Repeated unfinished attempts',
  stroke_errors: 'Missing and extra strokes',
  relative_hesitation: 'Stationary pauses relative to your baseline',
  recent_progression: 'Recent quality changes',
};
const measurements: [string, string, string, string?][] = [
  ['corrections', 'Corrections', 'An undone stroke followed by another stroke.'],
  ['undos', 'Undo actions', 'Strokes removed using Undo.'],
  ['restarts', 'Restarts', 'Times drawing was restarted before submitting.'],
  ['prior_same_item_attempts', 'Recent prior attempts', 'Comparable recent attempts on this target.'],
  ['active_drawing_seconds', 'Observed drawing time', 'Time between closely sampled moving points within a stroke.', ' s'],
  ['attempt_seconds', 'Attempt duration', 'Elapsed monotonic time from start to submission.', ' s'],
  ['stroke_count', 'Saved strokes', 'Independent strokes in the submitted drawing.'],
  ['stationary_periods', 'Stationary periods', 'Observed pauses within camera strokes. Pen-up and tracking gaps are excluded.'],
  ['stationary_seconds', 'Observed stationary time', 'Seconds within measured stationary periods.', ' s'],
  ['stroke_completion_percent', 'Reference coverage', 'Share of the reference centerline reached by drawing.', '%'],
  ['structural_similarity', 'Structural similarity', 'Geometric similarity to the target outline.', ' / 100'],
  ['missing_stroke_regions', 'Missing named strokes', 'Reference regions flagged by geometry.'],
  ['excess_ink_percent', 'Extra ink', 'Share of the drawn centerline outside the reference tolerance.', '%'],
  ['movement_variability', 'Line variability', 'Geometric variation along strokes, excluding intended corners.'],
  ['tracking_losses', 'Hand tracking losses', 'Confirmed hand tracking gaps during webcam use.'],
  ['tracking_loss_seconds', 'Time without hand tracking', 'Total duration of confirmed gaps.', ' s'],
  ['quality_change', 'Recent quality change', 'Change between earlier and later comparable attempts on the same target.', ' pts'],
];
const errors: Record<string, string> = {
  missing_stroke: 'Missing strokes', missing_sections: 'Missing sections', open_outline: 'Open outlines',
  excess_ink: 'Extra lines', proportion_mismatch: 'Proportions', different_glyph: 'Different target',
};

function Recommendations({ items }: { items: Recommendation[] }) {
  if (!items.length) return null;
  return <ul aria-label="Practice recommendations" style={{ paddingLeft: 20 }}>
    {items.map(item => <li key={item.code} title={Object.entries(item.evidence)
      .map(([key, value]) => `${key.replaceAll('_', ' ')}: ${value}`).join(' · ')}>{item.message}</li>)}
  </ul>;
}

export function InteractionAnalysis({ result }: { result: InteractionResult }) {
  const describe = (key: string) => components[key] ?? key;
  return (
    <section aria-label="Interaction analysis" style={{ marginTop: 12, fontSize: 14 }}>
      <p style={{ margin: '0 0 4px' }}><strong>Interaction difficulty</strong>{' '}
        {result.score == null ? 'Insufficient evidence for an estimate' : `${result.category} · ${result.score.toFixed(0)} / 100`}</p>
      <p style={{ margin: '0 0 4px' }} title="Share of rubric weights with observations. This is not prediction confidence.">
        Evidence coverage {(result.evidence_coverage * 100).toFixed(0)}%
      </p>
      <p style={{ margin: '0 0 4px' }} title="Technical tracking interruptions are evaluated separately from behavior.">
        {trackingLabel(result)}
      </p>
      {result.input_mode && <p>Drawing input {result.input_modes?.join(', ') || result.input_mode}</p>}
      {result.metrics.prior_same_item_attempts === 0 && <p>First comparable attempt for this exercise. History-based signals need more practice.</p>}
      {result.contributing_factors.length > 0 && <p>Contributing factors {result.contributing_factors.map(describe).join(', ')}.</p>}
      <details open={result.score == null}>
        <summary>Observed metrics and scoring signals</summary>
        <ul style={{ paddingLeft: 20 }}>
          {measurements.map(([key, label, tip, unit = '']) => {
            const value = result.metrics[key];
            return <li key={key} title={tip}>{label}: {value == null ? 'Unavailable' : `${value}${unit}`}</li>;
          })}
        </ul>
        <ul style={{ paddingLeft: 20 }} title="Higher component values indicate more observed interaction difficulty.">
          {Object.entries(result.components).map(([key, value]) =>
            <li key={key}>{describe(key)} · {value == null ? result.unavailable_reasons?.[key] ?? 'Unavailable' : `${value} / 100`}</li>)}
        </ul>
      </details>
      <Recommendations items={result.recommendations} />
    </section>
  );
}

export function PracticeSummary({ practice }: { practice: PracticeInsights }) {
  return (
    <section aria-label="Practice insights" style={{ fontSize: 13, marginBottom: 12 }}>
      <h4 style={{ margin: '6px 0' }}>Practice insights</h4>
      {practice.recent_quality == null ? <p>More comparable attempts are needed to report learning patterns.</p> : (
        <p title="Recent attempts scored by the current rubric with usable drawing evidence.">
          Recent quality {practice.recent_quality} / 100 · Recognition matches {practice.recognition_success_rate == null ? 'Unavailable' : `${practice.recognition_success_rate}%`}
          {' '}· Average corrections {practice.average_corrections ?? 'Unavailable'}
        </p>
      )}
      {practice.tracking_attempts > 0 && (
        <p title="Camera attempts with limited or unavailable tracking. Mouse or touch attempts are excluded.">
          Camera issues in {practice.tracking_issue_attempts} of {practice.tracking_attempts} observed attempts
        </p>
      )}
      {practice.common_errors.length > 0 && (
        <p>Common drawing difficulties: {practice.common_errors.map(item => `${errors[item.code] ?? item.code} (${item.count})`).join(', ')}</p>
      )}
      {practice.recurring_difficulties.map(item => (
        <p key={`${item.item_type}:${item.label}:${item.code}`}>{item.label}: {errors[item.code] ?? item.code} on {item.count} of {item.attempts} recent attempts.</p>
      ))}
      {practice.item_trends.filter(item => item.quality_change != null || item.difficulty_change != null).map(item => (
        <p key={`${item.item_type}:${item.label}`} title="Compares the first two and most recent two comparable attempts for this target.">
          {item.label}: {item.quality_change != null && `quality change ${item.quality_change.toFixed(1)} points. `}
          {item.difficulty_change != null && `Difficulty change ${item.difficulty_change.toFixed(1)} points.`}
        </p>
      ))}
      <Recommendations items={practice.recommendations} />
    </section>
  );
}
