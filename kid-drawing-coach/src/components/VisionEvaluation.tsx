import { useEffect, useState } from 'react';
import { getVisionEvaluation, visionPlotUrl } from '../api';
import type { Evaluation } from '../visionLabTypes';
import { Button, Notice } from './Kit';

const plotLabels: Record<string, string> = {
  'confusion_matrix.png': 'Confusion matrix', 'learning_curves.png': 'Learning curves',
  'calibration.png': 'Confidence calibration', 'dataset_preview.png': 'Synthetic dataset preview',
};
const percent = (value: number | undefined) => value == null ? '—' : `${(100 * value).toFixed(2)}%`;
const decimal = (value: number | undefined, precision = 4) => value == null ? '—' : value.toFixed(precision);

export default function VisionEvaluation() {
  const [data, setData] = useState<Evaluation | null>(null);
  const [error, setError] = useState('');
  const [attempt, retry] = useState(0);
  useEffect(() => {
    let current = true;
    getVisionEvaluation().then(result => { if (current) setData(result); })
      .catch(err => { if (current) setError(err instanceof Error ? err.message : 'Report request failed.'); });
    return () => { current = false; };
  }, [attempt]);
  const refresh = () => { setData(null); setError(''); retry(value => value + 1); };
  if (error) return <Notice kind="error">{error} <Button onClick={refresh}>Retry</Button></Notice>;
  if (!data) return <Notice kind="loading">Loading evaluation artifacts…</Notice>;
  if (data.status === 'unavailable') return <section className="vision-workbench"><h2>Evaluation unavailable</h2>
    <p>{data.reason}</p><Button onClick={refresh}>Check again</Button></section>;

  const { metrics, active_checkpoint: model } = data;
  return <section className="vision-evaluation">
    <h2>Saved evaluation</h2>
    <p>{metrics.protocol === 'smoke'
      ? 'Smoke run on fixtures. These figures only verify the pipeline.'
      : 'Held-out EMNIST letters and synthetic shapes. Shape robustness is synthetic and does not establish performance on real air drawings.'}</p>
    <p>Dataset: {metrics.test_source ?? 'Unavailable'}.</p>
    <p>Report checkpoint: <code>{metrics.checkpoint_sha256 ?? 'Unavailable'}</code>. {data.checkpoint_match === true
      ? 'Matches the active model.' : data.checkpoint_match === false ? 'This report belongs to a different checkpoint.'
        : 'An active checkpoint match could not be established.'}</p>
    <p>Selected epoch: {metrics.validation_selection?.epoch ?? '—'} · Validation macro F1: {decimal(metrics.validation_selection?.macro_f1)}.
      {' '}Active architecture v{model.architecture_version ?? '—'} · preprocessing v{model.preprocessing_version} · dataset v{model.dataset_version ?? '—'}.</p>
    <div className="vision-table-wrap"><table>
      <thead><tr><th>Group</th><th>Samples</th><th>Accuracy</th><th>Macro F1</th><th>Balanced accuracy</th></tr></thead>
      <tbody>{([['Overall', metrics.overall], ['Letters', metrics.letters], ['Shapes', metrics.shapes]] as const)
        .map(([name, row]) => row && <tr key={name}><th>{name}</th><td>{row.samples}</td><td>{percent(row.accuracy)}</td>
          <td>{decimal(row.macro_f1)}</td><td>{percent(row.balanced_accuracy)}</td></tr>)}</tbody>
    </table></div>
    <h3>Per-class performance</h3>
    {data.per_class.length ? <div className="vision-table-wrap vision-scroll"><table>
      <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
      <tbody>{data.per_class.map(row => <tr key={row.class}><th>{row.class}</th><td>{decimal(row.precision)}</td>
        <td>{decimal(row.recall)}</td><td>{decimal(row.f1)}</td><td>{row.support}</td></tr>)}</tbody>
    </table></div> : <p>Classification report unavailable.</p>}
    <div className="vision-grid">
      {Object.entries(plotLabels).map(([filename, title]) => <figure key={filename}>
        <figcaption>{title}</figcaption>
        {data.plots.includes(filename) ? <img src={visionPlotUrl(filename)} alt={title} loading="lazy" /> : <p>Plot unavailable.</p>}
      </figure>)}
    </div>
    {!!metrics.confusion_matrix?.length && !!metrics.class_order?.length && (
      <details><summary>Confusion counts (rows true, columns predicted)</summary><div className="vision-table-wrap"><table>
        <thead><tr><th>Class</th>{metrics.class_order.map(label => <th key={label}>{label.split(':')[1]}</th>)}</tr></thead>
        <tbody>{metrics.confusion_matrix.map((row, i) => <tr key={i}><th>{metrics.class_order?.[i]}</th>
          {row.map((count, j) => <td key={j}>{count}</td>)}</tr>)}</tbody>
      </table></div></details>
    )}
    {data.history.length > 0 && <details><summary>Epoch measurements</summary><div className="vision-table-wrap"><table>
      <thead><tr><th>Epoch</th><th>Train loss</th><th>Validation loss</th><th>Validation macro F1</th></tr></thead>
      <tbody>{data.history.map(row => <tr key={row.epoch}><th>{row.epoch}</th><td>{decimal(row.train?.loss)}</td>
        <td>{decimal(row.validation?.loss)}</td><td>{decimal(row.validation?.macro_f1)}</td></tr>)}</tbody>
    </table></div></details>}
    <h3>Calibration</h3>
    {metrics.calibration ? <p>Expected calibration error {decimal(metrics.calibration.expected_calibration_error)} ·
      {' '}Brier score {decimal(metrics.calibration.multiclass_brier)} · NLL {decimal(metrics.calibration.negative_log_likelihood)}.</p>
      : <p>Calibration metrics unavailable.</p>}
    <h3>Synthetic robustness</h3>
    {data.robustness ? <>
      <p>{data.robustness.source}</p>
      {data.robustness.severity_levels?.length ? <div className="vision-table-wrap"><table>
        <thead><tr><th>Corruption</th><th>Severity</th><th>Samples</th><th>Accuracy</th><th>Macro F1</th></tr></thead>
        <tbody>{data.robustness.severity_levels.map(row => <tr key={`${row.corruption}:${row.level}`}><th>{row.corruption}</th>
          <td>{row.level}</td><td>{row.samples}</td><td>{percent(row.accuracy)}</td><td>{decimal(row.macro_f1)}</td></tr>)}</tbody>
      </table></div> : <p>No severity measurements.</p>}
      {data.robustness.rejection_challenges && <ul>{Object.entries(data.robustness.rejection_challenges).map(([name, row]) => (
        <li key={name}>{name}: {percent(row.false_accept_rate)} false accepts across {row.samples} samples.</li>
      ))}</ul>}
    </> : <p>Robustness report unavailable.</p>}
  </section>;
}
