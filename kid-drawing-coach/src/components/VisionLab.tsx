import { useEffect, useMemo, useRef, useState } from 'react';
import { compareDrawings, getModelStatus, inspectDrawing } from '../api';
import { DRAWING_CANVAS, type TrajectoryPoint } from '../types';
import type { Activation, Checkpoint, Comparison, Inspection, LabDrawing, ModelStatus, Perturbation, SaliencyMode } from '../visionLabTypes';
import VisionEvaluation from './VisionEvaluation';
import { Button, Icon, Notice } from './Kit';
import './VisionLab.css';

const targets = [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'].map(label => `LETTER:${label}`).concat(
  ['CIRCLE', 'SQUARE', 'TRIANGLE', 'STAR'].map(label => `SHAPE:${label}`));
const labelText = (label: string) => label.split(':')[1] ?? label;
const confidence = (value: number | null | undefined) => value == null ? 'Unavailable' : `${(100 * value).toFixed(2)}%`;
const signed = (value: number | null, unit = '', scale = 1) => value == null ? 'Unavailable'
  : `${value > 0 ? '+' : ''}${(scale * value).toFixed(2)}${unit}`;
const errorText = (error: unknown) => error instanceof Error ? error.message : 'Vision Lab request failed.';
const bytes = (value: string) => Uint8Array.from(atob(value), char => char.charCodeAt(0));
const dec = (value: number) => value.toPrecision(4);

function ModelState({ model, reason }: { model: Checkpoint; reason?: string | null }) {
  return <>
    <p>Input preprocessing v{model.preprocessing_version}. {model.status === 'available'
      ? `Active checkpoint ${model.filename ?? ''} · architecture v${model.architecture_version ?? '—'} · best epoch ${model.best_epoch ?? '—'}.`
      : model.status === 'incompatible' ? 'CNN unavailable. The configured checkpoint did not pass compatibility checks.'
        : 'CNN unavailable. Activate a compatible checkpoint and restart the API.'}</p>
    {reason && <p>{reason}</p>}
    {model.sha256 && <details><summary>Checkpoint metadata</summary>
      <p><code>{model.sha256}</code></p>
      <p>Protocol: {model.training_protocol ?? '—'} · Dataset v{model.dataset_version ?? '—'} · Seed: {model.seed ?? '—'} ·
        {' '}Training PyTorch: {model.training_torch ?? '—'} · Validation macro F1: {model.validation_macro_f1?.toFixed(4) ?? '—'}.</p>
    </details>}
  </>;
}

function Figure({ title, image, pixelated = false }: { title: string; image: string | null | undefined; pixelated?: boolean }) {
  return <figure><figcaption>{title}</figcaption>
    {image ? <img className={pixelated ? 'vision-model-input' : undefined} src={image} alt={title} /> : <p>Unavailable.</p>}
  </figure>;
}

function Raster({ values, width, height, offset = 0, label, pixelDivisor }: {
  values: Uint8Array; width: number; height: number; offset?: number; label: string; pixelDivisor?: number;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [pixel, setPixel] = useState({ row: 0, column: 0 });
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx) return;
    const image = ctx.createImageData(width, height);
    for (let i = 0; i < width * height; i++) {
      const value = values[offset + i];
      image.data.set([value, value, value, 255], i * 4);
    }
    ctx.putImageData(image, 0, 0);
  }, [values, width, height, offset]);
  return <div className="vision-raster">
    <canvas ref={canvas} width={width} height={height} aria-label={label} style={{ aspectRatio: `${width} / ${height}` }}
      onPointerMove={pixelDivisor ? event => {
        const bounds = event.currentTarget.getBoundingClientRect();
        const column = Math.max(0, Math.min(width - 1, Math.floor((event.clientX - bounds.left) * width / bounds.width)));
        const row = Math.max(0, Math.min(height - 1, Math.floor((event.clientY - bounds.top) * height / bounds.height)));
        setPixel(current => current.row === row && current.column === column ? current : { row, column });
      } : undefined} />
    {pixelDivisor && <small>Pixel [{pixel.row}, {pixel.column}] = {(values[pixel.row * width + pixel.column] / pixelDivisor).toFixed(4)}.</small>}
  </div>;
}

function Maps({ activation }: { activation: Extract<Activation, { kind: 'maps' }> }) {
  const values = useMemo(() => bytes(activation.values_base64), [activation.values_base64]);
  const [, channels, height, width] = activation.shape;
  const [selected, setSelected] = useState(0);
  const channel = Math.min(selected, channels - 1);
  const start = Math.floor(channel / 8) * 8;
  return <div>
    <label>Channel <select value={channel} onChange={event => setSelected(Number(event.target.value))}>
      {Array.from({ length: channels }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}
    </select></label>
    <p className="vision-legend"><span>{dec(activation.min)}</span><i aria-hidden="true" /><span>{dec(activation.max)}</span></p>
    <p className="vision-note">Layer-wide activation range. Display intensities are quantized to 8 bits.{activation.min === activation.max && ' The layer is constant.'}</p>
    <div className="vision-channel"><Raster values={values} width={width} height={height} offset={channel * width * height}
      label={`Selected activation channel ${channel + 1}`} /></div>
    <p>Channels {start + 1}–{Math.min(start + 8, channels)} of {channels}</p>
    <div className="vision-maps">
      {Array.from({ length: Math.min(8, channels - start) }, (_, i) => i + start).map(i => (
        <button type="button" key={i} aria-pressed={i === channel} onClick={() => setSelected(i)}>
          <Raster values={values} width={width} height={height} offset={i * width * height} label={`Activation channel ${i + 1}`} />
          {i + 1}
        </button>
      ))}
    </div>
  </div>;
}

function LayerActivation({ activation }: { activation: Activation }) {
  if (activation.kind === 'maps') return <Maps activation={activation} />;
  return <div>
    <p>Min {dec(activation.min)} · Max {dec(activation.max)} · Mean {dec(activation.mean)} · Nonzero units {activation.nonzero}</p>
    <details open><summary>Strongest units by absolute activation</summary>
      <ul>{activation.strongest.map(unit => <li key={unit.index}>Unit {unit.index}: {dec(unit.value)}</li>)}</ul>
    </details>
  </div>;
}

function Explorer({ drawing }: { drawing: LabDrawing }) {
  const [result, setResult] = useState<Inspection | null>(null);
  const [layer, setLayer] = useState('features.0');
  const [saliency, setSaliency] = useState<SaliencyMode>('none');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const lock = useRef(false);
  const active = useRef(true);
  useEffect(() => { active.current = true; return () => { active.current = false; }; }, []);
  async function run(nextLayer: string, nextSaliency: SaliencyMode) {
    if (lock.current) return;
    lock.current = true;
    setBusy(true);
    setError('');
    try {
      const response = await inspectDrawing(drawing, nextLayer, nextSaliency);
      if (active.current) { setResult(response); setLayer(nextLayer); }
    } catch (error) {
      if (active.current) setError(errorText(error));
    } finally {
      lock.current = false;
      if (active.current) setBusy(false);
    }
  }
  const selectedLayer = result?.architecture.layers.find(item => item.name === layer);
  const pixels = useMemo(() => result ? bytes(result.input.pixels_base64) : null, [result]);
  return <section className="vision-workbench" aria-label="CNN Explorer">
    <div className="nt-section-head"><div><h2>CNN Explorer</h2><p>Follow one drawing from preprocessing to the model’s output.</p></div></div>
    <div className="vision-toolbar">
      <label>Saliency <select value={saliency} disabled={busy} onChange={event => setSaliency(event.target.value as SaliencyMode)}>
        <option value="none">Off</option><option value="predicted">Predicted class</option>
        <option value="target">Target class</option><option value="both">Both classes</option>
      </select></label>
      <Button tone="primary" disabled={busy} onClick={() => void run(layer, saliency)}>{busy ? 'Inspecting…' : 'Inspect drawing'}<Icon name="arrow" size={17} /></Button>
    </div>
    {busy && <Notice kind="loading">Inspecting the selected drawing…</Notice>}
    {error && <Notice kind="error">{error}</Notice>}
    {!result && !busy && !error && <Notice>Inspect a drawing to see the normalized input, architecture, and available outputs.</Notice>}
    {result && <>
      <div className="vision-model-state"><ModelState model={result.checkpoint} reason={result.reason} /></div>
      <nav className="vision-jump" aria-label="Inspection results">
        <a href="#vision-input">Input</a><a href="#vision-architecture">Architecture</a><a href="#vision-activations">Activations</a>
        <a href="#vision-predictions">Predictions</a><a href="#vision-localization">Saliency and geometry</a>
      </nav>
      <section className="vision-panel" id="vision-input"><h3>Input preprocessing</h3>
      <p>Inspect the original ink and the centered grayscale tensor sent to the CNN.</p>
      <div className="vision-grid">
        <Figure title="Original drawing" image={result.original} />
        <Figure title="CNN input · 28 × 28" image={result.input.image} pixelated />
        {pixels && <figure><figcaption>Normalized pixels · grayscale ÷ {result.input.pixel_divisor}</figcaption>
          <Raster values={pixels} width={result.input.shape[3]} height={result.input.shape[2]} label="Normalized CNN input pixels"
            pixelDivisor={result.input.pixel_divisor} />
        </figure>}
      </div>
      </section>
      <section className="vision-panel" id="vision-architecture"><h3>CNN architecture</h3>
      <p>{result.architecture.name} v{result.architecture.version} · {result.architecture.parameters.toLocaleString()} parameters. Select a layer to inspect its tensor.</p>
      <div className="vision-layers" aria-label="CNN layers">
        {result.architecture.layers.map(item => <button key={item.name} type="button" disabled={busy} aria-pressed={item.name === layer}
          onClick={() => {
            if (item.name === layer) return;
            if (result.inspection) void run(item.name, saliency);
            else setLayer(item.name);
          }}>{item.name} · {item.type}</button>)}
      </div>
      {selectedLayer && <p><strong>{selectedLayer.name}</strong> · {selectedLayer.input_shape.join(' × ')} → {selectedLayer.output_shape.join(' × ')}
        {' '}· {selectedLayer.parameters.toLocaleString()} parameters. {selectedLayer.explanation}</p>}
      </section>
      <section className="vision-panel" id="vision-activations"><h3>Feature maps and activations</h3>
      {result.inspection?.activation ? <LayerActivation key={layer} activation={result.inspection.activation} /> : <Notice>Layer activations unavailable. Activate a compatible checkpoint to inspect measured tensors.</Notice>}
      </section>
      <section className="vision-panel" id="vision-predictions"><h3>Top-five predictions</h3>
      {result.inspection ? <div>
        <ul className="vision-predictions">{result.inspection.top_five.map(pred => <li key={pred.label}>
          <span>{labelText(pred.label)}</span><meter min={0} max={1} value={pred.confidence}>{confidence(pred.confidence)}</meter>
          <span>{confidence(pred.confidence)}</span>
        </li>)}</ul>
        <p>Target {labelText(result.target)}: {confidence(result.inspection.target_confidence)}. Values are the model's softmax probabilities.</p>
      </div> : <Notice>Predictions unavailable for this drawing.</Notice>}
      </section>
      <section className="vision-panel" id="vision-localization"><h3>Geometric error localization and CNN saliency</h3>
      <p className="vision-note">Geometry marks template matches, missing sections (red), and extra ink (orange). CNN saliency shows absolute input gradients for a class logit, scaled separately per map.</p>
      <div className="vision-grid">
        <Figure title="Geometric error overlay" image={result.geometric_overlay} />
        {(['predicted', 'target'] as const).map(role => {
          const map = result.inspection?.saliency[role];
          return <div key={role}><Figure title={`${role === 'predicted' ? 'Predicted' : 'Target'}-class saliency${map ? ` · ${labelText(map.label)}` : ''}`}
            image={map?.image} />{map && <small>Peak absolute input gradient: {dec(map.max_abs_gradient)}</small>}</div>;
        })}
      </div>
      </section>
    </>}
  </section>;
}

const defaults: Perturbation = { rotation: 0, translate_x: 0, translate_y: 0, scale: 1, jitter: 0, missing: 0, deformation: 0, seed: 42 };
const options = [
  { key: 'rotation', label: 'Clockwise rotation', min: -90, max: 90, step: 1, display: (value: number) => `${value}°` },
  { key: 'translate_x', label: 'Horizontal translation', min: -.5, max: .5, step: .01, display: (value: number) => `${Math.round(100 * value)}%` },
  { key: 'translate_y', label: 'Vertical translation', min: -.5, max: .5, step: .01, display: (value: number) => `${Math.round(100 * value)}%` },
  { key: 'scale', label: 'Scale', min: .5, max: 1.5, step: .01, display: (value: number) => `${value.toFixed(2)}×` },
  { key: 'jitter', label: 'Trajectory jitter', min: 0, max: .05, step: .001, display: (value: number) => `${(100 * value).toFixed(1)}%` },
  { key: 'missing', label: 'Remove stroke length', min: 0, max: .8, step: .01, display: (value: number) => `${Math.round(100 * value)}%` },
  { key: 'deformation', label: 'Deformation (shear and stretch)', min: -.65, max: .65, step: .01, display: (value: number) => value.toFixed(2) },
] as const;

function Robustness({ drawing }: { drawing: LabDrawing }) {
  const [settings, setSettings] = useState(defaults);
  const [result, setResult] = useState<Comparison | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  function change(key: keyof Perturbation, value: number) {
    setResult(null);
    setSettings(previous => ({ ...previous, [key]: value }));
  }
  async function run() {
    setBusy(true);
    setError('');
    try { setResult(await compareDrawings(drawing, settings)); }
    catch (error) { setError(errorText(error)); }
    finally { setBusy(false); }
  }
  return <section className="vision-workbench" aria-label="Robustness Laboratory">
    <h2>Robustness Laboratory</h2>
    <p>Translation and scale can leave measurements unchanged because preprocessing recenters and resizes ink. Clipping at the canvas boundary can change the result.</p>
    <fieldset disabled={busy} className="vision-fieldset">
      {options.map(({ key, label, min, max, step, display }) => <label key={key}>
        <span>{label}</span><input type="range" min={min} max={max} step={step} value={settings[key]}
          onChange={event => change(key, Number(event.target.value))} /><output>{display(settings[key])}</output>
      </label>)}
      <label><span>Random seed</span><input type="number" min={0} max={4294967295} step={1} value={settings.seed}
        onChange={event => change('seed', Math.max(0, Math.min(4294967295, Math.trunc(Number(event.target.value)))))}/></label>
      <div className="vision-toolbar"><button type="button" onClick={() => void run()}>{busy ? 'Comparing…' : 'Compare drawings'}</button>
        <button type="button" onClick={() => { setSettings(defaults); setResult(null); setError(''); }}>Reset perturbations</button></div>
    </fieldset>
    {busy && <Notice kind="loading">Measuring both drawings…</Notice>}
    {error && <Notice kind="error">{error}</Notice>}
    {!busy && !error && !result && <Notice>Choose a perturbation and compare drawings to see the measured change.</Notice>}
    {result && <>
      <ModelState model={result.checkpoint} />
      <p>Target {labelText(result.target)} · Seed {result.seed} · {result.original.points} → {result.perturbed.points} samples.
        {' '}{result.changes.removed_points} removed and {result.changes.clipped_points} clipped after any resampling.</p>
      <div className="vision-grid">
        <Figure title="Original drawing" image={result.original.image} />
        <Figure title="Perturbed drawing" image={result.perturbed.image} />
      </div>
      <div className="vision-table-wrap"><table>
        <thead><tr><th>Measurement</th><th>Original</th><th>Perturbed</th><th>Change</th></tr></thead>
        <tbody>
          <tr><th>Predicted class</th><td>{result.original.prediction ? labelText(result.original.prediction.label) : 'Unavailable'}</td>
            <td>{result.perturbed.prediction ? labelText(result.perturbed.prediction.label) : 'Unavailable'}</td>
            <td>{result.original.prediction && result.perturbed.prediction
              ? result.original.prediction.label === result.perturbed.prediction.label ? 'Same class' : 'Changed class' : 'Unavailable'}</td></tr>
          <tr><th>Top prediction confidence</th><td>{confidence(result.original.prediction?.confidence)}</td>
            <td>{confidence(result.perturbed.prediction?.confidence)}</td><td>{signed(result.delta.top_confidence, ' pp', 100)}</td></tr>
          <tr><th>Same-target confidence</th><td>{confidence(result.original.target_confidence)}</td>
            <td>{confidence(result.perturbed.target_confidence)}</td><td>{signed(result.delta.target_confidence, ' pp', 100)}</td></tr>
          {([['structure', 'Structural similarity'], ['completeness', 'Completeness'], ['quality', 'Drawing execution quality']] as const)
            .map(([key, label]) => <tr key={key}><th>{label}</th><td>{result.original[key].toFixed(1)}</td>
              <td>{result.perturbed[key].toFixed(1)}</td><td>{signed(result.delta[key], ' pts')}</td></tr>)}
        </tbody>
      </table></div>
      <details><summary>Geometric overlays</summary><div className="vision-grid">
        <Figure title="Original geometric overlay" image={result.original.overlay} />
        <Figure title="Perturbed geometric overlay" image={result.perturbed.overlay} />
      </div></details>
    </>}
  </section>;
}

export default function VisionLab({ trajectory, itemType, itemLabel, preferDrawing = false }: {
  trajectory: TrajectoryPoint[]; itemType: LabDrawing['item_type']; itemLabel: string; preferDrawing?: boolean;
}) {
  const [panel, setPanel] = useState<'explorer' | 'robustness' | 'evaluation'>('explorer');
  const [status, setStatus] = useState<ModelStatus | 'unreachable' | null>(null);
  useEffect(() => {
    const request = new AbortController();
    getModelStatus(request.signal).then(setStatus).catch(() => {
      if (!request.signal.aborted) setStatus('unreachable');
    });
    return () => request.abort();
  }, []);
  const [source, setSource] = useState<LabDrawing['source']>(preferDrawing && trajectory.length ? 'trajectory' : 'reference');
  const [target, setTarget] = useState(() => {
    const preferred = `${itemType}:${itemLabel.toUpperCase()}`;
    return targets.includes(preferred) ? preferred : targets[0];
  });
  const [kind, label] = target.split(':');
  const drawing: LabDrawing = { item_type: kind as LabDrawing['item_type'], item_label: label,
    source, ...DRAWING_CANVAS, ...(source === 'trajectory' ? { trajectory } : {}) };
  const key = `${source}:${target}`;
  return <section className="vision-lab" aria-label="Vision Lab">
    <div className="nt-page-heading"><h1 tabIndex={-1}>Vision Lab</h1>
      <p>Inspect the recognition pipeline, test drawing perturbations, and review saved evaluation reports.</p></div>
    {status === null ? <p role="status">Checking CNN status…</p> : status === 'unreachable'
      ? <Notice kind="error">Model status could not be read from this API. Check the backend URL and open the frontend printed by start.ps1.</Notice>
      : <p role="status">{status.loaded
        ? `CNN loaded on ${status.device} · ${status.checkpoint_filename} · architecture v${status.model_version} · preprocessing v${status.preprocessing_version} · ${status.num_classes} classes. ${status.evaluation_artifacts_available ? 'Matching evaluation report available.' : 'Matching evaluation report unavailable.'}`
        : `CNN unavailable. ${status.initialization_error ?? 'Check the backend startup log.'} Geometric assessment is available.`}</p>}
    <nav aria-label="Vision Lab sections" className="vision-toolbar vision-tabs">
      {([['explorer', 'CNN Explorer'], ['robustness', 'Robustness Laboratory'], ['evaluation', 'Model Evaluation']] as const).map(([value, label]) =>
        <Button key={value} aria-pressed={panel === value} onClick={() => setPanel(value)}>{label}</Button>)}
    </nav>
    {panel !== 'evaluation' && <div className="vision-toolbar vision-source">
      <label>Drawing source <select value={source} onChange={event => setSource(event.target.value as LabDrawing['source'])}>
        <option value="reference">Reference sample</option>
        <option value="trajectory" disabled={!trajectory.length}>Current coach drawing</option>
      </select></label>
      <label>Target <select value={target} onChange={event => setTarget(event.target.value)}>
        {targets.map(option => <option value={option} key={option}>{labelText(option)}</option>)}
      </select></label>
      <small>{source === 'reference' ? 'Drawn from the target reference centerlines.' : 'Experiments do not save student attempts.'}</small>
    </div>}
    {panel === 'explorer' && <Explorer key={key} drawing={drawing} />}
    {panel === 'robustness' && <Robustness key={key} drawing={drawing} />}
    {panel === 'evaluation' && <VisionEvaluation />}
  </section>;
}
