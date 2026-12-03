import type { TrajectoryPoint } from '../types';

export type Position = { x: number; y: number };
export type Landmark = Position & { z: number };
export type DrawingMode = 'point' | 'pinch' | 'continuous';
export type PenStatus = 'pen-up' | 'pen-down' | 'tracking-lost';
export const TRACKING_TIMEOUT_MS = 320;

export class TrackingGap {
  private missing?: { at: number; duringStroke: boolean };
  private reported = false;

  start(at: number, duringStroke: boolean) {
    this.missing ??= { at, duringStroke };
  }

  confirm(now: number) {
    if (!this.missing || this.reported || now - this.missing.at < TRACKING_TIMEOUT_MS) return;
    this.reported = true;
    return this.missing;
  }

  reset() {
    this.missing = undefined;
    this.reported = false;
  }
}
export const DEFAULT_PINCH = { activation: .38, release: .53 };
export const DEFAULT_SMOOTHING = { cutoff: 2.2, beta: 4 };
export const DEFAULT_POINT = { activation: 149, release: 133 };
export type GestureOptions = {
  mode: DrawingMode;
  manualInk: boolean;
  pinch: typeof DEFAULT_PINCH;
  point: typeof DEFAULT_POINT;
  debounceMs: number;
  smoothing: typeof DEFAULT_SMOOTHING;
};
export const DEFAULT_GESTURE: GestureOptions = {
  mode: 'point', manualInk: false, pinch: DEFAULT_PINCH, point: DEFAULT_POINT,
  debounceMs: 55, smoothing: DEFAULT_SMOOTHING,
};

class OneEuroFilter {
  private previous?: { raw: number; value: number; velocity: number; at: number };

  reset() { this.previous = undefined; }

  update(raw: number, at: number, settings: GestureOptions['smoothing']): number {
    const previous = this.previous;
    if (!previous) {
      this.previous = { raw, value: raw, velocity: 0, at };
      return raw;
    }
    if (at <= previous.at) return previous.value;
    const dt = (at - previous.at) / 1000;
    const weight = (cutoff: number) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
    const velocity = previous.velocity + weight(1) * ((raw - previous.raw) / dt - previous.velocity);
    const value = previous.value + weight(settings.cutoff + settings.beta * Math.abs(velocity)) * (raw - previous.value);
    this.previous = { raw, value, velocity, at };
    return value;
  }
}

export class HandPen {
  private x = new OneEuroFilter();
  private y = new OneEuroFilter();
  private down = false;
  private candidateAt?: number;
  private mode?: DrawingMode;
  private lastSeen?: number;

  lift() {
    this.down = false;
    this.candidateAt = undefined;
  }

  reset() {
    this.x.reset();
    this.y.reset();
    this.lift();
    this.lastSeen = undefined;
  }

  isExpired(at: number) {
    return this.lastSeen !== undefined && at - this.lastSeen > TRACKING_TIMEOUT_MS;
  }

  update(landmarks: Landmark[] | undefined, at: number, aspect: number, options: GestureOptions = DEFAULT_GESTURE) {
    const tip = landmarks?.[8];
    if (!tip || !Number.isFinite(tip.x) || !Number.isFinite(tip.y) || !Number.isFinite(aspect) || aspect <= 0) {
      this.reset();
      return undefined;
    }
    const gap = this.isExpired(at);
    if (gap) this.reset();
    if (this.mode !== options.mode) this.lift();
    this.mode = options.mode;
    this.lastSeen = at;
    const raw = { x: 1 - tip.x, y: tip.y }; // Mirror unflipped inference exactly once.
    // Filter both axes in fractions of the source width. Timestamps are monotonic ms.
    const smoothed = {
      x: this.x.update(raw.x, at, options.smoothing),
      y: this.y.update(raw.y / aspect, at, options.smoothing) * aspect,
    };
    const vector = (a: Landmark, b: Landmark) => [a.x - b.x, (a.y - b.y) / aspect, a.z - b.z];
    const distance = (a: Landmark, b: Landmark) => Math.hypot(...vector(a, b));
    const angle = (a: Landmark, b: Landmark, c: Landmark) => {
      const u = vector(a, b), v = vector(c, b);
      const lengthProduct = Math.hypot(...u) * Math.hypot(...v);
      if (!lengthProduct) return NaN;
      const cosine = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / lengthProduct;
      return Math.acos(Math.min(1, Math.max(-1, cosine))) * 180 / Math.PI;
    };
    const wrist = landmarks?.[0], thumb = landmarks?.[4], base = landmarks?.[5];
    const pip = landmarks?.[6], dip = landmarks?.[7], middle = landmarks?.[9], pinky = landmarks?.[17];
    const palm = wrist && middle && base && pinky ? (distance(wrist, middle) + distance(base, pinky)) / 2 : NaN;
    const pinch = thumb && palm > .005 ? distance(thumb, tip) / palm : NaN;
    const bend = base && pip && dip ? Math.min(angle(base, pip, dip), angle(pip, dip, tip)) : NaN;
    const reach = base && pip && dip
      ? distance(base, tip) / (distance(base, pip) + distance(pip, dip) + distance(dip, tip)) : NaN;
    const requested = options.mode === 'continuous' ? options.manualInk
      : options.mode === 'point'
        ? bend >= (this.down ? options.point.release : options.point.activation) && reach >= (this.down ? .77 : .86)
        : this.down ? pinch < options.pinch.release : pinch <= options.pinch.activation;
    if (options.mode === 'continuous') {
      this.down = requested;
    } else if (requested === this.down) {
      this.candidateAt = undefined;
    } else {
      this.candidateAt ??= at;
      if (at - this.candidateAt >= options.debounceMs) {
        this.down = requested;
        this.candidateAt = undefined;
      }
    }
    return { raw, smoothed, down: this.down, requested, pending: requested !== this.down, pinch, bend, reach, gap };
  }
}

export class StrokeRecorder {
  points: TrajectoryPoint[] = [];
  private previous?: TrajectoryPoint;
  private nextId = 0;
  private startedAt = 0;

  reset(startedAt: number) {
    this.points = [];
    this.previous = undefined;
    this.nextId = 0;
    this.startedAt = startedAt;
  }

  endStroke() {
    this.previous = undefined;
  }

  undoStroke() {
    const last = this.points.at(-1);
    if (!last) return false;
    while (this.points.at(-1)?.stroke_id === last.stroke_id && this.points.length) this.points.pop();
    this.endStroke();
    return true;
  }

  append(position: Position, at: number) {
    const previous = this.previous;
    const clamp = (axis: number) => Math.max(0, Math.min(1, axis));
    const point: TrajectoryPoint = {
      x: clamp(position.x),
      y: clamp(position.y),
      t: Math.max(0, (at - this.startedAt) / 1000),
      stroke_id: previous?.stroke_id ?? this.nextId++,
    };
    this.previous = point;
    this.points.push(point);
    return { previous, point };
  }
}
