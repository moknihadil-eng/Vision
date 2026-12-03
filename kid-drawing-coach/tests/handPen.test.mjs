import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_GESTURE, HandPen, StrokeRecorder, TrackingGap } from '../src/drawing/handPen.ts';
import { canvasPosition, containRect, drawingRect, previewPosition } from '../src/drawing/cameraGeometry.ts';
import { consentedSnapshots } from '../src/drawing/captureConsent.ts';

test('tracking gap ignores a dropped frame and reports a sustained loss once', () => {
  const gap = new TrackingGap();
  gap.start(1000, true);
  assert.equal(gap.confirm(1033), undefined);
  gap.reset();
  assert.equal(gap.confirm(2000), undefined);
  gap.start(2100, true);
  gap.start(2200, false);
  assert.equal(gap.confirm(2419), undefined);
  assert.deepEqual(gap.confirm(2420), { at: 2100, duringStroke: true });
  assert.equal(gap.confirm(2500), undefined);
  gap.reset();
  assert.equal(gap.confirm(2800), undefined);
});

test('facial snapshots are excluded from submission without consent', () => {
  const frames = ['data:image/jpeg;base64,AAA', 'data:image/png;base64,BBB'];
  assert.deepEqual(consentedSnapshots(false, frames), []);
  assert.deepEqual(consentedSnapshots(true, [...frames, 'invalid', ...frames]), [...frames, frames[0]]);
  assert.deepEqual(consentedSnapshots(true, ['data:image/jpeg;base64,' + 'a'.repeat(128 * 1024)]), []);
});

test('undo removes a complete stroke and the replacement has an independent stroke id', () => {
  const recorder = new StrokeRecorder();
  recorder.reset(100);
  recorder.append({ x: .1, y: .1 }, 110);
  recorder.endStroke();
  recorder.append({ x: .5, y: .5 }, 120);
  recorder.append({ x: .6, y: .6 }, 130);
  assert.equal(recorder.undoStroke(), true);
  assert.equal(recorder.points.length, 1);
  const next = recorder.append({ x: .9, y: .9 }, 140);
  assert.equal(next.previous, undefined);
  assert.equal(next.point.stroke_id, 2);
});

function hand(ratio, x = .4, scale = 1, angle = 0, aspect = 4 / 3) {
  const sample = Array.from({ length: 21 }, () => ({ x, y: .4, z: 0 }));
  const place = (id, dx, dy) => {
    sample[id] = {
      x: x + scale * (dx * Math.cos(angle) - dy * Math.sin(angle)),
      y: .4 + scale * aspect * (dx * Math.sin(angle) + dy * Math.cos(angle)),
      z: 0,
    };
  };
  place(9, 0, .1);
  place(5, 0, .1);
  place(17, .1, .1);
  place(4, .1 * ratio, 0);
  return sample;
}

test('pinch is palm-normalized and uses hysteresis', () => {
  const pen = new HandPen();
  const options = { ...DEFAULT_GESTURE, mode: 'pinch', debounceMs: 0 };
  const update = (ratio, at) => pen.update(hand(ratio, .4, .55, 1.7), at, 4 / 3, options);
  assert.equal(update(.46, 100).down, false);
  assert.equal(update(.20, 130).down, true);
  const held = update(.46, 160);
  assert.equal(held.down, true);
  assert.ok(Math.abs(held.pinch - .46) < 1e-10);
  assert.equal(update(.60, 190).down, false);
});

test('pen-up, tracking loss and reset produce no cross-stroke segments', () => {
  const pen = new HandPen();
  const strokes = new StrokeRecorder();
  strokes.reset(100);
  const options = { ...DEFAULT_GESTURE, mode: 'pinch', debounceMs: 0 };
  const drawFrame = (sample, at) => {
    if (pen.isExpired(at)) {
      pen.reset();
      strokes.endStroke();
    }
    const position = pen.update(sample, at, 4 / 3, options);
    if (position?.down) return strokes.append(position.smoothed, at);
    strokes.endStroke();
  };

  assert.equal(drawFrame(hand(.2), 100).previous, undefined);
  const smoothed = drawFrame(hand(.2, .5), 130);
  assert.equal(smoothed.previous.stroke_id, smoothed.point.stroke_id);
  assert.ok(smoothed.point.x > .5 && smoothed.point.x < .6);

  drawFrame(hand(.6), 150);
  assert.equal(drawFrame(hand(.2), 170).previous, undefined);
  drawFrame(undefined, 200);
  const recovered = drawFrame(hand(.2, .7), 230);
  assert.equal(recovered.previous, undefined);
  assert.equal(recovered.point.x, 1 - .7);

  assert.equal(drawFrame(hand(.2), 600).previous, undefined);
  assert.deepEqual(strokes.points.map(p => p.stroke_id), [0, 0, 1, 2, 3]);
  assert.deepEqual(strokes.points.map(p => p.t), [0, .03, .07, .13, .5]);

  strokes.reset(700);
  pen.reset();
  assert.equal(strokes.points.length, 0);
  assert.equal(drawFrame(hand(.2), 700).point.stroke_id, 0);
  assert.equal(strokes.points[0].t, 0);
});

function indexPose(angle, handDirection, extended) {
  const aspect = 4 / 3;
  const points = hand(.5);
  const joints = extended ? [[0, 0], [.04, 0], [.065, .003], [.09, .006]]
    : [[0, 0], [.04, 0], [.045, .026], [.026, .043]];
  for (const [index, [x, y]] of joints.entries()) {
    points[5 + index] = {
      x: .5 + handDirection * (x * Math.cos(angle) - y * Math.sin(angle)),
      y: .5 + aspect * (x * Math.sin(angle) + y * Math.cos(angle)),
      z: 0,
    };
  }
  return points;
}

test('default point mode waits for a sustained extension in either orientation/hand', () => {
  for (const mirror of [-1, 1]) {
    for (const rotation of [0, Math.PI / 2, 2.8]) {
      const pen = new HandPen();
      const step = (extended, at) => pen.update(indexPose(rotation, mirror, extended), at, 4 / 3);
      assert.equal(step(false, 100).down, false);
      const candidate = step(true, 120);
      assert.equal(candidate.down, false);
      assert.equal(candidate.pending, true);
      assert.equal(step(false, 145).pending, false); // brief gesture noise
      assert.equal(step(true, 170).down, false);
      assert.equal(step(true, 226).down, true);
      assert.equal(step(false, 245).down, true);
      assert.equal(step(false, 301).down, false);
    }
  }
});

test('fingertip tracking is independent of gesture geometry and manual ink', () => {
  const pen = new HandPen();
  const sparse = [];
  sparse[8] = { x: .2, y: .65, z: 0 };
  const config = { ...DEFAULT_GESTURE, mode: 'continuous' };
  const up = pen.update(sparse, 100, 4 / 3, config);
  assert.deepEqual(up.raw, { x: .8, y: .65 });
  assert.equal(up.down, false);
  assert.equal(pen.update(sparse, 130, 4 / 3, { ...config, manualInk: true }).down, true);
  assert.equal(pen.update(sparse, 160, 4 / 3, config).down, false);
  assert.equal(pen.update(undefined, 195, 4 / 3, config), undefined);
  const recovered = pen.update(sparse, 750, 4 / 3, config);
  assert.deepEqual(recovered.smoothed, up.smoothed);
});

test('mirror-space crop preserves physical aspect and tracks through letterboxing', () => {
  const source = { width: 640, height: 360 }, drawing = { width: 500, height: 300 };
  const view = containRect(source, { width: 560, height: 420 });
  assert.deepEqual(view, { left: 0, top: 52.5, width: 560, height: 315 });
  assert.deepEqual(previewPosition({ x: .25, y: .5 }, view), { x: 140, y: 210 });
  const roi = drawingRect(source, drawing, { scale: .8, horizontal: .25, vertical: .75 });
  assert.equal(roi.width / roi.height, drawing.width / drawing.height);
  const center = { x: (roi.left + roi.width / 2) / source.width, y: (roi.top + roi.height / 2) / source.height };
  const p = canvasPosition(center, source, roi);
  const q = canvasPosition({ x: center.x + 30 / source.width, y: center.y + 30 / source.height }, source, roi);
  assert.ok(Math.abs((q.x - p.x) * drawing.width - (q.y - p.y) * drawing.height) < 1e-8);
  assert.equal(canvasPosition({ x: 0, y: 0 }, source, roi).inside, false);
});
