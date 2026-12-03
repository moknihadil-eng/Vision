import type { Position } from './handPen';

export type DrawingArea = { scale: number; horizontal: number; vertical: number };
export const DEFAULT_AREA: DrawingArea = { scale: .9, horizontal: .5, vertical: .5 };
export type Size = { width: number; height: number };
export type Rect = Size & { left: number; top: number };

export function containRect(source: Size, box: Size): Rect {
  const scale = Math.min(box.width / source.width, box.height / source.height);
  const width = source.width * scale, height = source.height * scale;
  return { left: (box.width - width) / 2, top: (box.height - height) / 2, width, height };
}

// The usable region has the drawing canvas's physical aspect ratio.
export function drawingRect(source: Size, canvas: Size, area: DrawingArea): Rect {
  const aspect = canvas.width / canvas.height;
  const width = Math.min(source.width, source.height * aspect) * area.scale;
  const height = width / aspect;
  return { left: (source.width - width) * area.horizontal, top: (source.height - height) * area.vertical, width, height };
}

export function canvasPosition(mirrored: Position, source: Size, usable: Rect) {
  const x = (mirrored.x * source.width - usable.left) / usable.width;
  const y = (mirrored.y * source.height - usable.top) / usable.height;
  return { x, y, inside: x >= 0 && x <= 1 && y >= 0 && y <= 1 };
}

export function previewPosition(mirrored: Position, viewport: Rect): Position {
  return { x: viewport.left + mirrored.x * viewport.width, y: viewport.top + mirrored.y * viewport.height };
}
