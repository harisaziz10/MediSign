/**
 * Canvas skeleton renderer.
 *
 * Two coordinate spaces arrive here:
 *   'image'      - raw MediaPipe output, x/y in 0..1 of the video frame.
 *   'normalised' - what the backend stores: pose centred on the shoulder
 *                  midpoint and scaled by shoulder width, each hand relative to
 *                  its own wrist, with the wrist's body-relative position kept
 *                  in slot 0. We rebuild absolute hand points before drawing.
 */

import {
  HAND_CONNECTIONS,
  LEFT_HAND_OFFSET,
  N_HAND,
  N_POINTS,
  POSE_CONNECTIONS,
  RIGHT_HAND_OFFSET,
} from './constants'

export type Space = 'image' | 'normalised'

export interface DrawOptions {
  space?: Space
  color?: string
  handColor?: string
  lineWidth?: number
  pointRadius?: number
  alpha?: number
  mirror?: boolean
  /** Zoom for 'normalised' space; 1 means shoulder width = 1/3 of the canvas. */
  scale?: number
  hands?: [boolean, boolean]
}

/** Rebuild drawable (x, y) pairs in a single space. Returns NaN for absent points. */
export function toDrawable(
  points: ArrayLike<number>,
  space: Space,
  hands: [boolean, boolean] = [true, true],
): Float32Array {
  const out = new Float32Array(N_POINTS * 2)
  const get = (i: number, c: number) => points[i * 3 + c]

  for (let i = 0; i < N_POINTS; i++) {
    out[i * 2] = get(i, 0)
    out[i * 2 + 1] = get(i, 1)
  }

  if (space === 'normalised') {
    // Hand points are wrist-relative and unit-scaled; slot 0 holds the wrist in
    // body coordinates. Convert to body coordinates so everything lines up.
    const HAND_DRAW_SCALE = 0.42
    for (const [offset, present] of [
      [LEFT_HAND_OFFSET, hands[0]],
      [RIGHT_HAND_OFFSET, hands[1]],
    ] as Array<[number, boolean]>) {
      const wx = get(offset, 0)
      const wy = get(offset, 1)
      if (!present || (wx === 0 && wy === 0)) {
        for (let i = 0; i < N_HAND; i++) {
          out[(offset + i) * 2] = NaN
          out[(offset + i) * 2 + 1] = NaN
        }
        continue
      }
      for (let i = 0; i < N_HAND; i++) {
        if (i === 0) {
          out[offset * 2] = wx
          out[offset * 2 + 1] = wy
        } else {
          out[(offset + i) * 2] = wx + get(offset + i, 0) * HAND_DRAW_SCALE
          out[(offset + i) * 2 + 1] = wy + get(offset + i, 1) * HAND_DRAW_SCALE
        }
      }
    }
  } else {
    for (const [offset, present] of [
      [LEFT_HAND_OFFSET, hands[0]],
      [RIGHT_HAND_OFFSET, hands[1]],
    ] as Array<[number, boolean]>) {
      if (present) continue
      for (let i = 0; i < N_HAND; i++) {
        out[(offset + i) * 2] = NaN
        out[(offset + i) * 2 + 1] = NaN
      }
    }
  }
  return out
}

export function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  points: ArrayLike<number>,
  opts: DrawOptions = {},
): void {
  const {
    space = 'image',
    color = '#0f766e',
    handColor = color,
    lineWidth = 3,
    pointRadius = 2.5,
    alpha = 1,
    mirror = false,
    scale = 1,
    hands = [true, true],
  } = opts

  const w = ctx.canvas.width
  const h = ctx.canvas.height
  const drawable = toDrawable(points, space, hands)

  const project = (x: number, y: number): [number, number] => {
    let px: number
    let py: number
    if (space === 'image') {
      px = x * w
      py = y * h
    } else {
      const unit = (Math.min(w, h) / 3) * scale
      px = w / 2 + x * unit
      py = h / 2 + (y + 0.25) * unit
    }
    if (mirror) px = w - px
    return [px, py]
  }

  const valid = (i: number) =>
    Number.isFinite(drawable[i * 2]) &&
    Number.isFinite(drawable[i * 2 + 1]) &&
    !(drawable[i * 2] === 0 && drawable[i * 2 + 1] === 0)

  ctx.save()
  ctx.globalAlpha = alpha
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'

  const segment = (
    connections: Array<[number, number]>,
    offset: number,
    stroke: string,
    width: number,
  ) => {
    ctx.strokeStyle = stroke
    ctx.lineWidth = width
    ctx.beginPath()
    for (const [a, b] of connections) {
      const ia = a + offset
      const ib = b + offset
      if (!valid(ia) || !valid(ib)) continue
      const [x1, y1] = project(drawable[ia * 2], drawable[ia * 2 + 1])
      const [x2, y2] = project(drawable[ib * 2], drawable[ib * 2 + 1])
      ctx.moveTo(x1, y1)
      ctx.lineTo(x2, y2)
    }
    ctx.stroke()
  }

  segment(POSE_CONNECTIONS, 0, color, lineWidth)
  segment(HAND_CONNECTIONS, LEFT_HAND_OFFSET, handColor, Math.max(1.5, lineWidth - 1))
  segment(HAND_CONNECTIONS, RIGHT_HAND_OFFSET, handColor, Math.max(1.5, lineWidth - 1))

  if (pointRadius > 0) {
    ctx.fillStyle = handColor
    for (let i = 0; i < N_POINTS; i++) {
      // Skip the face points entirely - we never show or store face data.
      if (i > 0 && i < 11) continue
      if (!valid(i)) continue
      const [x, y] = project(drawable[i * 2], drawable[i * 2 + 1])
      ctx.beginPath()
      ctx.arc(x, y, i >= LEFT_HAND_OFFSET ? pointRadius : pointRadius * 1.3, 0, Math.PI * 2)
      ctx.fill()
    }
  }

  ctx.restore()
}

export function clear(ctx: CanvasRenderingContext2D): void {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height)
}

/** Fit a canvas to its CSS box at device pixel ratio. Returns true if resized. */
export function fitCanvas(canvas: HTMLCanvasElement): boolean {
  const rect = canvas.getBoundingClientRect()
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const w = Math.max(1, Math.round(rect.width * dpr))
  const h = Math.max(1, Math.round(rect.height * dpr))
  if (canvas.width === w && canvas.height === h) return false
  canvas.width = w
  canvas.height = h
  return true
}
