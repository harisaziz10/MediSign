/**
 * MediaPipe Tasks Vision in the browser.
 *
 * We run PoseLandmarker (33 points) and HandLandmarker (2 x 21 points) and
 * assemble exactly the same 227-value frame the Python pipeline builds, in the
 * same order. Video never leaves this file: only the numbers below are sent.
 *
 * Handedness note: MediaPipe reports handedness from the *subject's* point of
 * view on a non-mirrored image. We keep its label as-is so "left" means the
 * signer's left hand, matching the pose landmark indices.
 */

import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
  type HandLandmarkerResult,
  type PoseLandmarkerResult,
} from '@mediapipe/tasks-vision'

import {
  LEFT_HAND_OFFSET,
  N_COORDS,
  N_FEATURES,
  N_HAND,
  N_POINTS,
  N_POSE,
  RIGHT_HAND_OFFSET,
} from './constants'

const WASM_ROOT = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
const POSE_MODEL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'
const HAND_MODEL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'

export interface LandmarkResult {
  /** The 227-value feature frame, raw (un-normalised). */
  frame: Float32Array
  /** (75, 3) points for drawing. */
  points: Float32Array
  hasLeft: boolean
  hasRight: boolean
  hasPose: boolean
}

export class LandmarkEngine {
  private pose: PoseLandmarker | null = null
  private hands: HandLandmarker | null = null
  private lastTimestamp = -1

  async init(): Promise<void> {
    const fileset = await FilesetResolver.forVisionTasks(WASM_ROOT)
    this.pose = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: POSE_MODEL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numPoses: 1,
    })
    this.hands = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: HAND_MODEL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numHands: 2,
    })
  }

  get ready(): boolean {
    return this.pose !== null && this.hands !== null
  }

  close(): void {
    this.pose?.close()
    this.hands?.close()
    this.pose = null
    this.hands = null
  }

  /** Run both models on one video frame and build the 227-vector. */
  detect(video: HTMLVideoElement, timestampMs: number): LandmarkResult | null {
    if (!this.pose || !this.hands) return null
    // MediaPipe rejects non-increasing timestamps.
    const ts = timestampMs <= this.lastTimestamp ? this.lastTimestamp + 1 : timestampMs
    this.lastTimestamp = ts

    let poseResult: PoseLandmarkerResult
    let handResult: HandLandmarkerResult
    try {
      poseResult = this.pose.detectForVideo(video, ts)
      handResult = this.hands.detectForVideo(video, ts)
    } catch {
      return null
    }

    const points = new Float32Array(N_POINTS * N_COORDS)
    const frame = new Float32Array(N_FEATURES)

    const poseLms = poseResult.landmarks?.[0]
    const hasPose = Boolean(poseLms && poseLms.length >= N_POSE)
    if (hasPose && poseLms) {
      for (let i = 0; i < N_POSE; i++) {
        const p = poseLms[i]
        points[i * 3] = p.x
        points[i * 3 + 1] = p.y
        points[i * 3 + 2] = p.z ?? 0
      }
    }

    let hasLeft = false
    let hasRight = false
    const handsLms = handResult.landmarks ?? []
    for (let h = 0; h < handsLms.length; h++) {
      const label = handResult.handednesses?.[h]?.[0]?.categoryName ?? (h === 0 ? 'Left' : 'Right')
      const isLeft = label.toLowerCase().startsWith('l')
      if (isLeft && hasLeft) continue
      if (!isLeft && hasRight) continue
      const offset = isLeft ? LEFT_HAND_OFFSET : RIGHT_HAND_OFFSET
      const lms = handsLms[h]
      for (let i = 0; i < N_HAND && i < lms.length; i++) {
        const p = lms[i]
        points[(offset + i) * 3] = p.x
        points[(offset + i) * 3 + 1] = p.y
        points[(offset + i) * 3 + 2] = p.z ?? 0
      }
      if (isLeft) hasLeft = true
      else hasRight = true
    }

    frame.set(points, 0)
    frame[N_FEATURES - 2] = hasLeft ? 1 : 0
    frame[N_FEATURES - 1] = hasRight ? 1 : 0

    return { frame, points, hasLeft, hasRight, hasPose }
  }
}

/** Convert a frame to a plain array, for JSON over the wire. */
export function toPlain(frame: Float32Array): number[] {
  return Array.from(frame, (v) => Math.round(v * 10000) / 10000)
}
