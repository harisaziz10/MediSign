/**
 * Judging one recorded take, in plain language.
 *
 * This is deliberately a pure function with no React in it: the Record page
 * feeds it counts gathered while recording, and shows whatever comes back.
 *
 * What it CAN tell you: whether the camera delivered enough frames, whether
 * your upper body and hands were actually in view. What it cannot tell you,
 * without a trained model, is whether the *sign itself* is correct - for that,
 * compare with the reference on the Learn page.
 */

export interface TakeStats {
  /** frames captured while recording */
  frames: number
  /** frames with at least one hand detected */
  hands: number
  /** frames with both hands detected */
  both: number
  /** frames in which the body (shoulders) was detected */
  pose: number
}

export interface Verdict {
  /** true = do not save this take, ask for a retake */
  block: boolean
  tone: 'ok' | 'warn' | 'error'
  title: string
  lines: string[]
}

export const MIN_FRAMES = 15
export const MIN_POSE_FRACTION = 0.5
export const MIN_HAND_FRACTION = 0.3
export const GOOD_HAND_FRACTION = 0.6

const pct = (n: number, total: number): number => (total > 0 ? Math.round((100 * n) / total) : 0)

export function judgeTake(stats: TakeStats, label: string, takeMs: number, idleLabel = 'idle'): Verdict {
  const { frames, hands, both, pose } = stats
  const seconds = takeMs / 1000
  const fps = seconds > 0 ? Math.round(frames / seconds) : 0
  const handPct = pct(hands, frames)
  const posePct = pct(pose, frames)
  const isIdle = label === idleLabel

  if (frames < MIN_FRAMES) {
    return {
      block: true,
      tone: 'error',
      title: 'Not saved: the camera gave too few frames',
      lines: [
        `Only ${frames} frames were captured in ${seconds} seconds (about ${fps} per second).`,
        'Close other apps that use the camera, make sure the room is lit, and try again.',
      ],
    }
  }

  const info = [`${frames} frames captured (about ${fps} per second).`]

  if (isIdle) {
    return {
      block: false,
      tone: 'ok',
      title: `Saved an "${idleLabel}" clip`,
      lines: [
        ...info,
        'Idle takes can have hands in view or out of view. Vary what you do between takes: ' +
          'resting, talking, reaching for something, adjusting your hair.',
      ],
    }
  }

  if (posePct < MIN_POSE_FRACTION * 100) {
    return {
      block: true,
      tone: 'error',
      title: 'Not saved: your upper body was not in view',
      lines: [
        ...info,
        `Your shoulders were detected in only ${posePct}% of frames.`,
        'Sit or stand further back so both shoulders, your arms and your hands fit in the picture.',
      ],
    }
  }

  if (handPct < MIN_HAND_FRACTION * 100) {
    return {
      block: true,
      tone: 'error',
      title: 'Not saved: your hands were not visible',
      lines: [
        ...info,
        `A hand was detected in only ${handPct}% of frames (need at least ${Math.round(MIN_HAND_FRACTION * 100)}%).`,
        'Keep your hands inside the picture, in good light, and not hidden behind each other. Then retake.',
      ],
    }
  }

  if (handPct < GOOD_HAND_FRACTION * 100) {
    return {
      block: false,
      tone: 'warn',
      title: `Saved, but your hands were out of view for part of the "${label}" take`,
      lines: [
        ...info,
        `A hand was detected in ${handPct}% of frames; aim for ${Math.round(GOOD_HAND_FRACTION * 100)}% or more.`,
        'If you moved your hands out of the picture or into shadow, retake this one and delete the weak clip.',
      ],
    }
  }

  const lines = [
    ...info,
    `A hand was detected in ${handPct}% of frames` +
      (both > 0 ? `, both hands in ${pct(both, frames)}%.` : '.'),
    `Body in view in ${posePct}% of frames.`,
  ]
  return { block: false, tone: 'ok', title: `Good take: saved a "${label}" clip`, lines }
}

/** What to say when a trained model has looked at the saved take. */
export function modelRemark(label: string, predicted: string, confidence: number): string {
  const c = Math.round(confidence * 100)
  if (predicted === label) {
    return `The model reads this as "${predicted}" (${c}% sure), which matches.`
  }
  return (
    `The model reads this as "${predicted}" (${c}% sure), not "${label}". ` +
    'The model is still early, so this does not prove you signed it wrong - ' +
    'compare with the reference on the Learn page, and delete the clip if you made a mistake.'
  )
}

/** Shown when there is no trained model to check the sign itself. */
export const NO_MODEL_NOTE =
  'No model is trained yet, so I can only check that your hands and body were in view, ' +
  'not that the sign is correct. Compare with the reference on the Learn page.'
