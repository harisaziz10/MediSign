/**
 * Mirrors src/medisign/config.py. If you change the feature layout in Python,
 * change it here too - these two files are the training/serving contract.
 */

export const N_POSE = 33
export const N_HAND = 21
export const N_POINTS = N_POSE + 2 * N_HAND // 75
export const N_COORDS = 3
export const N_FEATURES = N_POINTS * N_COORDS + 2 // 227
export const SEQ_LEN = 30

export const POSE_OFFSET = 0
export const LEFT_HAND_OFFSET = N_POSE
export const RIGHT_HAND_OFFSET = N_POSE + N_HAND

export const IDLE_LABEL = 'idle'

/** MediaPipe pose connections, upper body only - we never draw the face. */
export const POSE_CONNECTIONS: Array<[number, number]> = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
]

/** Standard MediaPipe hand skeleton. */
export const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
]

export const CATEGORY_ORDER = ['Reception', 'Symptoms', 'Needs', 'Responses', 'Other']

export const CATEGORY_STYLE: Record<string, string> = {
  Reception: 'bg-sky-100 text-sky-800 dark:bg-sky-500/15 dark:text-sky-300',
  Symptoms: 'bg-rose-100 text-rose-800 dark:bg-rose-500/15 dark:text-rose-300',
  Needs: 'bg-amber-100 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300',
  Responses: 'bg-emerald-100 text-emerald-800 dark:bg-emerald-500/15 dark:text-emerald-300',
  Other: 'bg-slate-100 text-slate-700 dark:bg-slate-700/40 dark:text-slate-300',
}
