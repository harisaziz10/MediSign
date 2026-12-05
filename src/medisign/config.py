"""Single source of truth for MediSign.

Every script, the backend and the frontend contract read their constants from
here. If you change the sign list or the sequence length, change it HERE and
re-run extraction + training. Nothing else should hard-code these values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # WLASL_v0.3.json lives here
VIDEO_DIR = DATA_DIR / "videos"         # downloaded WLASL clips
LANDMARK_DIR = DATA_DIR / "landmarks"   # extracted .npy clips
OWN_DIR = DATA_DIR / "own"              # our own recordings (landmarks only)
MODEL_DIR = DATA_DIR / "models"         # checkpoints, onnx, label map
REPORT_DIR = DATA_DIR / "reports"       # csv/json/png produced by scripts

WLASL_JSON = RAW_DIR / "WLASL_v0.3.json"
METADATA_CSV = LANDMARK_DIR / "metadata.csv"
LABEL_MAP_JSON = MODEL_DIR / "label_map.json"
ONNX_MODEL = MODEL_DIR / "medisign.onnx"
REFERENCE_JSON = MODEL_DIR / "references.json"

for _d in (RAW_DIR, VIDEO_DIR, LANDMARK_DIR, OWN_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

IDLE_LABEL = "idle"

#: Candidate hospital vocabulary. `scripts/check_vocab.py` verifies every entry
#: against the real WLASL annotation file before you commit to it.
SIGNS: list[str] = [
    # Reception
    "hello", "please", "thank you", "sorry", "appointment", "wait",
    # Symptoms
    "pain", "cough", "stomach", "sick", "headache",
    # Needs
    "water", "help", "doctor", "medicine", "emergency",
    # Responses
    "yes", "no", "understand", "repeat",
]

CATEGORIES: dict[str, list[str]] = {
    "Reception": ["hello", "please", "thank you", "sorry", "appointment", "wait"],
    "Symptoms": ["pain", "cough", "stomach", "sick", "headache"],
    "Needs": ["water", "help", "doctor", "medicine", "emergency"],
    "Responses": ["yes", "no", "understand", "repeat"],
}

#: Short plain-language note on how each sign is made. Shown on the Learn cards.
DESCRIPTIONS: dict[str, str] = {
    "hello": "Flat hand at the side of the forehead, then move it out and away like a salute.",
    "please": "Flat hand on the chest, circle it clockwise a couple of times.",
    "thank you": "Flat hand touches the chin, then moves forward and down toward the other person.",
    "sorry": "Fist on the chest, circle it over the heart.",
    "appointment": "'A' hand circles above the other fist, then taps down onto it.",
    "wait": "Both hands palm up in front, fingers wiggling, the weaker hand ahead of the stronger one.",
    "pain": "Two index fingers point at each other and twist, held near the part that hurts.",
    "cough": "Clawed hand on the chest, bend forward slightly and shake the hand twice.",
    "stomach": "Flat or bent hand pats the stomach twice.",
    "sick": "Middle finger of one hand touches the forehead, the other touches the stomach.",
    "headache": "Two index fingers point at each other in front of the forehead and twist.",
    "water": "'W' hand taps the chin twice.",
    "help": "Fist with thumb up resting on the flat palm of the other hand, lift both together.",
    "doctor": "Fingertips of the 'D' hand tap the wrist of the other hand twice.",
    "medicine": "Middle finger touches the flat palm of the other hand and rocks side to side.",
    "emergency": "'E' hand shaken side to side up near the shoulder.",
    "yes": "Fist nods up and down at the wrist, like a head nodding.",
    "no": "Index and middle finger tap down onto the thumb once, sharply.",
    "understand": "Index finger flicks up from a fist at the side of the forehead.",
    "repeat": "Bent hand scoops from in front, back into the flat palm of the other hand.",
    IDLE_LABEL: "No sign. Hands resting, still, or out of frame.",
}

def all_labels() -> list[str]:
    """Model output classes: the vocabulary plus the idle class, sorted."""
    return sorted(SIGNS) + [IDLE_LABEL]

# --------------------------------------------------------------------------
# Feature geometry  (HARD RULE: do not change without re-extracting everything)
# --------------------------------------------------------------------------

N_POSE = 33
N_HAND = 21
N_POINTS = N_POSE + 2 * N_HAND            # 75
N_COORDS = 3                              # x, y, z
N_FLAGS = 2                               # left-hand present, right-hand present
N_FEATURES = N_POINTS * N_COORDS + N_FLAGS  # 227
SEQ_LEN = 30                              # frames per clip  -> (30, 227)

POSE_SLICE = slice(0, N_POSE)
LEFT_HAND_SLICE = slice(N_POSE, N_POSE + N_HAND)
RIGHT_HAND_SLICE = slice(N_POSE + N_HAND, N_POINTS)

# MediaPipe pose landmark indices we normalise against.
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

EPS = 1e-6

# --------------------------------------------------------------------------
# Live recognition (smoothing / idle gating) — all tunable
# --------------------------------------------------------------------------

@dataclass
class SmoothingConfig:
    confidence_threshold: float = 0.80   # min probability to accept a prediction
    consecutive_k: int = 4               # agreeing frames needed to emit a result
    cooldown_s: float = 1.0              # silence after emitting a result
    idle_label: str = IDLE_LABEL

@dataclass
class SegmentConfig:
    """Detects when a sign starts and stops in the live stream."""
    motion_start: float = 0.012     # normalised motion energy to enter 'signing'
    motion_stop: float = 0.006      # drop below this to leave 'signing'
    min_frames: int = 12            # shorter bursts are noise
    max_frames: int = 90            # ~3 s at 30 fps, then force a decision
    stop_frames: int = 6            # consecutive still frames that end a sign
    window_frames: int = 60         # fallback fixed window (~2 s)

@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 32
    epochs: int = 120
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 128
    dropout: float = 0.4
    patience: int = 20               # early stopping
    n_folds: int = 5                 # signer-grouped CV folds
    augment: bool = True

SMOOTHING = SmoothingConfig()
SEGMENT = SegmentConfig()
TRAIN = TrainConfig()

# --------------------------------------------------------------------------
# Download / extraction
# --------------------------------------------------------------------------

DOWNLOAD_TIMEOUT_S = 30
DOWNLOAD_WORKERS = 4
MIN_VIDEOS_PER_SIGN = 8     # warn below this
MIN_SIGNERS_PER_SIGN = 4    # warn below this

# Backend
API_HOST = "127.0.0.1"
API_PORT = 8000
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
