"""Convenience shim so `python -c "import config"` works from the repo root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from medisign.config import *  # noqa: F401,F403,E402
from medisign.config import SIGNS, SEQ_LEN, N_FEATURES, all_labels  # noqa: F401,E402
