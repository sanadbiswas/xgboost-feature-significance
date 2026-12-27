"""Make the existing research scripts importable without changing their layout."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "simulation" / "src", ROOT / "real_data" / "src"):
    sys.path.insert(0, str(directory))
