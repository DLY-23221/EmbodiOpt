"""AS2 Agent. Source checkout with a shared, hardware-independent import path."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

# Standalone SDK helpers also import these modules under Python -I -S.
# Keep their original names so both processes use the same low-level code.
for directory in (ROOT, ROOT / "core"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
