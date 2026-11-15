"""Make the repo root importable so tests can `import src.*` — same pattern
as the notebooks (src/ is a plain module dir, not an installed package)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
