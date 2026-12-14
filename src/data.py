"""Location of optional datasets. Synthetic tasks need no files."""

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("STEP2_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
