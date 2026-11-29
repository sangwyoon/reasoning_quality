import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Runner directories on sys.path for every test file, so each file passes when run alone.
for _path in (ROOT, ROOT / "additional_experiments" / "benchmarks",
              ROOT / "additional_experiments" / "semantic_and_structural"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
