"""Local numerical preflight. Print evidence to stdout for the future checker."""
from pathlib import Path
import json
import sys

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from tools.verify_artifacts import verify


if __name__ == "__main__":
    print(json.dumps({"reviewer": "deterministic_python", "checks": verify(WORK)}, ensure_ascii=False, indent=2))
