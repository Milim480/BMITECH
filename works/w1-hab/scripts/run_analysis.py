"""Run the same calculation as the notebook; accepts an empty output directory."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Каталог для CSV, JSON и figures/")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(run(args.raw, args.output_dir, args.offline))
