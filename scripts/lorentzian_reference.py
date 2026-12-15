"""Compute source-distance references for a completed KNEEP run."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.lorentzian_reference import compute_reference, render_reference
from scripts.lramb_poisson_range import _device

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="KNEEP run folder")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lramb-root", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    cases = sorted(p for p in args.input.glob("case_*") if p.is_dir())
    if not cases:
        parser.error("No case directories found")
    for case in cases:
        if not args.plot_only:
            compute_reference(case, _device(args.device), args.batch_size, args.lramb_root)
        render_reference(case)
