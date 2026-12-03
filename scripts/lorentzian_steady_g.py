"""Run the Lorentzian steady g experiment. See --help."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._lorentzian import main


if __name__ == "__main__":
    main("steady_g")
