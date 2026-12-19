"""Hotel Experiment B entry point. See experiment B/README.md."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_b import main

if __name__ == "__main__":
    main("hotel")
