"""Online shoppers Experiment B; see ../README.md."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_b import main
if __name__=='__main__':main('shoppers')
