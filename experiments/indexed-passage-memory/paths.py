"""Repository-relative defaults, independent of shell environment and cwd."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = PROJECT_ROOT / 'datasets/indexed-passage-memory/quail-raw'
DEFAULT_DATA = PROJECT_ROOT / 'runs/indexed-passage-memory/quail-data'


def add_project_source():
    source = str(PROJECT_ROOT / 'src')
    if source not in sys.path:
        sys.path.insert(0, source)
