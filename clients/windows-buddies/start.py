"""Launch from any working directory, including a stdio client."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hlwin.cli import main

raise SystemExit(main())
