"""Compatibility command for existing V5 jobs. New callers use trafficvision."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from trafficvision.cli.annotate import main

    main()
