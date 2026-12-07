#!/usr/bin/env python3
"""DEPRECATED shim -> pipeline/gate3_frame_select.py (canonical code)."""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
from gate3_frame_select import main  # noqa: E402

if __name__ == "__main__":
    main()
