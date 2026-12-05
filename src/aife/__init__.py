"""AIFE Engine: firm-level AI intensity from online job postings."""

import os
import sys

if sys.platform == "darwin":
    # XGBoost and PyTorch each ship an OpenMP runtime; on macOS the two deadlock when both run
    # multi-threaded in one process.
    os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "1.0.0"
