#!/usr/bin/env python3
"""Run tools/millie2/apple/flash/bench_op4.py unmodified, with the request model id set from BENCH_MODEL_ID:
the server answers 400 "Unknown model" to any id but its own alias (BF16 file: millie-2-flash-preview)."""
import os, sys
from pathlib import Path
sys.path.insert(0, os.environ.get('BENCH_DIR', str(Path(__file__).resolve().parents[3] / 'tools/millie2/apple/flash')))
import bench_op4
bench_op4.MODEL_ID = os.environ['BENCH_MODEL_ID']
sys.argv[0] = bench_op4.__file__
bench_op4.main()
