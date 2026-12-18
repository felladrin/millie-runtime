#!/usr/bin/env python3
"""mkprofile.py OUT SLOTS [--drop KEY...] [--set KEY=VAL...]: stock metal-profile.json + MILLIE_OVERRIDES.
Dropped keys are removed from the profile itself (not only overridden) so Session.mm never sees them."""
import json, os, sys
from pathlib import Path
# The measured runs used the fullprec branch's stock profile (bdb129f); BASE_PROFILE points at another one.
base = os.environ.get('BASE_PROFILE', str(Path(__file__).resolve().parents[3] / 'tools/millie2/apple/flash/metal-profile.json'))
out, slots, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
p = json.load(open(base)); mode = None; sets = {}
for a in rest:
    if a in ('--drop', '--set'): mode = a; continue
    if mode == '--drop': p.pop(a, None) if a in p else sys.exit(f"unknown key {a}")
    else: k, v = a.split('=', 1); sets[k] = v
p["MILLIE_OVERRIDES"] = {"PHONE_PHYSICAL_SLOTS": slots, **sets}
json.dump(p, open(out, 'w'), indent=1); print(out, len(p) - 1, "keys", p["MILLIE_OVERRIDES"])
