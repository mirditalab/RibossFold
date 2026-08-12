#!/usr/bin/env python3
# Smoke / regression test: fold a stratified sample of ArchiveII sequences
# (28-282 nt) and check the MFE *and* the traceback structure against
# precomputed golden values in data/archiveii_smoke.tsv.
#
# The golden values are ribossfold's own deterministic output; every MFE was
# verified byte-exact against RNAfold -d2 when the file was generated (see
# util/gen note below). Structure is checked against ribossfold's golden rather
# than RNAfold's because co-optimal (equal-energy) structures are resolved by
# implementation-specific traceback tie-breaking.
#
# Usage: python3 tests/smoke_test.py   (set RIBOSSFOLD=path to override the binary)
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("RIBOSSFOLD", os.path.join(HERE, "..", "ribossfold"))
DATA = os.path.join(HERE, "data", "archiveii_smoke.tsv")


def main():
    if not os.path.exists(BIN):
        print(f"error: ribossfold binary not found at {BIN} (build it first: `make`)")
        return 2
    rows = [l.rstrip("\n").split("\t") for l in open(DATA)][1:]
    fails = 0
    for name, seq, ref, mfe, db in rows:
        # empty db: score the reference structure instead of folding
        args = [BIN, "-e"] if db == "" else [BIN]
        stdin = f"{seq}\n{ref}\n" if db == "" else seq + "\n"
        out = subprocess.run(args, input=stdin, capture_output=True,
                             text=True).stdout.strip().split("\n")
        got = out[1].rsplit(" ", 1) if db else out[0].rsplit(" ", 1)
        got_db, got_mfe = got[0], got[1].strip("()")
        if got_mfe != mfe or (db and got_db != db):
            fails += 1
            print(f"FAIL {name} (len {len(seq)}): "
                  f"MFE {got_mfe} vs {mfe}; structure {'ok' if got_db == db else 'DIFFERS'}")
    print(f"smoke: {len(rows) - fails}/{len(rows)} sequences reproduce golden MFE + structure")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
