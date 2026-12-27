# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regenerate OrgKB end to end: uv run data/scripts/regenerate.py [--seed N] [--out DIR]"""
import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_SEED = 13
DEFAULT_OUT = Path(__file__).resolve().parents[1]
STEPS = ["make_world.py", "make_directory.py", "make_corpus.py", "build_graph.py", "eval_graph.py", "validate.py"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: 13)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Data root directory (default: data/)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = str(args.out.resolve())
    seed = str(args.seed)
    here = Path(__file__).resolve().parent
    for step in STEPS:
        print(f"== {step} --seed {seed} --out {out}", flush=True)
        subprocess.run([sys.executable, str(here / step), "--seed", seed, "--out", out], check=True)


if __name__ == "__main__":
    main()
