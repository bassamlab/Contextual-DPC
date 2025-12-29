"""
Minimal, robust batch wrapper that iterates multirun subfolders under a base
directory and calls the heatmap module's main() for each run.

Usage examples:
  # List candidates (default):
  python batch_wrapper.py --base outputs/multirun

  # Actually run heatmap for every multirun dir and forward heatmap CLI args:
  python batch_wrapper.py --base outputs/multirun --all -- --metric my.metric --save_plot True
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import List

# Adjust this import to point at your heatmap module
from sweep_2d_heatmap import main as heatmap_main, list_multirun_dirs


def parse_wrapper_args(argv: List[str] | None = None) -> argparse.Namespace:
    """
    Parse wrapper arguments. Everything after the first "--" is treated as
    forwarded args for the heatmap script.
    """
    p = argparse.ArgumentParser(description="Batch wrapper for sweep_2d_heatmap.")
    p.add_argument("--base", default="outputs/multirun", help="Base path containing multirun dirs.")
    p.add_argument("--all", action="store_true", help="Iterate over all discovered multirun subfolders under --base.")
    # Capture all remaining arguments to forward to the heatmap script. User should put forwarded args after "--"
    p.add_argument("forward", nargs=argparse.REMAINDER,
                   help="Arguments to forward to the heatmap script (put after --).")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    args = parse_wrapper_args(argv)

    base = Path(args.base)
    if not base.exists():
        print("Base path does not exist:", base)
        return

    # Discover multirun dirs using the helper from the heatmap module
    candidates = list_multirun_dirs(base)
    if not candidates:
        print("No multirun directories found under:", base)
        return

    # forwarded may include a leading "--" because of REMAINDER; drop it if present
    forwarded: List[str] = list(args.forward)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]

    # If --all not provided: just list candidates (keeps behaviour you showed)
    if not args.all:
        print("Candidate multirun dirs:")
        for c in candidates:
            print(" -", c)
        return

    print(f"Found {len(candidates)} multirun dirs under {base}. Running batch...")

    for idx, candidate in enumerate(candidates, start=1):
        print(f"[{idx}/{len(candidates)}] Running heatmap for: {candidate.name}")

        # Build argv for heatmap_main. We pass --base and --run-name so the heatmap script
        # selects this particular multirun directory.
        sweep_argv = ["--base", str(base), "--run-name", candidate.name] + forwarded

        old_argv = sys.argv
        try:
            # set sys.argv so the imported main() sees the CLI we want it to see
            sys.argv = ["sweep_2d_heatmap_main"] + sweep_argv
            heatmap_main()
        except SystemExit:
            # argparse or the heatmap main may call sys.exit(); we catch to continue batch
            pass
        except Exception as e:
            print(f"Error while processing {candidate}: {e}")
        finally:
            sys.argv = old_argv

    print("Batch finished.")


if __name__ == "__main__":
    main()