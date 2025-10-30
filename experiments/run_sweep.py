#!/usr/bin/env python3
"""
run_sweep.py

Launcher that runs your hydra-decorated entrypoint (experiments.main) in multirun mode.
Behavior change you requested:
- By default DO NOT override or append any 'sweep' config group on the CLI.
  This lets Hydra use the sweep file selected in your main/default config.
- If you want to override the sweep selection from code/CLI, you can pass --sweep to
  explicitly select one (optional). When using --sweep you control whether to append
  (+sweep=...) or replace (sweep=...) using --append-sweep/--no-append-sweep.

Usage:
  # Use the sweep selected in your config/defaults (recommended)
  python -m experiments.run_sweep

  # Override sweep to sweep_gamma (append to defaults if needed)
  python -m experiments.run_sweep --sweep sweep_gamma

  # Override sweep and replace existing sweep entry in defaults
  python -m experiments.run_sweep --sweep sweep_gamma --no-append-sweep

  # Forward extra Hydra overrides (e.g. change controller params)
  python -m experiments.run_sweep controller.lambda_g=0.01
"""
from pathlib import Path
import argparse
import shlex
import subprocess
import sys

def build_cmd(python: str, use_module: bool, module_or_path: str, multirun: bool,
              sweep_name: str | None, append_sweep: bool, extra_args: list[str]):
    cmd = [python]
    if use_module:
        cmd += ["-m", module_or_path]
    else:
        cmd += [module_or_path]

    if multirun:
        cmd += ["--multirun"]

    # Only add a sweep override if the user explicitly passed --sweep.
    if sweep_name:
        prefix = "+" if append_sweep else ""
        cmd += [f"{prefix}sweep={sweep_name}"]

    if extra_args:
        cmd += extra_args
    return cmd

def main():
    parser = argparse.ArgumentParser(
        description="Run Hydra multirun for experiments.main using sweep selected in defaults by default."
    )
    parser.add_argument(
        "--sweep",
        type=str,
        default=None,
        help="(optional) Name of sweep config to override defaults (e.g. sweep_gamma). If omitted, the sweep selected in your config/defaults is used."
    )
    parser.add_argument(
        "--no-append-sweep",
        dest="append_sweep",
        action="store_false",
        help="When using --sweep, use sweep=<name> to replace instead of +sweep=<name>. By default we append if you pass --sweep."
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python interpreter to use (default: current interpreter)."
    )
    parser.add_argument(
        "--no-multirun",
        action="store_true",
        help="Run a single job instead of multirun (useful for debugging)."
    )
    parser.add_argument(
        "--script",
        type=str,
        default="experiments/main.py",
        help="If you prefer running the file directly instead of module, set this. Default: experiments/main.py"
    )
    parser.add_argument(
        "--module",
        dest="use_module",
        action="store_true",
        help="Run experiments.main as a module (python -m experiments.main). Default: module execution."
    )
    parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="Extra args forwarded to the underlying script / Hydra (e.g. controller.lambda_g=0.02)."
    )

    args = parser.parse_args()

    # normalize forwarded extra args (strip leading '--' if user used it)
    extra = args.extra[:]
    if extra and extra[0] == "--":
        extra = extra[1:]

    # Use module run by default (recommended so Hydra finds experiments/config)
    # If user explicitly passed --script and didn't pass --module, run the script file.
    use_module = True
    if "--script" in sys.argv[1:] and "--module" not in sys.argv[1:]:
        use_module = False
    if "--module" in sys.argv[1:]:
        use_module = True

    multirun = not args.no_multirun

    python_path = Path(args.python)
    if not python_path.exists():
        print(f"Warning: Python executable '{args.python}' not found. Trying to run anyway.", file=sys.stderr)

    target = "experiments.main" if use_module else args.script

    # IMPORTANT: default behavior is NOT to override `sweep` via CLI, so we don't add it if args.sweep is None.
    cmd = build_cmd(
        python=args.python,
        use_module=use_module,
        module_or_path=target,
        multirun=multirun,
        sweep_name=args.sweep,
        append_sweep=args.append_sweep if args.sweep else True,
        extra_args=extra
    )

    printable = " ".join(shlex.quote(p) for p in cmd)
    print(f"Running command:\n  {printable}\n")

    try:
        proc = subprocess.run(cmd)
        sys.exit(proc.returncode)
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        sys.exit(130)
    except FileNotFoundError as e:
        print(f"Failed to run command: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"Unexpected error launching sweep: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()