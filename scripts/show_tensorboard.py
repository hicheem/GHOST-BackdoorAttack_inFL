"""Launch TensorBoard for the current experiment base defined in .env."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values


def resolve_env(env_file: Path) -> dict:
    """Load .env and expand variables that reference other keys (e.g. RUNS_FLD=runs_${BASE})."""
    raw = dotenv_values(env_file)
    resolved = {}
    for key, value in raw.items():
        for ref_key, ref_val in raw.items():
            value = value.replace(f"${{{ref_key}}}", ref_val or "")
            value = value.replace(f"${ref_key}", ref_val or "")
        resolved[key] = value
    return resolved


def main():
    parser = argparse.ArgumentParser(description="Launch TensorBoard for the current experiment.")
    parser.add_argument("--port", type=int, default=6006, help="TensorBoard port (default: 6006)")
    parser.add_argument("--env", type=str, default=".env", help="Path to .env file (default: .env)")
    parser.add_argument("--filter", type=str, default=None, help="Only show runs whose name contains this string")
    args = parser.parse_args()

    env_path = Path(args.env)
    if not env_path.exists():
        print(f"[error] .env file not found: {env_path}", file=sys.stderr)
        sys.exit(1)

    env = resolve_env(env_path)
    base = env.get("BASE", "<not set>")
    runs_fld = env.get("RUNS_FLD")

    if not runs_fld:
        print("[error] RUNS_FLD is not defined in .env", file=sys.stderr)
        sys.exit(1)

    log_dir = Path("experiment_outcomes") / runs_fld

    if not log_dir.exists():
        print(f"[error] Log directory does not exist: {log_dir}", file=sys.stderr)
        sys.exit(1)

    # Build per-run logdir map so TensorBoard shows each run by name
    run_dirs = sorted(log_dir.iterdir()) if log_dir.is_dir() else []
    if args.filter:
        run_dirs = [r for r in run_dirs if args.filter in r.name]

    if not run_dirs:
        print(f"[warning] No runs found in {log_dir}", file=sys.stderr)
        logdir_arg = str(log_dir)
    else:
        # Format: "name1:path1,name2:path2,..."
        logdir_arg = ",".join(f"{r.name}:{r}" for r in run_dirs if r.is_dir())

    host = "0.0.0.0"
    print(f"  Base      : {base}")
    print(f"  Runs dir  : {log_dir}")
    print(f"  Runs found: {len(run_dirs)}")
    print(f"  URL       : http://{host}:{args.port}")
    print()

    cmd = [sys.executable, "-m", "tensorboard.main", "--logdir", logdir_arg, "--port", str(args.port), "--bind_all"]
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nTensorBoard stopped.")
    except FileNotFoundError:
        print("[error] TensorBoard not found. Install it with: pip install tensorboard", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
