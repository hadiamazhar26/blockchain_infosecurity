"""
Run the evaluation stack end-to-end (same order as typical workflow).

Uses default MOBCF_DATA unless already set in the environment.
Stages: audit_data -> paper subset -> MOBCF results -> proposed -> stats compare -> graphs compare.

Usage:
  python run_full_pipeline.py
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)


def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}\n", flush=True)
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(r.returncode)


def main() -> None:
    # Clear accidental MOBCF_DATA from parent shell if we want deterministic default —
    # user may have set MOBCF_DATA deliberately; respect it if already set.
    run(["audit_data.py"])
    run(["build_paper_dataset.py"])
    run(["generate_results.py"])
    run(["generate_results_proposed.py"])
    run(["compare_paper_stats.py"])
    run(["compare_both.py"])
    print("\n=== Pipeline finished ===")


if __name__ == "__main__":
    main()
