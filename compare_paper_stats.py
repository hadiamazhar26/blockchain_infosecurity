"""
Compare paper-style stats from base MOBCF-ADDLM vs proposed HADL-BC-IDS.

Prerequisites:
  python generate_results.py
  python generate_results_proposed.py

Outputs:
  results/comparison_vs_proposed.csv
  results/comparison_vs_proposed_per_class_f1.csv  (overlapping class names)
  paper_figures/shared/Fig_Arch_*.svg|.png — system architecture pipelines
  paper_figures/Fig_Comparison_With_BaselineSciRep_Table4.* — Literature vs reproduction vs proposed
"""
import os
import sys
from pathlib import Path

from utils.paper_stats import write_side_by_side_comparison
from utils.research_figures import export_architecture_diagrams, export_literature_comparison_from_json_paths


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    base_path = os.path.join(root, "results", "base_paper_stats.json")
    prop_path = os.path.join(root, "results_proposed", "proposed_paper_stats.json")
    out_csv = os.path.join(root, "results", "comparison_vs_proposed.csv")

    if not os.path.isfile(base_path):
        print(f"Missing {base_path}\nRun: python generate_results.py")
        sys.exit(1)
    if not os.path.isfile(prop_path):
        print(f"Missing {prop_path}\nRun: python generate_results_proposed.py")
        sys.exit(1)

    os.makedirs(os.path.join(root, "results"), exist_ok=True)
    info = write_side_by_side_comparison(base_path, prop_path, out_csv)
    print(f"Wrote {out_csv}")
    if info.get("per_class_f1_csv"):
        print(f"Wrote {info['per_class_f1_csv']}")
    print("\nHeadline comparison (weighted averages, %% except MCC):")
    for row in info["comparison_rows"]:
        print(
            f"  {row['Metric']}: base={row['MOBCF_ADDLM_base']} | proposed={row['Proposed']} | Delta={row['Delta_Proposed_minus_Base']}"
        )

    pf = Path(root) / "paper_figures"
    pf.mkdir(parents=True, exist_ok=True)
    export_architecture_diagrams(pf / "shared")
    export_literature_comparison_from_json_paths(
        base_path,
        prop_path,
        pf / "Fig_Comparison_With_BaselineSciRep_Table4",
    )
    print("\nExported architecture diagrams to paper_figures/shared/")
    print("Exported literature-vs-reproduction bar chart paper_figures/Fig_Comparison_With_BaselineSciRep_Table4.*")


if __name__ == "__main__":
    main()
