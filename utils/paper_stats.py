"""
Paper-style evaluation tables (Nature SR MOBCF-ADDLM style):
per-class Accuracy, Precision, Recall, F-Score, MCC; weighted averages; confusion matrix.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)


def _mcc_ovr(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """One-vs-rest MCC for each class label (binary MCC treating class c as positive)."""
    out = np.zeros(n_classes, dtype=float)
    for c in range(n_classes):
        yt = (y_true == c).astype(int)
        yp = (y_pred == c).astype(int)
        if np.unique(yt).size < 2:
            out[c] = 0.0
        else:
            out[c] = matthews_corrcoef(yt, yp)
    return out


def build_multiclass_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> Tuple[Any, Dict[str, float], Dict[str, Any], Dict[str, Any], np.ndarray]:
    import pandas as pd

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1)
    acc_class = np.divide(
        cm.diagonal(), row_sums, out=np.zeros_like(row_sums, dtype=float), where=row_sums > 0
    )
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    mcc_c = _mcc_ovr(y_true, y_pred, len(class_names))

    rows = []
    for i, name in enumerate(class_names):
        rows.append(
            {
                "Class": str(name),
                "Accuracy_pct": round(100.0 * float(acc_class[i]), 2),
                "Precision_pct": round(100.0 * float(prec_c[i]), 2),
                "Recall_pct": round(100.0 * float(rec_c[i]), 2),
                "Fscore_pct": round(100.0 * float(f1_c[i]), 2),
                "MCC": round(float(mcc_c[i]), 4),
                "Support": int(sup_c[i]),
            }
        )

    acc_w = accuracy_score(y_true, y_pred)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    mcc_overall = matthews_corrcoef(y_true, y_pred)

    avg_weighted = {
        "row_label": "Average (weighted)",
        "Accuracy_pct": round(100.0 * float(acc_w), 2),
        "Precision_pct": round(100.0 * float(prec_w), 2),
        "Recall_pct": round(100.0 * float(rec_w), 2),
        "Fscore_pct": round(100.0 * float(f1_w), 2),
        "MCC": round(float(mcc_overall), 4),
    }
    avg_macro = {
        "row_label": "Average (macro)",
        "Accuracy_pct": round(100.0 * float(np.mean(acc_class[row_sums > 0])), 2)
        if np.any(row_sums > 0)
        else 0.0,
        "Precision_pct": round(100.0 * float(prec_m), 2),
        "Recall_pct": round(100.0 * float(rec_m), 2),
        "Fscore_pct": round(100.0 * float(f1_m), 2),
        "MCC": round(float(np.mean(mcc_c)), 4),
    }

    df = pd.DataFrame(rows)
    summary = {
        "overall_accuracy_pct": avg_weighted["Accuracy_pct"],
        "weighted_precision_pct": avg_weighted["Precision_pct"],
        "weighted_recall_pct": avg_weighted["Recall_pct"],
        "weighted_fscore_pct": avg_weighted["Fscore_pct"],
        "mcc_multiclass": avg_weighted["MCC"],
        "macro_precision_pct": round(100.0 * float(prec_m), 2),
        "macro_recall_pct": round(100.0 * float(rec_m), 2),
        "macro_fscore_pct": round(100.0 * float(f1_m), 2),
    }
    return df, summary, avg_weighted, avg_macro, cm


def paper_stats_bundle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    model_name: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Full JSON-serializable stats dict for one run."""
    df, summary, avg_w, avg_m, cm = build_multiclass_table(y_true, y_pred, class_names)
    bundle: Dict[str, Any] = {
        "model": model_name,
        "table_style": "multiclass_like_paper_table4",
        "per_class": df.to_dict(orient="records"),
        "average_weighted": avg_w,
        "average_macro": avg_m,
        "summary_metrics": summary,
        "confusion_matrix": cm.tolist(),
        "class_names": [str(c) for c in class_names],
    }
    if extra:
        bundle["extra"] = extra
    return bundle


def save_paper_stats(
    bundle: Dict[str, Any],
    json_path: str,
    csv_path: str,
) -> None:
    import pandas as pd

    def _json_default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, default=_json_default)

    rows = list(bundle["per_class"])
    rows.append(
        {
            "Class": bundle["average_weighted"]["row_label"],
            "Accuracy_pct": bundle["average_weighted"]["Accuracy_pct"],
            "Precision_pct": bundle["average_weighted"]["Precision_pct"],
            "Recall_pct": bundle["average_weighted"]["Recall_pct"],
            "Fscore_pct": bundle["average_weighted"]["Fscore_pct"],
            "MCC": bundle["average_weighted"]["MCC"],
            "Support": "",
        }
    )
    rows.append(
        {
            "Class": bundle["average_macro"]["row_label"],
            "Accuracy_pct": bundle["average_macro"]["Accuracy_pct"],
            "Precision_pct": bundle["average_macro"]["Precision_pct"],
            "Recall_pct": bundle["average_macro"]["Recall_pct"],
            "Fscore_pct": bundle["average_macro"]["Fscore_pct"],
            "MCC": bundle["average_macro"]["MCC"],
            "Support": "",
        }
    )
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def print_paper_table_console(bundle: Dict[str, Any], title: str) -> None:
    import pandas as pd

    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    df = pd.DataFrame(bundle["per_class"])
    print(df.to_string(index=False))
    print("\n--- Average (weighted) [paper headline row style] ---")
    for k, v in bundle["average_weighted"].items():
        print(f"  {k}: {v}")


def write_side_by_side_comparison(
    base_bundle_path: str,
    proposed_bundle_path: str,
    out_csv: str,
) -> Dict[str, Any]:
    """Load two paper_stats JSON files and write a compact comparison CSV + return dict."""
    import pandas as pd

    with open(base_bundle_path, encoding="utf-8") as f:
        base = json.load(f)
    with open(proposed_bundle_path, encoding="utf-8") as f:
        prop = json.load(f)

    rows = [
        {
            "Metric": "Accuracy_pct",
            "MOBCF_ADDLM_base": base["average_weighted"]["Accuracy_pct"],
            "Proposed": prop["average_weighted"]["Accuracy_pct"],
            "Delta_Proposed_minus_Base": round(
                float(prop["average_weighted"]["Accuracy_pct"])
                - float(base["average_weighted"]["Accuracy_pct"]),
                2,
            ),
        },
        {
            "Metric": "Precision_pct (weighted)",
            "MOBCF_ADDLM_base": base["average_weighted"]["Precision_pct"],
            "Proposed": prop["average_weighted"]["Precision_pct"],
            "Delta_Proposed_minus_Base": round(
                float(prop["average_weighted"]["Precision_pct"])
                - float(base["average_weighted"]["Precision_pct"]),
                2,
            ),
        },
        {
            "Metric": "Recall_pct (weighted)",
            "MOBCF_ADDLM_base": base["average_weighted"]["Recall_pct"],
            "Proposed": prop["average_weighted"]["Recall_pct"],
            "Delta_Proposed_minus_Base": round(
                float(prop["average_weighted"]["Recall_pct"])
                - float(base["average_weighted"]["Recall_pct"]),
                2,
            ),
        },
        {
            "Metric": "Fscore_pct (weighted)",
            "MOBCF_ADDLM_base": base["average_weighted"]["Fscore_pct"],
            "Proposed": prop["average_weighted"]["Fscore_pct"],
            "Delta_Proposed_minus_Base": round(
                float(prop["average_weighted"]["Fscore_pct"])
                - float(base["average_weighted"]["Fscore_pct"]),
                2,
            ),
        },
        {
            "Metric": "MCC (multiclass)",
            "MOBCF_ADDLM_base": base["average_weighted"]["MCC"],
            "Proposed": prop["average_weighted"]["MCC"],
            "Delta_Proposed_minus_Base": round(
                float(prop["average_weighted"]["MCC"]) - float(base["average_weighted"]["MCC"]),
                4,
            ),
        },
    ]
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    # Per-class F1 comparison (only classes present in both runs)
    per_base = {r["Class"]: r for r in base["per_class"]}
    per_prop = {r["Class"]: r for r in prop["per_class"]}
    common = sorted(set(per_base.keys()) & set(per_prop.keys()))
    pr_rows = []
    for c in common:
        pr_rows.append(
            {
                "Class": c,
                "Base_Fscore_pct": per_base[c]["Fscore_pct"],
                "Proposed_Fscore_pct": per_prop[c]["Fscore_pct"],
                "Delta_Fscore": round(
                    float(per_prop[c]["Fscore_pct"]) - float(per_base[c]["Fscore_pct"]), 2
                ),
            }
        )
    stem, ext = os.path.splitext(out_csv)
    per_path = f"{stem}_per_class_f1{ext or '.csv'}"
    if pr_rows:
        pd.DataFrame(pr_rows).to_csv(per_path, index=False)

    return {
        "comparison_rows": rows,
        "per_class_f1_csv": per_path if pr_rows else None,
        "base_model": base.get("model"),
        "proposed_model": prop.get("model"),
    }
