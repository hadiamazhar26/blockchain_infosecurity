"""
Publication-oriented figures for IDS research exports.
Writes PNG (300 DPI) + SVG alongside for LaTeX/Word pipelines.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

from utils.literature_baselines import MOBCF_PAPER_MCCLASS_WEIGHTED_AVG, PAPER_SHORT_CITE


def _apply_style():
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.85)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
        }
    )


def _save_twice(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png, svg = stem.with_suffix(".png"), stem.with_suffix(".svg")
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)


def export_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    out_stem: Path,
    title: str,
) -> None:
    """Standalone confusion matrix."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        ax=ax,
        vmin=0,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    _save_twice(fig, out_stem)


def export_overall_metrics_bar(
    *,
    accuracy: float,
    precision: float,
    recall: float,
    f1: float,
    out_stem: Path,
    title: str,
    as_percent: bool = True,
) -> None:
    """Single-model Accuracy / Precision / Recall / F1 bar chart."""
    _apply_style()
    names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    if as_percent:
        vals = [accuracy * 100, precision * 100, recall * 100, f1 * 100]
        ylab = "Score (%)"
    else:
        vals = [accuracy, precision, recall, f1]
        ylab = "Score"
    fig, ax = plt.subplots(figsize=(8, 5))
    cols = sns.color_palette("muted", len(names))
    x = np.arange(len(names))
    ax.bar(x, vals, color=cols, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(ylab)
    ax.set_ylim(0, max(100.0 if as_percent else 1.05, max(vals, default=1.0) * 1.05))
    ax.set_title(title)
    if as_percent:
        ax.axhline(y=95, ls=":", color="gray", alpha=0.7)
    _save_twice(fig, out_stem)


def export_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    out_stem: Path,
    title: str,
) -> None:
    _apply_style()
    y_true = np.asarray(y_true).ravel()
    n_cls = len(class_names)
    fig, ax = plt.subplots(figsize=(7.5, 7))
    if n_cls == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"AUC={roc_auc:.3f}")
    else:
        y_bin = label_binarize(y_true, classes=range(n_cls))
        for i in range(n_cls):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=2, label=f"{class_names[i]} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    _save_twice(fig, out_stem)


def export_precision_recall_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    out_stem: Path,
    title: str,
) -> None:
    _apply_style()
    y_true = np.asarray(y_true).ravel()
    n_cls = len(class_names)
    fig, ax = plt.subplots(figsize=(7.5, 7))
    if n_cls == 2:
        prec, rec, _ = precision_recall_curve(y_true, y_prob[:, 1])
        ax.plot(rec, prec, lw=2, label="PR")
    else:
        y_bin = label_binarize(y_true, classes=range(n_cls))
        for i in range(n_cls):
            prec, rec, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
            ax.plot(rec, prec, lw=2, label=f"{class_names[i]}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=9)
    _save_twice(fig, out_stem)


def export_train_vs_validation_epoch(
    history: Dict[str, List[float]],
    out_stem: Path,
    title: str,
) -> None:
    """Uses keys train_acc, val_acc and optional train_loss, val_loss."""
    _apply_style()
    has_loss = (
        history.get("train_loss")
        and history.get("val_loss")
        and len(history["train_loss"]) > 0
    )
    nrows = 2 if has_loss else 1
    fig, axes = plt.subplots(nrows, 1, figsize=(8, 3.8 + (3.8 if has_loss else 0)))
    if nrows == 1:
        axes = [axes]
    ep = np.arange(1, len(history["train_acc"]) + 1)
    axes[0].plot(ep, history["train_acc"], "o-", label="Training accuracy")
    axes[0].plot(ep, history["val_acc"], "s-", label="Validation accuracy")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_title(title)
    axes[0].legend()
    axes[0].set_ylim(0, 1.02)
    if has_loss:
        axes[1].plot(ep, history["train_loss"], "o-", label="Training loss")
        axes[1].plot(ep, history["val_loss"], "s-", label="Validation loss")
        axes[1].set_ylabel("Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
    plt.tight_layout()
    _save_twice(fig, out_stem)


def export_train_vs_validation_rounds(
    fl_history: Dict[str, List[float]],
    out_stem: Path,
    title: str,
) -> None:
    """Communication rounds (federated) vs train/val accuracy proxy."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    rnd = np.arange(1, len(fl_history["round_train_acc"]) + 1)
    ax.plot(rnd, fl_history["round_train_acc"], "o-", lw=2, label="Training acc. (FedAvg)")
    ax.plot(rnd, fl_history["round_val_acc"], "s-", lw=2, label="Validation acc.")
    ax.set_xticks(rnd)
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    _save_twice(fig, out_stem)


def export_benchmark_vs_literature(
    *,
    literature: Dict[str, float],
    our_mobcf: Dict[str, float],
    proposed: Dict[str, float],
    out_stem: Path,
    note: str = "",
) -> None:
    """
    Grouped bars: Accuracy, Precision, Recall, F-score (%%).
    Second small panel or twin axis could clutter; MCC plotted as separate subplot.
    our_mobcf/proposed metrics as fractions -> converted to pct in figure.
    """
    _apply_style()
    cats = ["Accuracy", "Prec.", "Recall", "F1"]
    Lit = [
        literature["Accuracy_pct"],
        literature["Precision_pct"],
        literature["Recall_pct"],
        literature["Fscore_pct"],
    ]
    Mb = [
        our_mobcf["Accuracy_pct"],
        our_mobcf["Precision_pct"],
        our_mobcf["Recall_pct"],
        our_mobcf["Fscore_pct"],
    ]
    Pr = [
        proposed["Accuracy_pct"],
        proposed["Precision_pct"],
        proposed["Recall_pct"],
        proposed["Fscore_pct"],
    ]
    x = np.arange(len(cats))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    ax = axes[0]
    ax.bar(x - w, Lit, w, label=PAPER_SHORT_CITE, edgecolor="k", linewidth=0.4)
    ax.bar(x, Mb, w, label="Our MOBCF-ADDLM reproduction", edgecolor="k", linewidth=0.4)
    ax.bar(x + w, Pr, w, label="Our proposed framework", edgecolor="k", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Score (%)")
    floor = max(0.0, min(min(Lit), min(Mb), min(Pr)) - 5.0)
    ax.set_ylim(floor, 100.99)
    ax.set_title("(a) Multiclass averages (weighted, %)")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    mcc_names = ["Literature\n(reported avg.)", "Our MOBCF\n(repro.)", "Proposed"]
    mcc_vals = [literature["MCC"], our_mobcf["MCC"], proposed["MCC"]]
    bx = np.arange(3)
    ax2.bar(bx, mcc_vals, width=0.55, edgecolor="k", linewidth=0.45, color=sns.color_palette("Set2", 3))
    ax2.set_xticks(bx)
    ax2.set_xticklabels(mcc_names)
    ax2.set_ylim(0, 1.02)
    ax2.set_title("(b) Multiclass MCC")
    ax2.set_ylabel("Matthews correlation")

    plt.suptitle("Comparison with baseline paper (multiclass averages)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.subplots_adjust(top=0.86)
    if note:
        fig.text(
            0.5,
            0.01,
            note,
            ha="center",
            fontsize=8,
            wrap=True,
            color="dimgray",
        )
        plt.subplots_adjust(bottom=0.12)
    _save_twice(fig, out_stem)


def diagram_mobcf_architecture(out_stem: Path) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2)
    boxes = [
        (0.1, 0.85, "IoT traffic /\nBoT-IoT features"),
        (1.85, 0.85, "Min-max\nscaling"),
        (3.65, 0.85, "Blockchain\n(logging)"),
        (5.05, 0.85, "Aquila optimizer\n(Feature selection)"),
        (7.05, 0.85, "DBN\n(classifier)"),
        (8.55, 0.85, "Red Panda optimizer\n(DBN tuning)"),
    ]
    for x, y, t in boxes:
        box = FancyBboxPatch((x, y), 1.48, 0.92, boxstyle="round,pad=0.04", ec="steelblue", fc="#e8f2ff")
        ax.add_patch(box)
        ax.text(x + 0.74, y + 0.46, t, va="center", ha="center", fontsize=10)

    arrows = [(1.61, 1.31), (3.61, 1.31), (5.53, 1.31), (7.53, 1.31), (8.52, 1.31)]
    for sx, sy in arrows:
        arr = FancyArrowPatch((sx, sy), (sx + 1.06, sy), arrowstyle="-|>", mutation_scale=16, lw=2, color="#333333")
        ax.add_patch(arr)
    ax.set_title("MOBCF-ADDLM conceptual architecture (Sci Rep baseline)", fontsize=13, pad=22)
    _save_twice(fig, out_stem)


def diagram_proposed_architecture(out_stem: Path) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_axis_off()
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 2.8)
    flow = [
        (0.1, 2.0, "Network traffic\n(features)"),
        (1.6, 2.0, "Norm + balance\n(min-max, SMOTE)"),
        (3.65, 2.0, "Filter +\nGenetic Alg.\n(Feature selection)"),
        (6.05, 2.0, "Federated\nclients (×K)"),
        (8.1, 2.0, "CNN+LSTM\nGlobal model"),
        (9.6, 2.0, "Lightweight\nhash chain log"),
        (5.95, 0.62, "Secure alerts /\nmulticlass verdict"),
    ]
    for x, y, t in flow[:-1]:
        box = FancyBboxPatch((x, y), 1.72, 0.92, boxstyle="round,pad=0.04", ec="darkgreen", fc="#f0ffe8")
        ax.add_patch(box)
        ax.text(x + 0.86, y + 0.46, t, va="center", ha="center", fontsize=10)
    x, y, t = flow[-1]
    box = FancyBboxPatch((x, y), 2.82, 0.78, boxstyle="round,pad=0.04", ec="#666", fc="#fff7e8")
    ax.add_patch(box)
    ax.text(x + 1.41, y + 0.39, t, va="center", ha="center", fontsize=11)

    def arr(x0, y0, x1, y1):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=15, lw=2, color="#333"
            )
        )

    arr(2.82, 2.46, 3.64, 2.46)
    arr(5.42, 2.46, 6.04, 2.46)
    arr(7.89, 2.46, 8.08, 2.46)
    arr(9.85, 2.46, 9.94, 1.92)
    ax.set_title("Proposed federated IDS + blockchain logging architecture", fontsize=13, pad=18)
    _save_twice(fig, out_stem)


def export_compact_grid_overview(
    cm: np.ndarray,
    labels: Sequence[str],
    metrics_pct: Sequence[float],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    history: Dict[str, List[float]],
    out_dir: Path,
    prefix: str,
    title_stub: str,
    fl_round_history: Optional[Dict[str, List[float]]] = None,
) -> None:
    """
    Four-panel montage on one page for the paper supplementary.
    metrics_pct: Accuracy, Precision, Recall, F1 as percentages already.
    """
    _apply_style()
    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.32)

    ax0 = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax0
    )
    ax0.set_title(f"{title_stub}: confusion matrix")
    ax0.set_xlabel("Predicted")
    ax0.set_ylabel("Actual")

    ax1 = fig.add_subplot(gs[0, 1])
    namez = ["Acc.", "Prec.", "Recall", "F1"]
    ax1.bar(namez, metrics_pct)
    ax1.set_ylim(0, min(103, max(metrics_pct + [5]) + 8))
    ax1.set_ylabel("(%)")
    ax1.set_title(f"{title_stub}: overall classification metrics")

    ax2 = fig.add_subplot(gs[1, 0])
    y_true_np = np.asarray(y_true).ravel()
    n_cls = len(labels)
    if n_cls <= 2:
        fpr, tpr, _ = roc_curve(y_true_np, y_prob[:, max(1, n_cls - 1)])
        ax2.plot(fpr, tpr, lw=2, label=f"AUC={auc(fpr, tpr):.3f}")
    else:
        y_bin = label_binarize(y_true_np, classes=range(n_cls))
        for i in range(n_cls):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            ax2.plot(fpr, tpr, lw=2, label=f"{labels[i]}")
    ax2.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax2.set_title(f"{title_stub}: ROC curves")
    ax2.legend(fontsize=7, loc="lower right")

    ax3 = fig.add_subplot(gs[1, 1])
    drew_curve = False
    if fl_round_history and len(fl_round_history.get("round_train_acc", [])) > 0:
        rn = np.arange(1, len(fl_round_history["round_train_acc"]) + 1)
        ax3.plot(rn, fl_round_history["round_train_acc"], "o-", label="Fed train acc.")
        ax3.plot(rn, fl_round_history["round_val_acc"], "s-", label="Fed val acc.")
        ax3.set_xlabel("Federated round")
        ax3.set_title(f"{title_stub}: training curves")
        drew_curve = True
    elif history and len(history.get("train_acc", [])) > 0:
        ep = np.arange(1, len(history["train_acc"]) + 1)
        ax3.plot(ep, history["train_acc"], "o-", label="Train acc.")
        ax3.plot(ep, history["val_acc"], "s-", label="Val acc.")
        ax3.set_xlabel("Epoch")
        ax3.set_title(f"{title_stub}: train vs validation (accuracy)")
        drew_curve = True
    if not drew_curve:
        ax3.axis("off")
        ax3.text(0.5, 0.5, "(No epoch / FL round traces logged)", ha="center", fontsize=11)
    else:
        ax3.legend(loc="lower right", fontsize=8)
    plt.suptitle(f"{title_stub} — consolidated figure", fontsize=14, fontweight="bold")

    png = Path(out_dir) / f"{prefix}_FigureGrid.png"
    svg = Path(out_dir) / f"{prefix}_FigureGrid.svg"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(png, bbox_inches="tight", dpi=300)
    plt.savefig(svg, bbox_inches="tight")
    plt.close(fig)


def export_architecture_diagrams(out_folder: Optional[Path] = None) -> None:
    out = Path(out_folder or "paper_figures/shared")
    diagram_mobcf_architecture(out / "Fig_Arch_MOBCF_ADDLM_pipeline")
    diagram_proposed_architecture(out / "Fig_Arch_proposed")


def export_literature_comparison_from_json_paths(
    base_json: str,
    proposed_json: str,
    out_stem: Path,
) -> None:
    import json

    lit = MOBCF_PAPER_MCCLASS_WEIGHTED_AVG
    with open(base_json, encoding="utf-8") as f:
        jb = json.load(f)
    with open(proposed_json, encoding="utf-8") as f:
        jp = json.load(f)
    our_b = jb["average_weighted"]
    our_p = jp["average_weighted"]
    export_benchmark_vs_literature(
        literature=lit,
        our_mobcf={
            "Accuracy_pct": our_b["Accuracy_pct"],
            "Precision_pct": our_b["Precision_pct"],
            "Recall_pct": our_b["Recall_pct"],
            "Fscore_pct": our_b["Fscore_pct"],
            "MCC": float(our_b["MCC"]),
        },
        proposed={
            "Accuracy_pct": our_p["Accuracy_pct"],
            "Precision_pct": our_p["Precision_pct"],
            "Recall_pct": our_p["Recall_pct"],
            "Fscore_pct": our_p["Fscore_pct"],
            "MCC": float(our_p["MCC"]),
        },
        out_stem=out_stem,
        note="Weighted averages match export protocol; Literature row follows reported multiclass means in Sci Rep.; dataset slice may differ from the original study.",
    )


def build_paper_figure_bundle(
    *,
    variant: str,
    out_root: Path,
    class_names: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    epoch_history: Dict[str, List[float]],
    fl_round_history: Optional[Dict[str, List[float]]] = None,
    headline_acc: float,
    headline_prec: float,
    headline_rec: float,
    headline_f1: float,
) -> None:
    """Export all standalone assets under paper_figures/{variant}/."""
    variant_dir = Path(out_root)
    variant_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(np.asarray(y_true).ravel(), np.asarray(y_pred).ravel(), labels=range(len(class_names)))

    title_base = variant.replace("_", " ")
    export_confusion_matrix(cm, class_names, variant_dir / "Fig01_ConfusionMatrix", title=f"{title_base} — Test set CM")
    export_overall_metrics_bar(
        accuracy=headline_acc,
        precision=headline_prec,
        recall=headline_rec,
        f1=headline_f1,
        out_stem=variant_dir / "Fig02_OverallMetricBars",
        title=f"{title_base} — Accuracy, Precision, Recall, F1 (weighted)",
    )
    export_roc_curves(
        y_true,
        y_prob,
        list(class_names),
        variant_dir / "Fig03_ROC_MultiClass",
        f"{title_base} — multiclass ROC",
    )
    export_precision_recall_curves(
        y_true,
        y_prob,
        list(class_names),
        variant_dir / "Fig03b_PR_MultiClass",
        f"{title_base} — precision–recall",
    )
    use_hist = epoch_history if (epoch_history and len(epoch_history.get("train_acc", [])) > 0) else {}
    if fl_round_history and len(fl_round_history.get("round_train_acc", [])) >= 1:
        export_train_vs_validation_rounds(
            fl_round_history,
            variant_dir / "Fig04_Training_vs_Validation",
            f"{title_base} — federated rounds (accuracy)",
        )
    elif use_hist and len(use_hist.get("train_acc", [])) > 0:
        export_train_vs_validation_epoch(
            use_hist,
            variant_dir / "Fig04_Training_vs_Validation",
            f"{title_base} — epochs (DBN phases)",
        )

    export_compact_grid_overview(
        cm,
        class_names,
        [headline_acc * 100, headline_prec * 100, headline_rec * 100, headline_f1 * 100],
        y_true,
        y_prob,
        epoch_history if use_hist else {},
        variant_dir,
        f"{variant}_combined",
        title_base,
        fl_round_history=fl_round_history,
    )
