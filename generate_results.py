import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support, matthews_corrcoef, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import time
import os
from pathlib import Path

from utils.scaler import min_max_scaling, transform_min_max
from utils.paper_stats import paper_stats_bundle, print_paper_table_console, save_paper_stats
from blockchain.ledger import Blockchain
from pipelines.mobcf_addlm import fit_predict_mobcf
from utils.research_figures import build_paper_figure_bundle

def run_experiment():
    print("=== Paper Replication: MOBCF-ADDLM Results Generation ===")
    
    # 1. Load Data (set MOBCF_DATA to bot_iot_paper_2056.csv for paper-scale ~2056 rows)
    subset_file = os.environ.get(
        "MOBCF_DATA", r"c:\Users\HP\Desktop\infosec\data\archive\bot_iot_subset.csv"
    )
    if not os.path.exists(subset_file):
        print("Data subset not found. Please run audit_data.py first.")
        return
        
    df = pd.read_csv(subset_file)
    features = [
        'pkts', 'bytes', 'state_number', 'dur', 'mean', 'stddev', 'sum', 'min', 'max', 
        'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'srate', 'drate', 
        'TnBPSrcIP', 'TnBPDstIP', 'TnP_PSrcIP', 'TnP_PDstIP', 'TnP_PerProto', 
        'TnP_Per_Dport', 'AR_P_Proto_P_SrcIP', 'AR_P_Proto_P_DstIP', 'N_IN_Conn_P_DstIP'
    ]
    X_raw = df[features].values
    le = LabelEncoder()
    y = le.fit_transform(df['category'])
    num_classes = len(le.classes_)
    
    # GLOBAL SPLIT TO PREVENT DATA LEAKAGE
    print("\n[0/5] Performing Global Train/Test Split...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale only on training data
    X_train_scaled, c_min, c_max = min_max_scaling(X_train_raw)
    X_test_scaled = transform_min_max(X_test_raw, c_min, c_max)
    
    print(f"Train set: {X_train_scaled.shape[0]} samples. Test set: {X_test_scaled.shape[0]} samples.")
    print(f"Data file: {subset_file}")

    # 2–4. AO + RPO + DBN (pre-train + fine-tune); val curves use train holdout only, not test
    print("\nPhase 1–3: MOBCF-ADDLM (AO, RPO, DBN with RBM pre-training)...")
    start_time = time.time()
    y_pred, y_prob, best_mask, best_h, best_lr, history, final_dbn, X_test_reduced = fit_predict_mobcf(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
    )
    proc_time_mobcf = time.time() - start_time
    selected_names = [features[i] for i in range(len(features)) if best_mask[i] == 1]
    print(f"Selected {len(selected_names)} features. RPO: hidden={best_h}, lr={best_lr:.4f}")

    X_train_reduced = X_train_scaled[:, best_mask == 1]
    y_true = y_test
    
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    print(
        f"\nMOBCF-ADDLM test metrics: Accuracy={acc*100:.2f}% Precision={prec*100:.2f}% "
        f"Recall={rec*100:.2f}% F1={f1*100:.2f}% MCC={mcc:.4f}"
    )

    stats_bundle = paper_stats_bundle(
        y_true,
        y_pred,
        le.classes_,
        "MOBCF-ADDLM",
        extra={
            "data_file": subset_file,
            "train_n": int(X_train_scaled.shape[0]),
            "test_n": int(X_test_scaled.shape[0]),
            "selected_feature_count": int(np.sum(best_mask)),
            "selected_features": selected_names,
            "rpo_hidden_units": int(best_h),
            "rpo_learning_rate": float(best_lr),
            "training_processing_time_s": round(float(proc_time_mobcf), 4),
        },
    )
    print_paper_table_console(stats_bundle, "Base paper — Table 4 style (per-class + weighted average)")

    # Per-class metrics for Fig 12
    prec_class, rec_class, f1_class, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(num_classes), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    row_sums = cm.sum(axis=1)
    acc_class = np.divide(cm.diagonal(), row_sums, out=np.zeros_like(row_sums, dtype=float), where=row_sums > 0)
    
    # Baseline Comparison Models
    print("\n[Phase 3b] Training Baseline Models for Comparison...")
    baselines = {
        'RF': RandomForestClassifier(n_estimators=20, max_depth=10, random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    baseline_metrics = {'Model': [], 'Accuracy': [], 'Precision': [], 'Recall': [], 'F1-Score': []}
    baseline_metrics['Model'].append('MOBCF-ADDLM')
    baseline_metrics['Accuracy'].append(acc)
    baseline_metrics['Precision'].append(prec)
    baseline_metrics['Recall'].append(rec)
    baseline_metrics['F1-Score'].append(f1)
    
    time_metrics = {'Model': ['MOBCF-ADDLM'], 'Processing Time (s)': [proc_time_mobcf]}
    
    tr_len_base = min(5000, len(X_train_reduced))
    for name, model in baselines.items():
        st = time.time()
        model.fit(X_train_reduced[:tr_len_base], y_train[:tr_len_base])
        b_pred = model.predict(X_test_reduced)
        pt = time.time() - st
        
        b_acc = accuracy_score(y_test, b_pred)
        b_prec, b_rec, b_f1, _ = precision_recall_fscore_support(y_test, b_pred, average='weighted', zero_division=0)
        
        baseline_metrics['Model'].append(name)
        baseline_metrics['Accuracy'].append(b_acc)
        baseline_metrics['Precision'].append(b_prec)
        baseline_metrics['Recall'].append(b_rec)
        baseline_metrics['F1-Score'].append(b_f1)
        time_metrics['Model'].append(name)
        time_metrics['Processing Time (s)'].append(pt)

    # Table 5–style: MOBCF + RF/SVM/KNN (pct for readability)
    comp_rows = []
    for i, name in enumerate(baseline_metrics["Model"]):
        comp_rows.append(
            {
                "Model": name,
                "Accuracy_pct": round(100.0 * float(baseline_metrics["Accuracy"][i]), 2),
                "Precision_pct": round(100.0 * float(baseline_metrics["Precision"][i]), 2),
                "Recall_pct": round(100.0 * float(baseline_metrics["Recall"][i]), 2),
                "Fscore_pct": round(100.0 * float(baseline_metrics["F1-Score"][i]), 2),
            }
        )
    stats_bundle["extra"]["comparative_models_table5_style"] = comp_rows
    stats_bundle["extra"]["processing_time_table6_style_s"] = {
        time_metrics["Model"][i]: round(float(time_metrics["Processing Time (s)"][i]), 4)
        for i in range(len(time_metrics["Model"]))
    }

    os.makedirs("results", exist_ok=True)
    save_paper_stats(
        stats_bundle,
        os.path.join("results", "base_paper_stats.json"),
        os.path.join("results", "base_table_multiclass.csv"),
    )

    # 5. Visualizations
    print("\nGenerating Paper Visualizations (Fig 11 to Fig 16)...")
    os.makedirs("results", exist_ok=True)
    
    y_test_bin = label_binarize(y_test, classes=range(num_classes))
    
    # Fig. 11: Confusion Matrix, PR Curve, ROC Curve
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 11a/b: Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_, ax=axes[0])
    axes[0].set_title('BoT-IoT Multiclass Confusion Matrix')
    axes[0].set_ylabel('Actual')
    axes[0].set_xlabel('Predicted')
    
    # 11c: PR Curve
    for i in range(num_classes):
        if num_classes == 2:
            p, r, _ = precision_recall_curve(y_true, y_prob)
            axes[1].plot(r, p, lw=2, label=f'PR curve')
            break
        else:
            p, r, _ = precision_recall_curve(y_test_bin[:, i], y_prob[:, i])
            axes[1].plot(r, p, lw=2, label=f'{le.classes_[i]}')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall (PR) Curve')
    axes[1].legend(loc="lower left")
    
    # 11d: ROC Curve
    for i in range(num_classes):
        if num_classes == 2:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            axes[2].plot(fpr, tpr, lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
            break
        else:
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            axes[2].plot(fpr, tpr, lw=2, label=f'{le.classes_[i]} (AUC = {roc_auc:.2f})')
    axes[2].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[2].set_xlim([0.0, 1.0])
    axes[2].set_ylim([0.0, 1.05])
    axes[2].set_xlabel('False Positive Rate')
    axes[2].set_ylabel('True Positive Rate')
    axes[2].set_title('Receiver Operating Characteristic (ROC)')
    axes[2].legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig('results/Fig11_CM_PR_ROC.png')
    plt.close()
    
    # Fig. 12: Average of MOBCF-ADDLM model on BoT-IoT Multiclass dataset
    df_class_metrics = pd.DataFrame({
        'Class': le.classes_,
        'Accuracy': acc_class,
        'Precision': prec_class,
        'Recall': rec_class,
        'F-Score': f1_class
    })
    df_class_melted = df_class_metrics.melt(id_vars='Class', var_name='Metric', value_name='Score')
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Class', y='Score', hue='Metric', data=df_class_melted, palette='viridis')
    plt.title('Average of MOBCF-ADDLM model on BoT-IoT Multiclass dataset')
    plt.ylim(0.0, 1.1)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('results/Fig12_Class_Metrics.png')
    plt.close()
    
    # Fig. 13: Accuracy curve
    plt.figure(figsize=(8, 5))
    plt.plot(history['train_acc'], label='TRAN Acc', color='green', marker='o')
    plt.plot(history['val_acc'], label='VALN Acc', color='orange', marker='s')
    plt.title('Accuracy curve of MOBCF-ADDLM model')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('results/Fig13_Accuracy_Curve.png')
    plt.close()
    
    # Fig. 14: Loss graph
    plt.figure(figsize=(8, 5))
    plt.plot(history['train_loss'], label='TRANLOS', color='blue', marker='o')
    plt.plot(history['val_loss'], label='VALNLOS', color='red', marker='s')
    plt.title('Loss graph of MOBCF-ADDLM model')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('results/Fig14_Loss_Graph.png')
    plt.close()
    
    # Fig. 15: Comparative results
    df_metrics = pd.DataFrame(baseline_metrics)
    df_melted = df_metrics.melt(id_vars='Model', var_name='Metric', value_name='Score')
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Metric', y='Score', hue='Model', data=df_melted, palette='Set1')
    plt.title('Comparative results of MOBCF-ADDLM technique with existing approaches')
    plt.ylim(0.7, 1.05)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('results/Fig15_Comparative_Results.png')
    plt.close()
    
    # Fig. 16: PT outcome
    df_time = pd.DataFrame(time_metrics)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df_time, x='Model', y='Processing Time (s)', hue='Model', palette='pastel', legend=False)
    plt.title('PT outcome of MOBCF-ADDLM methodology with existing models')
    plt.ylabel('Processing Time (seconds)')
    plt.tight_layout()
    plt.savefig('results/Fig16_PT_Outcome.png')
    plt.close()

    # Blockchain Log
    ledger = Blockchain()
    ledger.add_block({"experiment": "Paper Replication", "accuracy": float(acc), "mcc": float(mcc)})
    with open("results/final_ledger.json", "w") as f:
        import json
        json.dump(ledger.get_chain_data(), f, indent=4)

    build_paper_figure_bundle(
        variant="MOBCF_ADDLM",
        out_root=Path("paper_figures") / "MOBCF_ADDLM",
        class_names=list(le.classes_),
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        epoch_history=dict(history),
        fl_round_history=None,
        headline_acc=float(acc),
        headline_prec=float(prec),
        headline_rec=float(rec),
        headline_f1=float(f1),
    )
        
    print(
        "\nResults and all paper graphs in 'results/' and 'paper_figures/MOBCF_ADDLM/' (PNG+SVG). "
        "Paper-style tables: results/base_paper_stats.json, results/base_table_multiclass.csv"
    )

if __name__ == "__main__":
    run_experiment()
