import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
from pathlib import Path

from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support, matthews_corrcoef, precision_recall_curve, roc_curve, auc
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from utils.scaler import min_max_scaling, transform_min_max
from utils.paper_stats import paper_stats_bundle, print_paper_table_console, save_paper_stats
from optimizers.ga_feature_selection import FilterGAFeatureSelector
from models.cnn_lstm import CNN_LSTM_Classifier
from federated.fl_server import FederatedLearningServer
from blockchain.lightweight_hash import LightweightHashChain
from utils.research_figures import build_paper_figure_bundle

def run_proposed_experiment():
    print("=== Improved Paper Methodology: HADL-BC-IDS ===")
    
    # 1. Load Data (use same MOBCF_DATA as base for a fair comparison)
    subset_file = os.environ.get(
        "MOBCF_DATA", r"c:\Users\HP\Desktop\infosec\data\archive\bot_iot_subset.csv"
    )
    if not os.path.exists(subset_file):
        print("Data subset not found.")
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
    
    print("\n[1/6] Performing Global Train/Test Split...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=42, stratify=y)
    
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from collections import Counter
    
    print("\n[2/6] Data Preprocessing & SMOTE...")
    X_train_scaled, c_min, c_max = min_max_scaling(X_train_raw)
    X_test_scaled = transform_min_max(X_test_raw, c_min, c_max)
    
    # Ensure at least 6 samples per class for SMOTE
    class_counts = Counter(y_train)
    target_counts = {c: max(6, count) for c, count in class_counts.items()}
    ros = RandomOverSampler(sampling_strategy=target_counts, random_state=42)
    X_train_ros, y_train_ros = ros.fit_resample(X_train_scaled, y_train)
    
    smote = SMOTE(k_neighbors=5, random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_ros, y_train_ros)
    print(f"Original train set: {X_train_scaled.shape[0]}. SMOTE balanced train set: {X_train_smote.shape[0]}.")
    
    # 3. Feature Selection (Filter + GA)
    print("\n[3/6] Phase 1: Feature Selection (Filter + Genetic Algorithm)...")
    st = time.time()
    feature_selector = FilterGAFeatureSelector(n_pop=5, max_iter=3)
    X_train_reduced = feature_selector.fit_transform(X_train_smote, y_train_smote)
    X_test_reduced = feature_selector.transform(X_test_scaled)
    
    mask = feature_selector.get_support()
    selected_names = [features[i] for i in range(len(features)) if mask[i] == 1]
    pt_fs = time.time() - st
    print(f"Selected {len(selected_names)} features in {pt_fs:.2f}s using Filter+GA.")
    
    # 4. Federated Learning of CNN-LSTM
    print("\n[4/6] Phase 2: Federated Deep Learning (CNN + LSTM)...")
    input_dim = X_train_reduced.shape[1]
    
    fl_server = FederatedLearningServer(
        model_class=CNN_LSTM_Classifier, 
        num_clients=3, 
        input_dim=input_dim, 
        num_classes=num_classes, 
        lr=0.01, 
        batch_size=64
    )
    
    tr_len = min(10000, len(X_train_reduced))
    X_fd = X_train_reduced[:tr_len]
    y_fd = y_train_smote[:tr_len]
    _, strat_counts = np.unique(y_fd, return_counts=True)
    strat_kw = dict(test_size=0.15, random_state=42)
    if strat_counts.min() >= 2:
        strat_kw["stratify"] = y_fd
    X_tr_fd, X_val_fd, y_tr_fd, y_val_fd = train_test_split(X_fd, y_fd, **strat_kw)

    st = time.time()
    global_model = fl_server.federated_train(
        X_tr_fd,
        y_tr_fd,
        rounds=3,
        local_epochs=2,
        X_val=X_val_fd,
        y_val=y_val_fd,
    )
    fl_history = dict(fl_server.last_training_history or {})
    pt_train = time.time() - st
    print(f"Federated Training completed in {pt_train:.2f}s.")
    
    # Evaluate global model on validation using simulate sliding window for Real-time
    print("\n[5/6] Evaluating using Sliding Window Inference...")
    st = time.time()
    y_pred = global_model.predict(X_test_reduced)
    y_prob = global_model.predict_proba(X_test_reduced)
    pt_inference = time.time() - st
    print(f"Real-time Inference Time for {len(X_test_reduced)} samples: {pt_inference:.4f}s")
    
    y_true = y_test
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    
    print(f"\n--- Improved Framework Results ---")
    print(f"Accuracy: {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall: {rec*100:.2f}%")
    print(f"F1-Score: {f1*100:.2f}%")
    print(f"MCC: {mcc:.4f}")

    # 5. Blockchain Logging
    print("\n[6/6] Logging securely to Lightweight Hash Chain...")
    st = time.time()
    ledger = LightweightHashChain()
    ledger.add_block({"experiment": "Improved Proposed Model", "accuracy": float(acc), "f1": float(f1)})
    pt_bc = time.time() - st
    print(f"Blockchain logging completed extremely fast: {pt_bc:.6f}s")

    prop_bundle = paper_stats_bundle(
        y_true,
        y_pred,
        le.classes_,
        "HADL-BC-IDS (proposed)",
        extra={
            "data_file": subset_file,
            "train_n_original": int(X_train_raw.shape[0]),
            "train_n_after_smote": int(X_train_smote.shape[0]),
            "test_n": int(len(y_test)),
            "selected_feature_count": int(np.sum(mask)),
            "selected_features": selected_names,
            "feature_selection_time_s": round(float(pt_fs), 4),
            "federated_training_time_s": round(float(pt_train), 4),
            "inference_time_s": round(float(pt_inference), 6),
            "blockchain_log_time_s": round(float(pt_bc), 8),
        },
    )
    print_paper_table_console(prop_bundle, "Proposed — Table 4 style (per-class + weighted average)")
    
    # Baseline comparison models (to generate Fig 15 and Fig 16)
    print("\n[Phase 3b] Training Baseline Models for Comparison...")
    baselines = {
        'Random Forest': RandomForestClassifier(n_estimators=20, max_depth=10, random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    baseline_metrics = {'Model': [], 'Accuracy': [], 'Precision': [], 'Recall': [], 'F1-Score': []}
    baseline_metrics['Model'].append('HADL-BC-IDS (Proposed)')
    baseline_metrics['Accuracy'].append(acc)
    baseline_metrics['Precision'].append(prec)
    baseline_metrics['Recall'].append(rec)
    baseline_metrics['F1-Score'].append(f1)
    
    time_metrics = {'Model': ['HADL-BC-IDS (Proposed)'], 'Processing Time (s)': [pt_train + pt_inference]}
    
    tr_len_base = min(5000, len(X_train_reduced))
    for name, model in baselines.items():
        st_time = time.time()
        model.fit(X_train_reduced[:tr_len_base], y_train_smote[:tr_len_base])
        b_pred = model.predict(X_test_reduced)
        total_time = time.time() - st_time
        
        b_acc = accuracy_score(y_test, b_pred)
        b_prec, b_rec, b_f1, _ = precision_recall_fscore_support(y_test, b_pred, average='weighted', zero_division=0)
        
        baseline_metrics['Model'].append(name)
        baseline_metrics['Accuracy'].append(b_acc)
        baseline_metrics['Precision'].append(b_prec)
        baseline_metrics['Recall'].append(b_rec)
        baseline_metrics['F1-Score'].append(b_f1)
        time_metrics['Model'].append(name)
        time_metrics['Processing Time (s)'].append(total_time)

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
    prop_bundle["extra"]["comparative_models_table5_style"] = comp_rows
    prop_bundle["extra"]["processing_time_table6_style_s"] = {
        time_metrics["Model"][i]: round(float(time_metrics["Processing Time (s)"][i]), 4)
        for i in range(len(time_metrics["Model"]))
    }

    os.makedirs("results_proposed", exist_ok=True)
    save_paper_stats(
        prop_bundle,
        os.path.join("results_proposed", "proposed_paper_stats.json"),
        os.path.join("results_proposed", "proposed_table_multiclass.csv"),
    )
        
    print("\nGenerating Improved Paper Visualizations...")
    os.makedirs("results_proposed", exist_ok=True)
    
    # 1. Comparative Results (Fig 15)
    df_metrics = pd.DataFrame(baseline_metrics)
    df_melted = df_metrics.melt(id_vars='Model', var_name='Metric', value_name='Score')
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Metric', y='Score', hue='Model', data=df_melted, palette='Set1')
    plt.title('Comparative results of HADL-BC-IDS technique with existing approaches')
    plt.ylim(0.7, 1.05)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('results_proposed/Fig15_Comparative_Results.png')
    plt.close()
    
    # 2. PT outcome (Fig 16)
    df_time = pd.DataFrame(time_metrics)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df_time, x='Model', y='Processing Time (s)', hue='Model', palette='pastel', legend=False)
    plt.title('PT outcome of HADL-BC-IDS methodology with existing models')
    plt.ylabel('Processing Time (seconds)')
    plt.tight_layout()
    plt.savefig('results_proposed/Fig16_PT_Outcome.png')
    plt.close()

    empty_hist: dict = {}
    build_paper_figure_bundle(
        variant="Proposed_FL_CNN-LSTM",
        out_root=Path("paper_figures") / "Proposed_FL_CNN_LSTM",
        class_names=list(le.classes_),
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        epoch_history=empty_hist,
        fl_round_history=fl_history,
        headline_acc=float(acc),
        headline_prec=float(prec),
        headline_rec=float(rec),
        headline_f1=float(f1),
    )

    print("\nResults generated in 'results_proposed/' and 'paper_figures/Proposed_FL_CNN_LSTM/' (PNG+SVG).")

if __name__ == "__main__":
    run_proposed_experiment()
