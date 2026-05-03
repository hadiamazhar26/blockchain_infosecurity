import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE, RandomOverSampler
from collections import Counter

# Base Components
from utils.scaler import min_max_scaling, transform_min_max
from blockchain.ledger import Blockchain
from pipelines.mobcf_addlm import fit_predict_mobcf

# Proposed Components
from optimizers.ga_feature_selection import FilterGAFeatureSelector
from models.cnn_lstm import CNN_LSTM_Classifier
from federated.fl_server import FederatedLearningServer
from blockchain.lightweight_hash import LightweightHashChain

def run_comparison():
    print("=== Direct Comparison: Base Paper vs Proposed Methodology ===")
    
    # 1. Load Data
    subset_file = r"c:\Users\HP\Desktop\infosec\data\archive\bot_iot_subset.csv"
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
    
    print("\n[1/4] Preparing Data...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=42, stratify=y)
    
    X_train_scaled, c_min, c_max = min_max_scaling(X_train_raw)
    X_test_scaled = transform_min_max(X_test_raw, c_min, c_max)
    
    class_counts = Counter(y_train)
    target_counts = {c: max(6, count) for c, count in class_counts.items()}
    ros = RandomOverSampler(sampling_strategy=target_counts, random_state=42)
    X_train_ros, y_train_ros = ros.fit_resample(X_train_scaled, y_train)
    
    smote = SMOTE(k_neighbors=5, random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_ros, y_train_ros)
    
    metrics = {
        'Framework': [],
        'Accuracy (%)': [],
        'F1-Score (%)': [],
        'Total Training Time (s)': [],
        'Blockchain Logging Time (s)': []
    }
    
    # ==========================================
    # RUN 1: BASE PAPER (MOBCF-ADDLM: AO + RPO + DBN pre-train, no SMOTE)
    # ==========================================
    print("\n[2/4] Running Base Paper Methodology...")
    st_base = time.time()
    y_pred_base, _, _, _, _, _, _, _ = fit_predict_mobcf(
        X_train_scaled, X_test_scaled, y_train, y_test
    )
    pt_total_base = time.time() - st_base
    
    acc_base = accuracy_score(y_test, y_pred_base)
    _, _, f1_base, _ = precision_recall_fscore_support(y_test, y_pred_base, average='weighted', zero_division=0)
    
    # Blockchain Logging
    st_bc_base = time.time()
    base_ledger = Blockchain()
    base_ledger.add_block({"experiment": "Base", "accuracy": acc_base})
    pt_bc_base = time.time() - st_bc_base
    
    metrics['Framework'].append('Base (DBN+AO+RPO)')
    metrics['Accuracy (%)'].append(acc_base * 100)
    metrics['F1-Score (%)'].append(f1_base * 100)
    metrics['Total Training Time (s)'].append(pt_total_base)
    metrics['Blockchain Logging Time (s)'].append(pt_bc_base)

    # ==========================================
    # RUN 2: PROPOSED METHOD (CNN-LSTM + FL + GA + Hash Chain)
    # ==========================================
    print("\n[3/4] Running Proposed Methodology...")
    
    st_prop = time.time()
    feature_selector = FilterGAFeatureSelector(n_pop=5, max_iter=3)
    X_train_prop = feature_selector.fit_transform(X_train_smote, y_train_smote)
    X_test_prop = feature_selector.transform(X_test_scaled)
    
    fl_server = FederatedLearningServer(
        model_class=CNN_LSTM_Classifier, 
        num_clients=3, 
        input_dim=X_train_prop.shape[1], 
        num_classes=num_classes, 
        lr=0.01, 
        batch_size=64
    )
    
    tr_len_prop = min(10000, len(X_train_prop))
    global_model = fl_server.federated_train(X_train_prop[:tr_len_prop], y_train_smote[:tr_len_prop], rounds=3, local_epochs=2)
    y_pred_prop = global_model.predict(X_test_prop)
    pt_total_prop = time.time() - st_prop
    
    acc_prop = accuracy_score(y_test, y_pred_prop)
    _, _, f1_prop, _ = precision_recall_fscore_support(y_test, y_pred_prop, average='weighted', zero_division=0)
    
    # Blockchain Logging
    st_bc_prop = time.time()
    prop_ledger = LightweightHashChain()
    prop_ledger.add_block({"experiment": "Proposed", "accuracy": acc_prop})
    pt_bc_prop = time.time() - st_bc_prop
    
    metrics['Framework'].append('Proposed (CNN-LSTM+FL)')
    metrics['Accuracy (%)'].append(acc_prop * 100)
    metrics['F1-Score (%)'].append(f1_prop * 100)
    metrics['Total Training Time (s)'].append(pt_total_prop)
    metrics['Blockchain Logging Time (s)'].append(pt_bc_prop)
    
    # ==========================================
    # GENERATE COMPARISON GRAPHS
    # ==========================================
    print("\n[4/4] Generating Direct Comparison Graphs...")
    os.makedirs("results_comparison", exist_ok=True)
    df_metrics = pd.DataFrame(metrics)
    
    # Graph 1: Accuracy & F1
    df_acc = df_metrics[['Framework', 'Accuracy (%)', 'F1-Score (%)']].melt(id_vars='Framework', var_name='Metric', value_name='Score')
    plt.figure(figsize=(8, 6))
    sns.barplot(x='Metric', y='Score', hue='Framework', data=df_acc, palette='viridis')
    plt.title('Performance Comparison: Base vs Proposed')
    plt.ylim(90, 101)
    plt.tight_layout()
    plt.savefig('results_comparison/1_Performance.png')
    plt.close()
    
    # Graph 2: Processing Time
    df_time = df_metrics[['Framework', 'Total Training Time (s)']].melt(
        id_vars='Framework', var_name='Metric', value_name='Time (seconds)'
    )
    plt.figure(figsize=(8, 6))
    sns.barplot(x='Metric', y='Time (seconds)', hue='Framework', data=df_time, palette='magma')
    plt.title('Training time: Base vs Proposed')
    plt.tight_layout()
    plt.savefig('results_comparison/2_Efficiency.png')
    plt.close()
    
    # Graph 3: Blockchain Latency
    plt.figure(figsize=(6, 5))
    sns.barplot(
        data=df_metrics,
        x='Framework',
        y='Blockchain Logging Time (s)',
        hue='Framework',
        palette='coolwarm',
        legend=False,
    )
    plt.title('Blockchain Latency Comparison')
    if df_metrics['Blockchain Logging Time (s)'].gt(1e-12).any():
        plt.yscale('log')
        plt.ylabel('Logging Time (seconds) - Log Scale')
    else:
        plt.ylabel('Logging Time (seconds)')
    plt.tight_layout()
    plt.savefig('results_comparison/3_Blockchain_Latency.png')
    plt.close()
    
    print("\nComparison Complete! See 'results_comparison/' folder.")
    print(df_metrics.to_string(index=False))

if __name__ == "__main__":
    run_comparison()
