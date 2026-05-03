import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from collections import Counter
from imblearn.over_sampling import SMOTE, RandomOverSampler
import os
from sklearn.metrics import accuracy_score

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
y_raw = le.fit_transform(df['category'])

# Import custom logic
from utils.scaler import min_max_scaling, transform_min_max
from optimizers.ga_feature_selection import FilterGAFeatureSelector
from models.cnn_lstm import CNN_LSTM_Classifier
from federated.fl_server import FederatedLearningServer

# 2. Split, Scale & SMOTE
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw)

X_train_scaled, c_min, c_max = min_max_scaling(X_train_raw)
X_test_scaled = transform_min_max(X_test_raw, c_min, c_max)

class_counts = Counter(y_train_raw)
target_counts = {c: max(6, count) for c, count in class_counts.items()}
ros = RandomOverSampler(sampling_strategy=target_counts, random_state=42)
X_ros, y_ros = ros.fit_resample(X_train_scaled, y_train_raw)

smote = SMOTE(k_neighbors=5, random_state=42)
X_smote, y_smote = smote.fit_resample(X_ros, y_ros)

# 3. GA Feature Selection
print("Running Filter + GA...")
selector = FilterGAFeatureSelector(n_pop=5, max_iter=3)
X_train_reduced = selector.fit_transform(X_smote, y_smote)
X_test_reduced = selector.transform(X_test_scaled)

# 4. Federated Training with Manual Round Tracking
print("Running Federated Learning to track round convergence...")
num_classes = len(le.classes_)
input_dim = X_train_reduced.shape[1]

fl_server = FederatedLearningServer(
    model_class=CNN_LSTM_Classifier, 
    num_clients=3, 
    input_dim=input_dim, 
    num_classes=num_classes, 
    lr=0.01, 
    batch_size=64
)

# Use subset for speed
tr_len = min(10000, len(X_train_reduced))
X_train_sub = X_train_reduced[:tr_len]
y_train_sub = y_smote[:tr_len]

client_data = fl_server._split_data(X_train_sub, y_train_sub)
global_weights = fl_server.global_model.get_weights()

round_accuracies = []
rounds = 3

for r in range(rounds):
    print(f"--- Manual Federated Round {r+1}/{rounds} ---")
    local_weights = []
    
    for client_idx in range(fl_server.num_clients):
        client_model = fl_server.model_class(input_dim=fl_server.input_dim, num_classes=fl_server.num_classes, **fl_server.model_kwargs)
        client_model.set_weights(global_weights)
        
        X_local, y_local = client_data[client_idx]
        client_model.epochs = 2 # 2 local epochs
        client_model.fit(X_local, y_local)
        
        local_weights.append(client_model.get_weights())
    
    # FedAvg
    global_weights = fl_server._aggregate_weights(local_weights)
    fl_server.global_model.set_weights(global_weights)
    
    # Evaluate Global Model
    y_pred = fl_server.global_model.predict(X_test_reduced)
    acc = accuracy_score(y_test_raw, y_pred)
    round_accuracies.append(acc * 100) # percentage
    print(f"Round {r+1} Global Accuracy: {acc*100:.2f}%")

# 5. Plot the Bar Chart
rounds_labels = [f"Round {i+1}" for i in range(rounds)]

plt.figure(figsize=(8, 6))
# Using a bar chart as requested (good for distinct rounds)
ax = sns.barplot(x=rounds_labels, y=round_accuracies, palette='Set2')

# Add values on top of bars
for p in ax.patches:
    height = p.get_height()
    ax.annotate(f'{height:.2f}%', 
                (p.get_x() + p.get_width() / 2., height), 
                ha='center', va='bottom', 
                fontsize=11, color='black', xytext=(0, 5), 
                textcoords='offset points')

plt.title('Federated learning convergence across communication rounds', fontsize=14, pad=15)
plt.xlabel('Communication Rounds', fontsize=12)
plt.ylabel('Global Model Accuracy (%)', fontsize=12)

# Set y-axis limits to clearly show the difference (it will likely jump from ~80% to ~99%)
min_acc = min(round_accuracies)
plt.ylim(max(0, min_acc - 5), 101) 

plt.tight_layout()

# Save
os.makedirs('results_proposed', exist_ok=True)
save_path = r'results_proposed\Federated_Convergence.png'
plt.savefig(save_path, dpi=300)
print(f"Chart saved to {save_path}")
