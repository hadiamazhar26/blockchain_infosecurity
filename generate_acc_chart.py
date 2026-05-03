import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from collections import Counter
from imblearn.over_sampling import SMOTE, RandomOverSampler
import os
import torch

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

# 2. Split, Scale & SMOTE
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw)

X_train_scaled, c_min, c_max = min_max_scaling(X_train_raw)

class_counts = Counter(y_train_raw)
target_counts = {c: max(6, count) for c, count in class_counts.items()}
ros = RandomOverSampler(sampling_strategy=target_counts, random_state=42)
X_ros, y_ros = ros.fit_resample(X_train_scaled, y_train_raw)

smote = SMOTE(k_neighbors=5, random_state=42)
X_smote, y_smote = smote.fit_resample(X_ros, y_ros)

X_tr, X_val, y_tr, y_val = train_test_split(X_smote, y_smote, test_size=0.2, random_state=42)

# 3. GA Feature Selection
print("Running Filter + GA...")
selector = FilterGAFeatureSelector(n_pop=5, max_iter=3)
X_tr_reduced = selector.fit_transform(X_tr, y_tr)
X_val_reduced = selector.transform(X_val)

# 4. Train CNN-LSTM to get history
print("Training CNN-LSTM to record accuracy history...")
num_classes = len(le.classes_)
input_dim = X_tr_reduced.shape[1]

model = CNN_LSTM_Classifier(input_dim=input_dim, num_classes=num_classes, lr=0.01, epochs=15, batch_size=64)

tr_len = min(10000, len(X_tr_reduced))
val_len = min(2000, len(X_val_reduced))
history = model.fit(X_tr_reduced[:tr_len], y_tr[:tr_len], X_val_reduced[:val_len], y_val[:val_len])

# 5. Plot the Line Graph (Accuracy)
epochs = range(1, len(history['train_acc']) + 1)

# Convert from proportions to percentages
train_acc_pct = [acc * 100 for acc in history['train_acc']]
val_acc_pct = [acc * 100 for acc in history['val_acc']]

plt.figure(figsize=(10, 6))
plt.plot(epochs, train_acc_pct, 'b-', label='Training Accuracy', linewidth=2, marker='o')
plt.plot(epochs, val_acc_pct, 'r--', label='Validation Accuracy', linewidth=2, marker='s')

plt.title('Model accuracy over training epochs', fontsize=14, pad=15)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.7)

# Set reasonable limits for accuracy (typically starts a bit lower and converges to ~99%)
min_y = max(80, min(min(train_acc_pct), min(val_acc_pct)) - 2)
plt.ylim(min_y, 101)

# Make X-axis show integer epochs only
plt.xticks(epochs)

plt.tight_layout()

# Save
os.makedirs('results_proposed', exist_ok=True)
save_path = r'results_proposed\Accuracy_Graph.png'
plt.savefig(save_path, dpi=300)
print(f"Chart saved to {save_path}")
