import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from collections import Counter
from imblearn.over_sampling import SMOTE, RandomOverSampler
import os
from sklearn.metrics import confusion_matrix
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

# 4. Train CNN-LSTM
print("Training Proposed CNN-LSTM to generate Confusion Matrix...")
num_classes = len(le.classes_)
input_dim = X_train_reduced.shape[1]

# Centralized training subset for fast confusion matrix generation
model = CNN_LSTM_Classifier(input_dim=input_dim, num_classes=num_classes, lr=0.01, epochs=5, batch_size=64)

tr_len = min(10000, len(X_train_reduced))
model.fit(X_train_reduced[:tr_len], y_smote[:tr_len])

# 5. Predict on Test Set
y_pred = model.predict(X_test_reduced)

# 6. Generate Confusion Matrix
cm = confusion_matrix(y_test_raw, y_pred, labels=range(num_classes))

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.title('Confusion Matrix of Proposed HADL-BC-IDS Framework', fontsize=14, pad=15)
plt.ylabel('Actual Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()

# Save
os.makedirs('results_proposed', exist_ok=True)
save_path = r'results_proposed\Confusion_Matrix.png'
plt.savefig(save_path, dpi=300)
print(f"Chart saved to {save_path}")
