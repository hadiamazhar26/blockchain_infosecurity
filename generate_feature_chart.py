import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from collections import Counter
from imblearn.over_sampling import SMOTE, RandomOverSampler
import os
import time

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

# Import our custom logic
from utils.scaler import min_max_scaling
from optimizers.ga_feature_selection import FilterGAFeatureSelector

# 2. Scale & SMOTE
X_scaled, _, _ = min_max_scaling(X_raw)
class_counts = Counter(y_raw)
target_counts = {c: max(6, count) for c, count in class_counts.items()}
ros = RandomOverSampler(sampling_strategy=target_counts, random_state=42)
X_ros, y_ros = ros.fit_resample(X_scaled, y_raw)

smote = SMOTE(k_neighbors=5, random_state=42)
X_smote, y_smote = smote.fit_resample(X_ros, y_ros)

# 3. Run GA to get the mask
print("Running Filter + GA...")
selector = FilterGAFeatureSelector(n_pop=5, max_iter=3)
X_reduced = selector.fit_transform(X_smote, y_smote)
mask = selector.get_support()

# Get selected feature names
selected_features = [features[i] for i in range(len(features)) if mask[i] == 1]
print("Selected features:", selected_features)

# 4. Train an RF on selected features to get their relative 'importance scores'
clf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
clf.fit(X_reduced, y_smote)
importances = clf.feature_importances_

# 5. Plot the bar chart
df_plot = pd.DataFrame({
    'Feature': selected_features,
    'Importance Score': importances
})
# Sort by importance
df_plot = df_plot.sort_values(by='Importance Score', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance Score', y='Feature', data=df_plot, palette='mako')

plt.title('Selected features using Genetic Algorithm optimization', fontsize=14, pad=15)
plt.xlabel('Relative Importance Score', fontsize=12)
plt.ylabel('Selected Features', fontsize=12)

plt.tight_layout()

# Save
os.makedirs('results_proposed', exist_ok=True)
save_path = r'results_proposed\Feature_Importance.png'
plt.savefig(save_path, dpi=300)
print(f"Chart saved to {save_path}")
