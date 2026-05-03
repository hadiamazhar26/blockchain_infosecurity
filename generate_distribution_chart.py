import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import os

# 1. Load Data
subset_file = r"c:\Users\HP\Desktop\infosec\data\archive\bot_iot_subset.csv"
df = pd.read_csv(subset_file)

# 2. Get Before counts
y_raw = df['category'].values
before_counts_raw = Counter(y_raw)
# Ensure consistent ordering
classes = sorted(list(before_counts_raw.keys()))
before_counts = [before_counts_raw[c] for c in classes]

# 3. Apply SMOTE Logic
# SMOTE requires numeric input for X, so we'll just create dummy data of the right size
import numpy as np
X_dummy = np.random.rand(len(y_raw), 10) 

# First RandomOverSampler to ensure minimum samples
target_counts = {c: max(6, count) for c, count in before_counts_raw.items()}
ros = RandomOverSampler(sampling_strategy=target_counts, random_state=42)
X_ros, y_ros = ros.fit_resample(X_dummy, y_raw)

# Then SMOTE
smote = SMOTE(k_neighbors=5, random_state=42)
X_smote, y_smote = smote.fit_resample(X_ros, y_ros)

after_counts_raw = Counter(y_smote)
after_counts = [after_counts_raw[c] for c in classes]

# 4. Prepare data for plotting
plot_data = []
for c, count in zip(classes, before_counts):
    plot_data.append({'Category': c, 'Count': count, 'State': 'Before SMOTE'})
for c, count in zip(classes, after_counts):
    plot_data.append({'Category': c, 'Count': count, 'State': 'After SMOTE'})
    
df_plot = pd.DataFrame(plot_data)

# 5. Plot
plt.figure(figsize=(10, 6))
# Using a logarithmic scale might be useful since 'Normal' and 'Theft' are very low
# but the user asked for a bar chart. Let's do side-by-side
ax = sns.barplot(x='Category', y='Count', hue='State', data=df_plot, palette='viridis')

# Adding numerical labels on top of the bars
for p in ax.patches:
    height = p.get_height()
    if height > 0: # only label if height is > 0 to avoid labeling empty bars
        ax.annotate(f'{int(height)}', 
                    (p.get_x() + p.get_width() / 2., height), 
                    ha='center', va='bottom', 
                    fontsize=10, color='black', xytext=(0, 5), 
                    textcoords='offset points')

plt.title('Class Distribution: Before vs After SMOTE', fontsize=14, pad=15)
plt.ylabel('Number of Samples', fontsize=12)
plt.xlabel('Attack Category', fontsize=12)

# Set log scale to make the massive difference visible
plt.yscale('log')
plt.ylabel('Number of Samples (Log Scale)', fontsize=12)

plt.tight_layout()

# Save
os.makedirs('results_proposed', exist_ok=True)
save_path = r'results_proposed\Class_Distribution.png'
plt.savefig(save_path, dpi=300)
print(f"Chart saved to {save_path}")
