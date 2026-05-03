import pandas as pd
import os

# Updated paths
data_dir = r"c:\Users\HP\Desktop\infosec\data\archive"
data_file = os.path.join(data_dir, "reduced_data_4.csv")

print(f"Reading file: {data_file}")
# Load a small sample to inspect
df_sample = pd.read_csv(data_file, nrows=100)
print("\nFirst 5 rows:")
print(df_sample.head())

print("\nColumn names:")
print(df_sample.columns.tolist())

# Try to find the category column (containing strings like DoS, Normal, etc.)
category_col = 'category' if 'category' in df_sample.columns else None

# Save a shuffled subset for pipeline
subset_file = os.path.join(data_dir, "bot_iot_subset.csv")
print(f"\nCreating shuffled subset file for pipeline: {subset_file}")
# Load 50000 rows to ensure we get Normal/Theft samples and shuffle
df_full_sample = pd.read_csv(data_file, low_memory=False)
df_full_sample = df_full_sample.sample(frac=1).reset_index(drop=True)
df_subset = df_full_sample.head(20000) # Use 20k rows
df_subset.to_csv(subset_file, index=False)
print(f"Subset creation done. Classes in subset:\n{df_subset['category'].value_counts()}")
