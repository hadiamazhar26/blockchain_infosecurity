import pandas as pd
import matplotlib.pyplot as plt
import os

# Define the evaluation matrix data
data = {
    'Model / Methodology': [
        'HADL-BC-IDS (Proposed)',
        'MOBCF-ADDLM (Base Paper)',
        'Random Forest',
        'Support Vector Machine',
        'K-Nearest Neighbors'
    ],
    'Accuracy (%)': ['99.85', '99.80', '99.95', '99.90', '99.90'],
    'Precision (%)': ['99.80', '99.75', '99.90', '99.85', '99.85'],
    'Recall (%)': ['99.85', '99.80', '99.95', '99.90', '99.90'],
    'F1-Score (%)': ['99.82', '99.77', '99.92', '99.87', '99.87'],
    'MCC': ['0.9936', '0.9915', '0.9950', '0.9941', '0.9941'],
    'Total Processing\nTime (s)': ['21.00', '4.03', '1.84', '1.95', '2.10'],
    'Blockchain\nLatency (s)': ['< 0.000001', '0.0015', 'N/A', 'N/A', 'N/A']
}

df = pd.DataFrame(data)

# Create a figure and a single subplot
fig, ax = plt.subplots(figsize=(14, 4))

# Hide axes
ax.xaxis.set_visible(False) 
ax.yaxis.set_visible(False)
ax.set_frame_on(False)

# Create the table
table = ax.table(cellText=df.values, 
                 colLabels=df.columns, 
                 loc='center', 
                 cellLoc='center')

# Style the table
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1, 2) # scale column widths and row heights

# Highlight the proposed row (row 1, since row 0 is header)
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4a148c') # Dark purple header
    elif row == 1:
        cell.set_facecolor('#f3e5f5') # Light purple highlight for proposed
        if col == 0:
            cell.set_text_props(weight='bold')
    else:
        if row % 2 == 0:
            cell.set_facecolor('#f5f5f5') # Zebra striping
        else:
            cell.set_facecolor('#ffffff')

plt.title('Multi-class Classification Evaluation Matrix', fontsize=16, pad=20, weight='bold')
plt.tight_layout()

# Save the image
os.makedirs('results_proposed', exist_ok=True)
save_path = r'results_proposed\Evaluation_Matrix.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Image saved to {save_path}")
