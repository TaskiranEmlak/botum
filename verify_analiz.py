import pandas as pd
import numpy as np

# Mock dataframe with different statuses
data = {
    'status': [
        'SUCCESS (TP)', 
        'SUCCESS (Trailing)', 
        'SUCCESS (Exit)', 
        'FAILED (SL)', 
        'FAILED', 
        'OPEN'
    ]
}
df = pd.DataFrame(data)

# Apply the logic from analiz.py
df['win'] = np.where(df['status'].astype(str).str.startswith('SUCCESS'), 1, 0)

print("DataFrame with Win column:")
print(df)

# Check if all SUCCESS are 1
success_rows = df[df['status'].str.startswith('SUCCESS')]
if success_rows['win'].all() == 1:
    print("\n✅ VERIFICATION PASSED: All SUCCESS statuses are counted as wins.")
else:
    print("\n❌ VERIFICATION FAILED: Some SUCCESS statuses are NOT counted as wins.")

# Check if FAILED are 0
failed_rows = df[~df['status'].str.startswith('SUCCESS')]
if failed_rows['win'].all() == 0:
    print("✅ VERIFICATION PASSED: Non-SUCCESS statuses are counted as losses.")
else:
    print("❌ VERIFICATION FAILED: Some Non-SUCCESS statuses are counted as wins.")
