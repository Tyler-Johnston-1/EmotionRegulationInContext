import pandas as pd

# Load existing merged datasets
mather_existing = pd.read_csv('processed/MatherSubStim.csv')
nilsonne_existing = pd.read_csv('processed/NilsonneSubStim.csv')

# Load the new feature matrix
feature_mat = pd.read_csv('raw/reapp_behav_temp/feature_mat.csv')

print("Feature_mat columns:", feature_mat.columns.tolist())
print("\nNew columns to add:", feature_mat.columns[30:].tolist())

# Identify the new columns (the 9 social and memory columns)
new_columns = ['soc_int', 'soc_focal_num', 'soc_crowd', 'soc_face2face', 
               'soc_synch', 'soc_conflict', 'soc_face', 'soc_human', 'resmem_score']

# Merge Mather data with new columns from feature_mat
# We'll merge on the 'stim' column
mather_all = mather_existing.merge(
    feature_mat[['stim'] + new_columns], 
    on='stim', 
    how='left'
)

# Merge Nilsonne data with new columns from feature_mat
nilsonne_all = nilsonne_existing.merge(
    feature_mat[['stim'] + new_columns], 
    on='stim', 
    how='left'
)

# Save the new datasets
mather_all.to_csv('processed/MatherSubStimAll.csv', index=False)
nilsonne_all.to_csv('processed/NilsonneSubStimAll.csv', index=False)

print(f"\nMatherSubStimAll shape: {mather_all.shape}")
print(f"NilsonneSubStimAll shape: {nilsonne_all.shape}")
print(f"\nMatherSubStimAll columns: {mather_all.columns.tolist()}")
print(f"\nNilsonneSubStimAll columns: {nilsonne_all.columns.tolist()}")

# Check for missing values in new columns
print(f"\nMather - Missing values in new columns:")
for col in new_columns:
    missing = mather_all[col].isna().sum()
    print(f"  {col}: {missing}")

print(f"\nNilsonne - Missing values in new columns:")
for col in new_columns:
    missing = nilsonne_all[col].isna().sum()
    print(f"  {col}: {missing}")
