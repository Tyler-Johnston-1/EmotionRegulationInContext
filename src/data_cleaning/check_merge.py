import pandas as pd

# Load the merged data
mather_merged = pd.read_csv('processed/MatherSubStim.csv')
nilsonne_merged = pd.read_csv('processed/NilsonneSubStim.csv')

# Check missing stimulus features in Mather
missing_mather = mather_merged[mather_merged['stim'].isna()]
print("Mather - Missing stimulus features:")
print(f"Count: {len(missing_mather)}")
print(f"Unique img_ids with missing features: {missing_mather['img_id'].unique()}")
print(f"\nSample of missing rows:")
print(missing_mather[['subject_id', 'img_id', 'trial_type', 'rating']].head(10))

# Check if Nilsonne has complete data
print(f"\nNilsonne - Missing stimulus features: {nilsonne_merged['stim'].isna().sum()}")

# Check the unique img_ids in both datasets
print(f"\nMather unique img_ids: {mather_merged['img_id'].nunique()}")
print(f"Nilsonne unique img_ids: {nilsonne_merged['img_id'].nunique()}")

# Show sample of successful merge
print(f"\nSample of successfully merged Mather data:")
print(mather_merged[mather_merged['stim'].notna()][['subject_id', 'img_id', 'trial_type', 'rating', 'ambig', 'arousal', 'valence']].head(5))
