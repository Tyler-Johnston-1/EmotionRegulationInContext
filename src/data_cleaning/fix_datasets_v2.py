import pandas as pd
import os
import glob
import re
import numpy as np

# Set paths
raw_data_path = 'raw/Additional datasets'
processed_01_path = 'processed/01_processed_data'
processed_02_path = 'processed/02_processed_data'
stim_features_path = 'raw/reapp_behav_temp/clean_stim_df.csv'
feature_mat_path = 'raw/reapp_behav_temp/feature_mat.csv'

print("="*60)
print("FIXING DATASETS: Adding features, fixing ratings, adding run_num")
print("="*60)

# Load stimulus features (clean_stim_df has the main features)
print("\nLoading stimulus features...")
stim_features = pd.read_csv(stim_features_path)
print(f"Stim features loaded: {len(stim_features)} stimuli")

# Load feature_mat (has the additional 9 social features)
print("\nLoading feature_mat for social features...")
feature_mat = pd.read_csv(feature_mat_path)
print(f"Feature mat loaded: {len(feature_mat)} stimuli")

# Merge the two feature files
all_features = stim_features.merge(feature_mat[['stim', 'soc_int', 'soc_focal_num', 'soc_crowd', 'soc_face2face', 'soc_synch', 'soc_conflict', 'soc_face', 'soc_human', 'resmem_score']], on='stim', how='left')
print(f"Combined features: {len(all_features)} stimuli")

# ============================================================================
# STEP 1: Update Gross SubjectsFull (add run_num)
# ============================================================================
print("\n" + "="*60)
print("STEP 1: Updating GrossSubjectsFull.csv (add run_num)")
print("="*60)

gross_subjects_full = pd.read_csv(os.path.join(processed_01_path, 'GrossSubjectsFull_TEMP3.csv'))

# Extract run number from run column (run-01 -> 1, run-02 -> 2, etc.)
gross_subjects_full['run_num'] = gross_subjects_full['run'].str.extract(r'run-(\d+)').astype(int)

# Reorder columns to put run_num after run
cols = gross_subjects_full.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
gross_subjects_full = gross_subjects_full[cols]

output_path = os.path.join(processed_01_path, 'GrossSubjectsFull_TEMP.csv')
gross_subjects_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 2: Update Mclaughlin SubjectsFull (add run_num)
# ============================================================================
print("\n" + "="*60)
print("STEP 2: Updating MclaughlinSubjectsFull.csv (add run_num)")
print("="*60)

mclaughlin_subjects_full = pd.read_csv(os.path.join(processed_01_path, 'MclaughlinSubjectsFull_TEMP3.csv'))

# Extract run number from run column
mclaughlin_subjects_full['run_num'] = mclaughlin_subjects_full['run'].str.extract(r'run-(\d+)').astype(int)

# Reorder columns
cols = mclaughlin_subjects_full.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
mclaughlin_subjects_full = mclaughlin_subjects_full[cols]

output_path = os.path.join(processed_01_path, 'MclaughlinSubjectsFull_TEMP.csv')
mclaughlin_subjects_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 3: Update Ochsner SubjectsFull (add run_num)
# ============================================================================
print("\n" + "="*60)
print("STEP 3: Updating OchsnerSubjectsFull.csv (add run_num)")
print("="*60)

ochsner_subjects_full = pd.read_csv(os.path.join(processed_01_path, 'OchsnerSubjectsFull_TEMP3.csv'))

# Extract run number from run column
ochsner_subjects_full['run_num'] = ochsner_subjects_full['run'].str.extract(r'run-(\d+)').astype(int)

# Reorder columns
cols = ochsner_subjects_full.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
ochsner_subjects_full = ochsner_subjects_full[cols]

output_path = os.path.join(processed_01_path, 'OchsnerSubjectsFull_TEMP.csv')
ochsner_subjects_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 4: Update Mather and Nilsonne SubjectsFull (add run_num = 1)
# ============================================================================
print("\n" + "="*60)
print("STEP 4: Updating MatherSubjectsFull.csv (add run_num = 1)")
print("="*60)

# Read from original since TEMP3 doesn't exist for Mather
mather_subjects_full = pd.read_csv(os.path.join(processed_01_path, 'MatherSubjectsFull.csv'))
mather_subjects_full['run_num'] = 1

# Reorder columns
cols = mather_subjects_full.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
mather_subjects_full = mather_subjects_full[cols]

output_path = os.path.join(processed_01_path, 'MatherSubjectsFull_TEMP.csv')
mather_subjects_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

print("\n" + "="*60)
print("STEP 5: Updating NilsonneSubjectsFull.csv (add run_num = 1)")
print("="*60)

# Read from original since TEMP3 doesn't exist for Nilsonne
nilsonne_subjects_full = pd.read_csv(os.path.join(processed_01_path, 'NilsonneSubjectsFull.csv'))
nilsonne_subjects_full['run_num'] = 1

# Reorder columns
cols = nilsonne_subjects_full.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
nilsonne_subjects_full = nilsonne_subjects_full[cols]

output_path = os.path.join(processed_01_path, 'NilsonneSubjectsFull_TEMP.csv')
nilsonne_subjects_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 6: Update gross_subjects_with_features (add social features and run_num)
# ============================================================================
print("\n" + "="*60)
print("STEP 6: Updating gross_subjects_with_features.csv")
print("="*60)

gross_with_features = pd.read_csv(os.path.join(processed_01_path, 'gross_subjects_with_features_TEMP3.csv'))

# Add run_num
gross_with_features['run_num'] = gross_with_features['run'].str.extract(r'run-(\d+)').astype(int)

# Re-merge with all features to get the social features
gross_with_features = gross_with_features.drop(columns=['ambig', 'arousal', 'img_emo_angry', 'img_emo_ashamed', 'img_emo_distressed', 'img_emo_guilty', 'img_emo_hostile', 'img_emo_irritable', 'img_emo_jittery', 'img_emo_nervous', 'img_emo_neutral', 'img_emo_sad', 'img_emo_scared', 'img_emo_upset', 'img_emo_worried', 'self_emo_angry', 'self_emo_ashamed', 'self_emo_distressed', 'self_emo_guilty', 'self_emo_hostile', 'self_emo_irritable', 'self_emo_jittery', 'self_emo_nervous', 'self_emo_neutral', 'self_emo_sad', 'self_emo_scared', 'self_emo_upset', 'self_emo_worried', 'valence', 'soc_int', 'soc_focal_num', 'soc_crowd', 'soc_face2face', 'soc_synch', 'soc_conflict', 'soc_face', 'soc_human', 'resmem_score'], errors='ignore')

gross_with_features = gross_with_features.merge(all_features, on='stim', how='left')

# Reorder columns to put run_num after run
cols = gross_with_features.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
gross_with_features = gross_with_features[cols]

output_path = os.path.join(processed_01_path, 'gross_subjects_with_features_TEMP.csv')
gross_with_features.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 7: Update mclaughlin_subjects_with_features (add social features and run_num)
# ============================================================================
print("\n" + "="*60)
print("STEP 7: Updating mclaughlin_subjects_with_features.csv")
print("="*60)

mclaughlin_with_features = pd.read_csv(os.path.join(processed_01_path, 'mclaughlin_subjects_with_features_TEMP3.csv'))

# Add run_num
mclaughlin_with_features['run_num'] = mclaughlin_with_features['run'].str.extract(r'run-(\d+)').astype(int)

# Re-merge with all features to get the social features
mclaughlin_with_features = mclaughlin_with_features.drop(columns=['ambig', 'arousal', 'img_emo_angry', 'img_emo_ashamed', 'img_emo_distressed', 'img_emo_guilty', 'img_emo_hostile', 'img_emo_irritable', 'img_emo_jittery', 'img_emo_nervous', 'img_emo_neutral', 'img_emo_sad', 'img_emo_scared', 'img_emo_upset', 'img_emo_worried', 'self_emo_angry', 'self_emo_ashamed', 'self_emo_distressed', 'self_emo_guilty', 'self_emo_hostile', 'self_emo_irritable', 'self_emo_jittery', 'self_emo_nervous', 'self_emo_neutral', 'self_emo_sad', 'self_emo_scared', 'self_emo_upset', 'self_emo_worried', 'valence', 'soc_int', 'soc_focal_num', 'soc_crowd', 'soc_face2face', 'soc_synch', 'soc_conflict', 'soc_face', 'soc_human', 'resmem_score'], errors='ignore')

mclaughlin_with_features = mclaughlin_with_features.merge(all_features, on='stim', how='left')

# Reorder columns
cols = mclaughlin_with_features.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
mclaughlin_with_features = mclaughlin_with_features[cols]

output_path = os.path.join(processed_01_path, 'mclaughlin_subjects_with_features_TEMP.csv')
mclaughlin_with_features.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 8: Update ochsner_subjects_with_features (add social features and run_num)
# ============================================================================
print("\n" + "="*60)
print("STEP 8: Updating ochsner_subjects_with_features.csv")
print("="*60)

ochsner_with_features = pd.read_csv(os.path.join(processed_01_path, 'ochsner_subjects_with_features_TEMP3.csv'))

# Add run_num
ochsner_with_features['run_num'] = ochsner_with_features['run'].str.extract(r'run-(\d+)').astype(int)

# Re-merge with all features to get the social features
ochsner_with_features = ochsner_with_features.drop(columns=['ambig', 'arousal', 'img_emo_angry', 'img_emo_ashamed', 'img_emo_distressed', 'img_emo_guilty', 'img_emo_hostile', 'img_emo_irritable', 'img_emo_jittery', 'img_emo_nervous', 'img_emo_neutral', 'img_emo_sad', 'img_emo_scared', 'img_emo_upset', 'img_emo_worried', 'self_emo_angry', 'self_emo_ashamed', 'self_emo_distressed', 'self_emo_guilty', 'self_emo_hostile', 'self_emo_irritable', 'self_emo_jittery', 'self_emo_nervous', 'self_emo_neutral', 'self_emo_sad', 'self_emo_scared', 'self_emo_upset', 'self_emo_worried', 'valence', 'soc_int', 'soc_focal_num', 'soc_crowd', 'soc_face2face', 'soc_synch', 'soc_conflict', 'soc_face', 'soc_human', 'resmem_score'], errors='ignore')

ochsner_with_features = ochsner_with_features.merge(all_features, on='stim', how='left')

# Reorder columns
cols = ochsner_with_features.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
ochsner_with_features = ochsner_with_features[cols]

output_path = os.path.join(processed_01_path, 'ochsner_subjects_with_features_TEMP.csv')
ochsner_with_features.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 9: Update Mather and Nilsonne subjects_with_features (add run_num = 1)
# ============================================================================
print("\n" + "="*60)
print("STEP 9: Updating mather_subjects_with_features.csv (add run_num = 1)")
print("="*60)

# Read from original since TEMP3 doesn't exist for Mather
mather_with_features = pd.read_csv(os.path.join(processed_01_path, 'mather_subjects_with_features.csv'))
mather_with_features['run_num'] = 1

# Reorder columns
cols = mather_with_features.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
mather_with_features = mather_with_features[cols]

output_path = os.path.join(processed_01_path, 'mather_subjects_with_features_TEMP.csv')
mather_with_features.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

print("\n" + "="*60)
print("STEP 10: Updating nilsonne_subjects_with_features.csv (add run_num = 1)")
print("="*60)

# Read from original since TEMP3 doesn't exist for Nilsonne
nilsonne_with_features = pd.read_csv(os.path.join(processed_01_path, 'nilsonne_subjects_with_features.csv'))
nilsonne_with_features['run_num'] = 1

# Reorder columns
cols = nilsonne_with_features.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
nilsonne_with_features = nilsonne_with_features[cols]

output_path = os.path.join(processed_01_path, 'nilsonne_subjects_with_features_TEMP.csv')
nilsonne_with_features.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 11: Update SubStim files in 02_processed_data (add run_num)
# ============================================================================
print("\n" + "="*60)
print("STEP 11: Updating SubStim files in 02_processed_data (add run_num)")
print("="*60)

# Load TEMP3 SubStim files (already have social features from process_new_datasets.py)
gross_substim = pd.read_csv(os.path.join(processed_02_path, 'GrossSubStim_TEMP3.csv'))
mclaughlin_substim = pd.read_csv(os.path.join(processed_02_path, 'MclaughlinSubStim_TEMP3.csv'))
ochsner_substim = pd.read_csv(os.path.join(processed_02_path, 'OchsnerSubStim_TEMP3.csv'))

# Add run_num to each
gross_substim['run_num'] = gross_substim['run'].str.extract(r'run-(\d+)').astype(int)
mclaughlin_substim['run_num'] = mclaughlin_substim['run'].str.extract(r'run-(\d+)').astype(int)
ochsner_substim['run_num'] = ochsner_substim['run'].str.extract(r'run-(\d+)').astype(int)

# Reorder columns to put run_num after run
cols = gross_substim.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
gross_substim = gross_substim[cols]

cols = mclaughlin_substim.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
mclaughlin_substim = mclaughlin_substim[cols]

cols = ochsner_substim.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
ochsner_substim = ochsner_substim[cols]

# Save updated SubStim files
output_path = os.path.join(processed_02_path, 'GrossSubStim_TEMP.csv')
gross_substim.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

output_path = os.path.join(processed_02_path, 'MclaughlinSubStim_TEMP.csv')
mclaughlin_substim.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

output_path = os.path.join(processed_02_path, 'OchsnerSubStim_TEMP.csv')
ochsner_substim.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 12: Create All_Data_Full.csv
# ============================================================================
print("\n" + "="*60)
print("STEP 12: Creating All_Data_Full.csv")
print("="*60)

# Load existing Both_Full_Dataset (Mather + Nilsonne)
both_full = pd.read_csv(os.path.join(processed_02_path, 'Both_Full_Dataset.csv'))
print(f"Both_Full_Dataset: {len(both_full)} rows")

# Add run_num to Both_Full_Dataset
both_full['run_num'] = 1
# Reorder columns to put run_num after run
cols = both_full.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
both_full = both_full[cols]

# Use the SubStim files we just updated (with run_num and social features)
# These are from TEMP3 (corrected Mclaughlin ratings) with run_num added

# Concatenate all datasets
all_data_full = pd.concat([both_full, gross_substim, mclaughlin_substim, ochsner_substim], ignore_index=True)
print(f"All_Data_Full: {len(all_data_full)} rows")

# Save All_Data_Full
output_path = os.path.join(processed_02_path, 'All_Data_Full_TEMP.csv')
all_data_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 13: Create All_Data_Minimal.csv with corrected standardized ratings
# ============================================================================
print("\n" + "="*60)
print("STEP 13: Creating All_Data_Minimal.csv with corrected standardized ratings")
print("="*60)

# Load Cleaned_Minimal_Full to get column structure
cleaned_minimal = pd.read_csv(os.path.join(processed_02_path, 'Cleaned_Minimal_Full.csv'))
print(f"Cleaned_Minimal_Full columns: {cleaned_minimal.columns.tolist()}")

# Select columns from All_Data_Full matching Cleaned_Minimal_Full
all_data_minimal = all_data_full[cleaned_minimal.columns].copy()

# Add study dummy codes
all_data_minimal['study_Mather'] = 0
all_data_minimal['study_Nilsonne'] = 0
all_data_minimal['study_Gross'] = 0
all_data_minimal['study_Mclaughlin'] = 0
all_data_minimal['study_Ochsner'] = 0

# Set study codes based on subject_id prefix
# Mather: 5xxx and 6xxx
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('5'), 'study_Mather'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('6'), 'study_Mather'] = 1
# Nilsonne: 9xxx
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('9'), 'study_Nilsonne'] = 1
# Gross: 16xxx and 17xxx
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('16'), 'study_Gross'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('17'), 'study_Gross'] = 1
# Mclaughlin: 10xxx, 11xxx, 12xxx
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('10'), 'study_Mclaughlin'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('11'), 'study_Mclaughlin'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('12'), 'study_Mclaughlin'] = 1
# Ochsner: everything else
all_data_minimal.loc[
    (all_data_minimal['study_Mather'] == 0) &
    (all_data_minimal['study_Nilsonne'] == 0) &
    (all_data_minimal['study_Gross'] == 0) &
    (all_data_minimal['study_Mclaughlin'] == 0),
    'study_Ochsner'
] = 1

# Check rating ranges per study
print("\nRating ranges by study (before standardization):")
print(f"Mather: min={all_data_minimal[all_data_minimal['study_Mather']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Mather']==1]['rating'].max()}")
print(f"Nilsonne: min={all_data_minimal[all_data_minimal['study_Nilsonne']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Nilsonne']==1]['rating'].max()}")
print(f"Gross: min={all_data_minimal[all_data_minimal['study_Gross']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Gross']==1]['rating'].max()}")
print(f"Mclaughlin: min={all_data_minimal[all_data_minimal['study_Mclaughlin']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Mclaughlin']==1]['rating'].max()}")
print(f"Ochsner: min={all_data_minimal[all_data_minimal['study_Ochsner']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Ochsner']==1]['rating'].max()}")

# Apply study-specific rating transformations to standardized_rating (1-10 scale)
# Keep original rating values intact, only transform standardized_rating
# Mather: 1-4 -> 1-10 (linear transformation: (rating - 1) / (4 - 1) * 9 + 1)
mather_mask = all_data_minimal['study_Mather'] == 1
all_data_minimal.loc[mather_mask, 'standardized_rating'] = ((all_data_minimal.loc[mather_mask, 'rating'] - 1) / 3) * 9 + 1

# Nilsonne: 0-7 -> 1-10 (linear transformation: (rating - 0) / (7 - 0) * 9 + 1)
nilsonne_mask = all_data_minimal['study_Nilsonne'] == 1
all_data_minimal.loc[nilsonne_mask, 'standardized_rating'] = (all_data_minimal.loc[nilsonne_mask, 'rating'] / 7) * 9 + 1

# Gross: 1-7 -> 1-10 (linear transformation: (rating - 1) / (7 - 1) * 9 + 1)
gross_mask = all_data_minimal['study_Gross'] == 1
all_data_minimal.loc[gross_mask, 'standardized_rating'] = ((all_data_minimal.loc[gross_mask, 'rating'] - 1) / 6) * 9 + 1

# Mclaughlin: 1-4 -> 1-10 (linear transformation: (rating - 1) / (4 - 1) * 9 + 1)
# Note: Mclaughlin ratings were recoded from letters (b=1, y=2, g=3, r=4), so range is 1-4
mclaughlin_mask = all_data_minimal['study_Mclaughlin'] == 1
all_data_minimal.loc[mclaughlin_mask, 'standardized_rating'] = ((all_data_minimal.loc[mclaughlin_mask, 'rating'] - 1) / 3) * 9 + 1

# Ochsner: 1-5 -> 1-10 (linear transformation: (rating - 1) / (5 - 1) * 9 + 1)
ochsner_mask = all_data_minimal['study_Ochsner'] == 1
all_data_minimal.loc[ochsner_mask, 'standardized_rating'] = ((all_data_minimal.loc[ochsner_mask, 'rating'] - 1) / 4) * 9 + 1

print("\nOriginal rating ranges by study (unchanged):")
print(f"Mather: min={all_data_minimal[all_data_minimal['study_Mather']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Mather']==1]['rating'].max()}")
print(f"Nilsonne: min={all_data_minimal[all_data_minimal['study_Nilsonne']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Nilsonne']==1]['rating'].max()}")
print(f"Gross: min={all_data_minimal[all_data_minimal['study_Gross']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Gross']==1]['rating'].max()}")
print(f"Mclaughlin: min={all_data_minimal[all_data_minimal['study_Mclaughlin']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Mclaughlin']==1]['rating'].max()}")
print(f"Ochsner: min={all_data_minimal[all_data_minimal['study_Ochsner']==1]['rating'].min()}, max={all_data_minimal[all_data_minimal['study_Ochsner']==1]['rating'].max()}")

print("\nStandardized rating ranges by study (transformed to 1-10):")
print(f"Mather: min={all_data_minimal[all_data_minimal['study_Mather']==1]['standardized_rating'].min()}, max={all_data_minimal[all_data_minimal['study_Mather']==1]['standardized_rating'].max()}")
print(f"Nilsonne: min={all_data_minimal[all_data_minimal['study_Nilsonne']==1]['standardized_rating'].min()}, max={all_data_minimal[all_data_minimal['study_Nilsonne']==1]['standardized_rating'].max()}")
print(f"Gross: min={all_data_minimal[all_data_minimal['study_Gross']==1]['standardized_rating'].min()}, max={all_data_minimal[all_data_minimal['study_Gross']==1]['standardized_rating'].max()}")
print(f"Mclaughlin: min={all_data_minimal[all_data_minimal['study_Mclaughlin']==1]['standardized_rating'].min()}, max={all_data_minimal[all_data_minimal['study_Mclaughlin']==1]['standardized_rating'].max()}")
print(f"Ochsner: min={all_data_minimal[all_data_minimal['study_Ochsner']==1]['standardized_rating'].min()}, max={all_data_minimal[all_data_minimal['study_Ochsner']==1]['standardized_rating'].max()}")

print(f"\nOriginal rating statistics:")
print(f"Mean: {all_data_minimal['rating'].mean():.4f}")
print(f"Std: {all_data_minimal['rating'].std():.4f}")
print(f"Min: {all_data_minimal['rating'].min():.4f}")
print(f"Max: {all_data_minimal['rating'].max():.4f}")

print(f"\nStandardized rating statistics:")
print(f"Mean: {all_data_minimal['standardized_rating'].mean():.4f}")
print(f"Std: {all_data_minimal['standardized_rating'].std():.4f}")
print(f"Min: {all_data_minimal['standardized_rating'].min():.4f}")
print(f"Max: {all_data_minimal['standardized_rating'].max():.4f}")

print(f"\nStudy counts:")
print(f"Mather: {all_data_minimal['study_Mather'].sum()}")
print(f"Nilsonne: {all_data_minimal['study_Nilsonne'].sum()}")
print(f"Gross: {all_data_minimal['study_Gross'].sum()}")
print(f"Mclaughlin: {all_data_minimal['study_Mclaughlin'].sum()}")
print(f"Ochsner: {all_data_minimal['study_Ochsner'].sum()}")

# Save All_Data_Minimal
output_path = os.path.join(processed_02_path, 'All_Data_Minimal_TEMP2.csv')
all_data_minimal.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

print("\n" + "="*60)
print("PROCESSING COMPLETE")
print("="*60)
