import pandas as pd
import numpy as np
import os

# Define paths
base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
raw_path = os.path.join(base_path, 'raw', 'Additional datasets')
processed_01_path = os.path.dirname(os.path.abspath(__file__))
processed_02_path = os.path.join(os.path.dirname(processed_01_path), '02_processed_data')
stim_features_path = os.path.join(base_path, 'raw', 'reapp_behav_temp', 'clean_stim_df.csv')
feature_mat_path = os.path.join(base_path, 'raw', 'reapp_behav_temp', 'feature_mat.csv')

print("="*60)
print("PROCESSING DATASETS WITH STUDY SUFFIXES")
print("="*60)

# ============================================================================
# STEP 1: Add suffixes to Mather and Nilsonne datasets
# ============================================================================
print("\n" + "="*60)
print("STEP 1: Adding suffixes to Mather and Nilsonne datasets")
print("="*60)

# Load Mather data
mather_full = pd.read_csv(os.path.join(processed_01_path, 'MatherSubjectsFull.csv'))
mather_full['subject_id'] = mather_full['subject_id'].astype(str) + '_ma'
mather_full.to_csv(os.path.join(processed_01_path, 'MatherSubjectsFull_SUFFIX.csv'), index=False)
print(f"Saved: MatherSubjectsFull_SUFFIX.csv with _ma suffix")

mather_with_features = pd.read_csv(os.path.join(processed_01_path, 'mather_subjects_with_features.csv'))
mather_with_features['subject_id'] = mather_with_features['subject_id'].astype(str) + '_ma'
mather_with_features.to_csv(os.path.join(processed_01_path, 'mather_subjects_with_features_SUFFIX.csv'), index=False)
print(f"Saved: mather_subjects_with_features_SUFFIX.csv with _ma suffix")

# Load Nilsonne data
nilsonne_full = pd.read_csv(os.path.join(processed_01_path, 'NilsonneSubjectsFull.csv'))
nilsonne_full['subject_id'] = nilsonne_full['subject_id'].astype(str) + '_ni'
nilsonne_full.to_csv(os.path.join(processed_01_path, 'NilsonneSubjectsFull_SUFFIX.csv'), index=False)
print(f"Saved: NilsonneSubjectsFull_SUFFIX.csv with _ni suffix")

nilsonne_with_features = pd.read_csv(os.path.join(processed_01_path, 'nilsonne_subjects_with_features.csv'))
nilsonne_with_features['subject_id'] = nilsonne_with_features['subject_id'].astype(str) + '_ni'
nilsonne_with_features.to_csv(os.path.join(processed_01_path, 'nilsonne_subjects_with_features_SUFFIX.csv'), index=False)
print(f"Saved: nilsonne_subjects_with_features_SUFFIX.csv with _ni suffix")

# Update Both_Full_Dataset
both_full = pd.read_csv(os.path.join(processed_02_path, 'Both_Full_Dataset.csv'))
both_full['subject_id'] = both_full['subject_id'].astype(str) + both_full['subject_id'].astype(str).str[:2].map({'50': '_ma', '60': '_ma', '90': '_ni', '91': '_ni'})
both_full.to_csv(os.path.join(processed_02_path, 'Both_Full_Dataset_SUFFIX.csv'), index=False)
print(f"Saved: Both_Full_Dataset_SUFFIX.csv with suffixes")

# ============================================================================
# STEP 2: Process Gross raw data
# ============================================================================
print("\n" + "="*60)
print("STEP 2: Processing Gross raw data")
print("="*60)

gross_files = [f for f in os.listdir(raw_path) if f.startswith('sub-gross') and f.endswith('.tsv')]
print(f"Found {len(gross_files)} Gross files")

gross_data = []
for file in gross_files:
    df = pd.read_csv(os.path.join(raw_path, file), sep='\t')
    df['subject_id'] = file.split('-')[1].split('_')[0] + '_gr'
    gross_data.append(df)

gross_df = pd.concat(gross_data, ignore_index=True)
print(f"Total Gross rows: {len(gross_df)}")

# Standardize trial_type names
gross_df['trial_type'] = gross_df['trial_type'].replace('reapp_neg', 'reapp-neg')

# Filter to baseline_neg and reapp-neg
gross_df = gross_df[gross_df['trial_type'].isin(['baseline_neg', 'reapp-neg'])]
print(f"After filtering to baseline_neg and reapp-neg: {len(gross_df)} rows")

# Ensure rating is numeric
gross_df['rating'] = pd.to_numeric(gross_df['rating'], errors='coerce')

# Select and order columns
gross_subjects_full = gross_df[['subject_id', 'onset', 'duration', 'weight', 'trial_type', 'img_id', 'trial_num', 'run', 'rating']].copy()
gross_subjects_full.to_csv(os.path.join(processed_01_path, 'GrossSubjectsFull_SUFFIX.csv'), index=False)
print(f"Saved: GrossSubjectsFull_SUFFIX.csv")

# ============================================================================
# STEP 3: Process Mclaughlin raw data
# ============================================================================
print("\n" + "="*60)
print("STEP 3: Processing Mclaughlin raw data")
print("="*60)

mclaughlin_files = [f for f in os.listdir(raw_path) if f.startswith('sub-mclaughlin') and f.endswith('.tsv')]
print(f"Found {len(mclaughlin_files)} Mclaughlin files")

mclaughlin_data = []
for file in mclaughlin_files:
    df = pd.read_csv(os.path.join(raw_path, file), sep='\t')
    subject_id = file.split('-')[1].split('_')[0] + '_mc'
    df['subject_id'] = subject_id
    mclaughlin_data.append(df)

mclaughlin_df = pd.concat(mclaughlin_data, ignore_index=True)
print(f"Total Mclaughlin rows: {len(mclaughlin_df)}")

# Convert object columns to string for processing
for col in mclaughlin_df.select_dtypes(include=['object']):
    mclaughlin_df[col] = mclaughlin_df[col].astype(str)

# Filter to stimulus trials (baseline_neg and reapp-neg)
stimulus_trials = mclaughlin_df[mclaughlin_df['trial_type'].isin(['baseline_neg', 'reapp-neg'])]
print(f"Stimulus trials (baseline_neg and reapp-neg): {len(stimulus_trials)} rows")

# Pull ratings from rate trials
stimulus_trials_with_rating = []
for _, row in stimulus_trials.iterrows():
    subject = row['subject_id'].replace('_mc', '')
    run = row['run']
    trial_num = row['trial_num']
    onset = row['onset']
    
    # Find the first rate trial after this stimulus
    rate_trial = mclaughlin_df[
        (mclaughlin_df['subject_id'].str.startswith(subject)) &
        (mclaughlin_df['run'] == run) &
        (mclaughlin_df['trial_type'] == 'rate') &
        (mclaughlin_df['onset'] > onset)
    ]
    
    if len(rate_trial) > 0:
        rate_trial = rate_trial.iloc[0]
        rating = rate_trial['rating']
        
        # Recode rating: b=1, y=2, g=3, r=4
        rating_map = {'b': 1, 'y': 2, 'g': 3, 'r': 4}
        if pd.notna(rating) and rating in rating_map:
            rating = rating_map[rating]
        else:
            rating = np.nan
        
        row_dict = row.to_dict()
        row_dict['rating'] = rating
        stimulus_trials_with_rating.append(row_dict)
    else:
        print(f"WARNING: No rate trial found for subject {subject}, run {run}, trial {trial_num}")

mclaughlin_subjects_full = pd.DataFrame(stimulus_trials_with_rating)
print(f"After pulling ratings from rate trials: {len(mclaughlin_subjects_full)} rows")

# Select and order columns
mclaughlin_subjects_full = mclaughlin_subjects_full[['subject_id', 'onset', 'duration', 'weight', 'trial_type', 'img_id', 'trial_num', 'run', 'rating']].copy()
mclaughlin_subjects_full.to_csv(os.path.join(processed_01_path, 'MclaughlinSubjectsFull_SUFFIX.csv'), index=False)
print(f"Saved: MclaughlinSubjectsFull_SUFFIX.csv")

# ============================================================================
# STEP 4: Process Ochsner raw data
# ============================================================================
print("\n" + "="*60)
print("STEP 4: Processing Ochsner raw data")
print("="*60)

ochsner_files = [f for f in os.listdir(raw_path) if f.startswith('sub-ochsner') and f.endswith('.tsv')]
print(f"Found {len(ochsner_files)} Ochsner files")

ochsner_data = []
for file in ochsner_files:
    df = pd.read_csv(os.path.join(raw_path, file), sep='\t')
    subject_id = file.split('-')[1].split('_')[0] + '_oc'
    df['subject_id'] = subject_id
    ochsner_data.append(df)

ochsner_df = pd.concat(ochsner_data, ignore_index=True)
print(f"Total Ochsner rows: {len(ochsner_df)}")

# Convert object columns to string for processing
for col in ochsner_df.select_dtypes(include=['object']):
    ochsner_df[col] = ochsner_df[col].astype(str)

# Filter to stimulus trials (baseline_neg and reapp-neg)
stimulus_trials = ochsner_df[ochsner_df['trial_type'].isin(['baseline_neg', 'reapp-neg'])]
print(f"Stimulus trials (baseline_neg and reapp-neg): {len(stimulus_trials)} rows")

# Pull ratings from rate trials
stimulus_trials_with_rating = []
for _, row in stimulus_trials.iterrows():
    subject = row['subject_id'].replace('_oc', '')
    run = row['run']
    trial_num = row['trial_num']
    onset = row['onset']
    
    # Find the first rate trial after this stimulus
    rate_trial = ochsner_df[
        (ochsner_df['subject_id'].str.startswith(subject)) &
        (ochsner_df['run'] == run) &
        (ochsner_df['trial_type'] == 'rate') &
        (ochsner_df['onset'] > onset)
    ]
    
    if len(rate_trial) > 0:
        rate_trial = rate_trial.iloc[0]
        rating = rate_trial['rating']
        
        # Rating is already numeric, just ensure it's float
        rating = pd.to_numeric(rating, errors='coerce')
        
        row_dict = row.to_dict()
        row_dict['rating'] = rating
        stimulus_trials_with_rating.append(row_dict)
    else:
        print(f"WARNING: No rate trial found for subject {subject}, run {run}, trial {trial_num}")

ochsner_subjects_full = pd.DataFrame(stimulus_trials_with_rating)
print(f"After pulling ratings from rate trials: {len(ochsner_subjects_full)} rows")

# Standardize trial_type names
ochsner_subjects_full['trial_type'] = ochsner_subjects_full['trial_type'].replace('reapp_neg', 'reapp-neg')

# Select and order columns
ochsner_subjects_full = ochsner_subjects_full[['subject_id', 'onset', 'duration', 'weight', 'trial_type', 'img_id', 'trial_num', 'run', 'rating']].copy()
ochsner_subjects_full.to_csv(os.path.join(processed_01_path, 'OchsnerSubjectsFull_SUFFIX.csv'), index=False)
print(f"Saved: OchsnerSubjectsFull_SUFFIX.csv")

print("\n" + "="*60)
print("STEP 1-4 COMPLETE: All SubjectsFull files created with suffixes")
print("="*60)

# ============================================================================
# STEP 5: Load stimulus features and merge
# ============================================================================
print("\n" + "="*60)
print("STEP 5: Loading stimulus features and merging")
print("="*60)

# Load feature_mat which contains both stimulus features AND social features
feature_mat = pd.read_csv(feature_mat_path)
print(f"Feature mat loaded: {len(feature_mat)} stimuli (includes stimulus + social features)")

# Use feature_mat directly as it has all needed features
combined_features = feature_mat.copy()
print(f"Combined features: {len(combined_features)} stimuli")

# ============================================================================
# STEP 6: Merge features into SubjectsFull files
# ============================================================================
print("\n" + "="*60)
print("STEP 6: Merging features into SubjectsFull files")
print("="*60)

# Function to merge features (merge on img_id from df with stim from features)
def merge_features(df, features):
    # Strip .jpg extension from img_id if present
    df['img_id_clean'] = df['img_id'].str.replace('.jpg', '', regex=False)
    df_merged = df.merge(features, left_on='img_id_clean', right_on='stim', how='left')
    df_merged = df_merged.drop(columns=['img_id_clean'])
    return df_merged

# Merge features for each study
gross_with_features = merge_features(pd.read_csv(os.path.join(processed_01_path, 'GrossSubjectsFull_SUFFIX.csv')), combined_features)
print(f"Gross: {len(gross_with_features)} rows")
unmatched = gross_with_features[gross_with_features['ambig'].isna()]
if len(unmatched) > 0:
    print(f"WARNING: {len(unmatched)} rows have unmatched img_ids")
    print(f"Unmatched img_ids: {unmatched['img_id'].unique()[:10]}")
gross_with_features.to_csv(os.path.join(processed_01_path, 'gross_subjects_with_features_SUFFIX.csv'), index=False)
print(f"Saved: gross_subjects_with_features_SUFFIX.csv")

mclaughlin_with_features = merge_features(pd.read_csv(os.path.join(processed_01_path, 'MclaughlinSubjectsFull_SUFFIX.csv')), combined_features)
print(f"Mclaughlin: {len(mclaughlin_with_features)} rows")
if len(mclaughlin_with_features[mclaughlin_with_features['ambig'].isna()]) > 0:
    print(f"WARNING: {len(mclaughlin_with_features[mclaughlin_with_features['ambig'].isna()])} rows have unmatched img_ids")
mclaughlin_with_features.to_csv(os.path.join(processed_01_path, 'mclaughlin_subjects_with_features_SUFFIX.csv'), index=False)
print(f"Saved: mclaughlin_subjects_with_features_SUFFIX.csv")

ochsner_with_features = merge_features(pd.read_csv(os.path.join(processed_01_path, 'OchsnerSubjectsFull_SUFFIX.csv')), combined_features)
print(f"Ochsner: {len(ochsner_with_features)} rows")
unmatched = ochsner_with_features[ochsner_with_features['ambig'].isna()]
if len(unmatched) > 0:
    print(f"WARNING: {len(unmatched)} rows have unmatched img_ids")
    print(f"Unmatched img_ids: {unmatched['img_id'].unique()[:10]}")
ochsner_with_features.to_csv(os.path.join(processed_01_path, 'ochsner_subjects_with_features_SUFFIX.csv'), index=False)
print(f"Saved: ochsner_subjects_with_features_SUFFIX.csv")

# ============================================================================
# STEP 7: Create SubStim files (matching MatherSubStim format)
# ============================================================================
print("\n" + "="*60)
print("STEP 7: Creating SubStim files")
print("="*60)

# Load MatherSubStim as template
mather_substim = pd.read_csv(os.path.join(processed_02_path, 'MatherSubStim.csv'))
template_columns = mather_substim.columns.tolist()
# Add 9 social features to template columns (after valence)
social_features = ['soc_int', 'soc_focal_num', 'soc_crowd', 'soc_face2face', 'soc_synch', 'soc_conflict', 'soc_face', 'soc_human', 'resmem_score']
template_columns = template_columns + social_features
print(f"Template columns: {template_columns}")

# Create SubStim files from subjects_with_features
gross_substim = pd.read_csv(os.path.join(processed_01_path, 'gross_subjects_with_features_SUFFIX.csv'))
gross_substim = gross_substim[template_columns].copy()
gross_substim.to_csv(os.path.join(processed_02_path, 'GrossSubStim_SUFFIX.csv'), index=False)
print(f"Saved: GrossSubStim_SUFFIX.csv")

mclaughlin_substim = pd.read_csv(os.path.join(processed_01_path, 'mclaughlin_subjects_with_features_SUFFIX.csv'))
mclaughlin_substim = mclaughlin_substim[template_columns].copy()
mclaughlin_substim.to_csv(os.path.join(processed_02_path, 'MclaughlinSubStim_SUFFIX.csv'), index=False)
print(f"Saved: MclaughlinSubStim_SUFFIX.csv")

ochsner_substim = pd.read_csv(os.path.join(processed_01_path, 'ochsner_subjects_with_features_SUFFIX.csv'))
ochsner_substim = ochsner_substim[template_columns].copy()
ochsner_substim.to_csv(os.path.join(processed_02_path, 'OchsnerSubStim_SUFFIX.csv'), index=False)
print(f"Saved: OchsnerSubStim_SUFFIX.csv")

# ============================================================================
# STEP 8: Add run_num column to all SubStim files
# ============================================================================
print("\n" + "="*60)
print("STEP 8: Adding run_num column to SubStim files")
print("="*60)

# Add run_num to GrossSubStim
gross_substim = pd.read_csv(os.path.join(processed_02_path, 'GrossSubStim_SUFFIX.csv'))
gross_substim['run_num'] = gross_substim['run'].str.extract(r'run-(\d+)').astype(int)
cols = gross_substim.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
gross_substim = gross_substim[cols]
gross_substim.to_csv(os.path.join(processed_02_path, 'GrossSubStim_SUFFIX.csv'), index=False)
print(f"Saved: GrossSubStim_SUFFIX.csv with run_num")

# Add run_num to MclaughlinSubStim
mclaughlin_substim = pd.read_csv(os.path.join(processed_02_path, 'MclaughlinSubStim_SUFFIX.csv'))
mclaughlin_substim['run_num'] = mclaughlin_substim['run'].str.extract(r'run-(\d+)').astype(int)
cols = mclaughlin_substim.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
mclaughlin_substim = mclaughlin_substim[cols]
mclaughlin_substim.to_csv(os.path.join(processed_02_path, 'MclaughlinSubStim_SUFFIX.csv'), index=False)
print(f"Saved: MclaughlinSubStim_SUFFIX.csv with run_num")

# Add run_num to OchsnerSubStim
ochsner_substim = pd.read_csv(os.path.join(processed_02_path, 'OchsnerSubStim_SUFFIX.csv'))
ochsner_substim['run_num'] = ochsner_substim['run'].str.extract(r'run-(\d+)').astype(int)
cols = ochsner_substim.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
ochsner_substim = ochsner_substim[cols]
ochsner_substim.to_csv(os.path.join(processed_02_path, 'OchsnerSubStim_SUFFIX.csv'), index=False)
print(f"Saved: OchsnerSubStim_SUFFIX.csv with run_num")

# Add run_num to Both_Full_Dataset (set to 1 for Mather/Nilsonne)
both_full = pd.read_csv(os.path.join(processed_02_path, 'Both_Full_Dataset_SUFFIX.csv'))
both_full['run_num'] = 1
cols = both_full.columns.tolist()
cols.insert(cols.index('run') + 1, cols.pop(cols.index('run_num')))
both_full = both_full[cols]
both_full.to_csv(os.path.join(processed_02_path, 'Both_Full_Dataset_SUFFIX.csv'), index=False)
print(f"Saved: Both_Full_Dataset_SUFFIX.csv with run_num")

# ============================================================================
# STEP 9: Create All_Data_Full.csv
# ============================================================================
print("\n" + "="*60)
print("STEP 9: Creating All_Data_Full.csv")
print("="*60)

# Load both_full and SubStim files
both_full = pd.read_csv(os.path.join(processed_02_path, 'Both_Full_Dataset_SUFFIX.csv'))
gross_substim = pd.read_csv(os.path.join(processed_02_path, 'GrossSubStim_SUFFIX.csv'))
mclaughlin_substim = pd.read_csv(os.path.join(processed_02_path, 'MclaughlinSubStim_SUFFIX.csv'))
ochsner_substim = pd.read_csv(os.path.join(processed_02_path, 'OchsnerSubStim_SUFFIX.csv'))

print(f"Both_Full_Dataset: {len(both_full)} rows")
print(f"GrossSubStim: {len(gross_substim)} rows")
print(f"MclaughlinSubStim: {len(mclaughlin_substim)} rows")
print(f"OchsnerSubStim: {len(ochsner_substim)} rows")

# Concatenate all datasets
all_data_full = pd.concat([both_full, gross_substim, mclaughlin_substim, ochsner_substim], ignore_index=True)
print(f"All_Data_Full: {len(all_data_full)} rows")

# Save All_Data_Full
all_data_full.to_csv(os.path.join(processed_02_path, 'All_Data_Full_SUFFIX.csv'), index=False)
print(f"Saved: All_Data_Full_SUFFIX.csv")

# ============================================================================
# STEP 10: Create All_Data_Minimal.csv with standardized ratings
# ============================================================================
print("\n" + "="*60)
print("STEP 10: Creating All_Data_Minimal.csv with standardized ratings")
print("="*60)

# Load Cleaned_Minimal_Full to get column structure
cleaned_minimal = pd.read_csv(os.path.join(processed_02_path, 'Cleaned_Minimal_Full.csv'))
print(f"Cleaned_Minimal_Full columns: {cleaned_minimal.columns.tolist()}")

# Select columns from All_Data_Full matching Cleaned_Minimal_Full, plus run_num
all_data_minimal = all_data_full[cleaned_minimal.columns.tolist() + ['run_num']].copy()

# Add study dummy codes based on subject ID suffix
all_data_minimal['study_Mather'] = 0
all_data_minimal['study_Nilsonne'] = 0
all_data_minimal['study_Gross'] = 0
all_data_minimal['study_Mclaughlin'] = 0
all_data_minimal['study_Ochsner'] = 0

all_data_minimal.loc[all_data_minimal['subject_id'].str.endswith('_ma'), 'study_Mather'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].str.endswith('_ni'), 'study_Nilsonne'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].str.endswith('_gr'), 'study_Gross'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].str.endswith('_mc'), 'study_Mclaughlin'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].str.endswith('_oc'), 'study_Ochsner'] = 1

# Print rating ranges by study before standardization
print("\nRating ranges by study (before standardization):")
for study, suffix in [('Mather', '_ma'), ('Nilsonne', '_ni'), ('Gross', '_gr'), ('Mclaughlin', '_mc'), ('Ochsner', '_oc')]:
    study_data = all_data_minimal[all_data_minimal['subject_id'].str.endswith(suffix)]
    if len(study_data) > 0:
        print(f"{study}: min={study_data['rating'].min()}, max={study_data['rating'].max()}")

# Apply study-specific rating transformations to standardized_rating (1-10 scale)
# Keep original rating values intact, only transform standardized_rating
# Handle NaN: if rating is NaN, standardized_rating should also be NaN

# Mather (1-4): (rating-1)/3 * 9 + 1
mather_mask = all_data_minimal['study_Mather'] == 1
all_data_minimal.loc[mather_mask, 'standardized_rating'] = (
    (all_data_minimal.loc[mather_mask, 'rating'] - 1) / 3 * 9 + 1
).where(pd.notna(all_data_minimal.loc[mather_mask, 'rating']), np.nan)

# Nilsonne (0-7): rating/7 * 9 + 1
nilsonne_mask = all_data_minimal['study_Nilsonne'] == 1
all_data_minimal.loc[nilsonne_mask, 'standardized_rating'] = (
    all_data_minimal.loc[nilsonne_mask, 'rating'] / 7 * 9 + 1
).where(pd.notna(all_data_minimal.loc[nilsonne_mask, 'rating']), np.nan)

# Gross (1-7): (rating-1)/6 * 9 + 1
gross_mask = all_data_minimal['study_Gross'] == 1
all_data_minimal.loc[gross_mask, 'standardized_rating'] = (
    (all_data_minimal.loc[gross_mask, 'rating'] - 1) / 6 * 9 + 1
).where(pd.notna(all_data_minimal.loc[gross_mask, 'rating']), np.nan)

# Mclaughlin (1-4): (rating-1)/3 * 9 + 1
mclaughlin_mask = all_data_minimal['study_Mclaughlin'] == 1
all_data_minimal.loc[mclaughlin_mask, 'standardized_rating'] = (
    (all_data_minimal.loc[mclaughlin_mask, 'rating'] - 1) / 3 * 9 + 1
).where(pd.notna(all_data_minimal.loc[mclaughlin_mask, 'rating']), np.nan)

# Ochsner (1-5): (rating-1)/4 * 9 + 1
ochsner_mask = all_data_minimal['study_Ochsner'] == 1
all_data_minimal.loc[ochsner_mask, 'standardized_rating'] = (
    (all_data_minimal.loc[ochsner_mask, 'rating'] - 1) / 4 * 9 + 1
).where(pd.notna(all_data_minimal.loc[ochsner_mask, 'rating']), np.nan)

# Print standardized rating ranges by study
print("\nStandardized rating ranges by study (transformed to 1-10):")
for study, suffix in [('Mather', '_ma'), ('Nilsonne', '_ni'), ('Gross', '_gr'), ('Mclaughlin', '_mc'), ('Ochsner', '_oc')]:
    study_data = all_data_minimal[all_data_minimal['subject_id'].str.endswith(suffix)]
    if len(study_data) > 0:
        print(f"{study}: min={study_data['standardized_rating'].min()}, max={study_data['standardized_rating'].max()}")

# Print study counts
print("\nStudy counts:")
print(f"Mather: {all_data_minimal['study_Mather'].sum()}")
print(f"Nilsonne: {all_data_minimal['study_Nilsonne'].sum()}")
print(f"Gross: {all_data_minimal['study_Gross'].sum()}")
print(f"Mclaughlin: {all_data_minimal['study_Mclaughlin'].sum()}")
print(f"Ochsner: {all_data_minimal['study_Ochsner'].sum()}")

# Save All_Data_Minimal
all_data_minimal.to_csv(os.path.join(processed_02_path, 'All_Data_Minimal_SUFFIX.csv'), index=False)
print(f"\nSaved: All_Data_Minimal_SUFFIX.csv")

print("\n" + "="*60)
print("PROCESSING COMPLETE")
print("="*60)
print("\nCreated files with _SUFFIX suffix:")
print("  - MatherSubjectsFull_SUFFIX.csv")
print("  - NilsonneSubjectsFull_SUFFIX.csv")
print("  - GrossSubjectsFull_SUFFIX.csv")
print("  - MclaughlinSubjectsFull_SUFFIX.csv")
print("  - OchsnerSubjectsFull_SUFFIX.csv")
print("  - mather_subjects_with_features_SUFFIX.csv")
print("  - nilsonne_subjects_with_features_SUFFIX.csv")
print("  - gross_subjects_with_features_SUFFIX.csv")
print("  - mclaughlin_subjects_with_features_SUFFIX.csv")
print("  - ochsner_subjects_with_features_SUFFIX.csv")
print("  - Both_Full_Dataset_SUFFIX.csv")
print("  - GrossSubStim_SUFFIX.csv")
print("  - MclaughlinSubStim_SUFFIX.csv")
print("  - OchsnerSubStim_SUFFIX.csv")
print("  - All_Data_Full_SUFFIX.csv")
print("  - All_Data_Minimal_SUFFIX.csv")
print("\nPlease review these files and then replace the original files if satisfied.")
