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

print("="*60)
print("PROCESSING NEW DATASETS: Gross, Mclaughlin, Ochsner")
print("="*60)

# Load stimulus features
print("\nLoading stimulus features...")
stim_features = pd.read_csv(stim_features_path)
print(f"Stim features loaded: {len(stim_features)} stimuli")

# ============================================================================
# STEP 1: Process Gross Data
# ============================================================================
print("\n" + "="*60)
print("STEP 1: Processing Gross Data")
print("="*60)

gross_files = glob.glob(os.path.join(raw_data_path, 'sub-gross*.tsv'))
print(f"Found {len(gross_files)} Gross files")

gross_data = []
for file in gross_files:
    filename = os.path.basename(file)
    # Extract subject ID (e.g., gross16003 from sub-gross16003_task-reappraisal_run-01_events.tsv)
    subject_id = re.search(r'gross(\d+)', filename).group(1)
    
    df = pd.read_csv(file, sep='\t')
    df['subject_id'] = subject_id
    gross_data.append(df)

gross_df = pd.concat(gross_data, ignore_index=True)
print(f"Total Gross rows: {len(gross_df)}")

# Filter to baseline_neg and reapp_neg trials
gross_df = gross_df[gross_df['trial_type'].isin(['baseline_neg', 'reapp_neg'])].copy()
print(f"After filtering to baseline_neg and reapp_neg: {len(gross_df)} rows")

# Standardize trial_type names (reapp_neg -> reapp-neg)
gross_df['trial_type'] = gross_df['trial_type'].replace('reapp_neg', 'reapp-neg')

# Ensure rating is numeric
gross_df['rating'] = pd.to_numeric(gross_df['rating'], errors='coerce')

# Select and order columns to match MatherSubjectsFull format
gross_subjects_full = gross_df[['subject_id', 'onset', 'duration', 'weight', 'trial_type', 'img_id', 'trial_num', 'run', 'rating']].copy()

# Save GrossSubjectsFull
output_path = os.path.join(processed_01_path, 'GrossSubjectsFull_TEMP3.csv')
gross_subjects_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 2: Create gross_subjects_with_features
# ============================================================================
print("\n" + "="*60)
print("STEP 2: Creating gross_subjects_with_features")
print("="*60)

# Match img_id to stim in clean_stim_df
gross_subjects_full['stim'] = gross_subjects_full['img_id']

# Merge with stimulus features
gross_with_features = gross_subjects_full.merge(stim_features, on='stim', how='left')

# Check for unmatched stimuli
unmatched = gross_with_features[gross_with_features['ambig'].isna()]
if len(unmatched) > 0:
    print(f"WARNING: {len(unmatched)} rows have unmatched img_ids")
    print(f"Unmatched img_ids: {unmatched['img_id'].unique()}")
else:
    print("All img_ids matched successfully")

# Save gross_subjects_with_features
output_path = os.path.join(processed_01_path, 'gross_subjects_with_features_TEMP3.csv')
gross_with_features.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 3: Process Mclaughlin Data
# ============================================================================
print("\n" + "="*60)
print("STEP 3: Processing Mclaughlin Data")
print("="*60)

mclaughlin_files = glob.glob(os.path.join(raw_data_path, 'sub-mclaughlin*.tsv'))
print(f"Found {len(mclaughlin_files)} Mclaughlin files")

mclaughlin_data = []
for file in mclaughlin_files:
    filename = os.path.basename(file)
    # Extract subject ID (e.g., mclaughlin1001 from sub-mclaughlin1001_task-reappraisal_run-01_events.tsv)
    subject_id = re.search(r'mclaughlin(\d+)', filename).group(1)
    
    df = pd.read_csv(file, sep='\t')
    # Remove quotes from column names if present
    df.columns = df.columns.str.replace('"', '')
    df['subject_id'] = subject_id
    mclaughlin_data.append(df)

mclaughlin_df = pd.concat(mclaughlin_data, ignore_index=True)
print(f"Total Mclaughlin rows: {len(mclaughlin_df)}")

# Remove quotes from string values
for col in mclaughlin_df.select_dtypes(include=['object']):
    mclaughlin_df[col] = mclaughlin_df[col].str.replace('"', '')

# Clean img_id (remove .jpg extension)
mclaughlin_df['img_id'] = mclaughlin_df['img_id'].str.replace('.jpg', '', regex=False)

# Filter to baseline_neg and reapp-neg trials
stimulus_trials = mclaughlin_df[mclaughlin_df['trial_type'].isin(['baseline_neg', 'reapp-neg'])].copy()
print(f"Stimulus trials (baseline_neg and reapp-neg): {len(stimulus_trials)} rows")

# For each stimulus trial, find the subsequent rate trial and pull its rating
# We need to match by subject_id, run, and trial_num, then find the rate trial that comes after
stimulus_trials_with_rating = []
for idx, row in stimulus_trials.iterrows():
    subject = row['subject_id']
    run = row['run']
    trial_num = row['trial_num']
    onset = row['onset']
    
    # Find rate trial for same subject, run, trial_num that comes after
    rate_trial = mclaughlin_df[
        (mclaughlin_df['subject_id'] == subject) &
        (mclaughlin_df['run'] == run) &
        (mclaughlin_df['trial_num'] == trial_num) &
        (mclaughlin_df['trial_type'] == 'rate') &
        (mclaughlin_df['onset'] > onset)
    ]
    
    if len(rate_trial) > 0:
        # Get the first rate trial after the stimulus
        rate_trial = rate_trial.iloc[0]
        rating = rate_trial['rating']
        
        # Recode rating: b=1, y=2, g=3, r=4
        rating_map = {'b': 1, 'y': 2, 'g': 3, 'r': 4}
        if pd.notna(rating) and rating in rating_map:
            rating = rating_map[rating]
        else:
            rating = np.nan
        
        row['rating'] = rating
        stimulus_trials_with_rating.append(row)
    else:
        print(f"WARNING: No rate trial found for subject {subject}, run {run}, trial {trial_num}")

mclaughlin_subjects_full = pd.DataFrame(stimulus_trials_with_rating)
print(f"After pulling ratings from rate trials: {len(mclaughlin_subjects_full)} rows")

# Select and order columns to match MatherSubjectsFull format
mclaughlin_subjects_full = mclaughlin_subjects_full[['subject_id', 'onset', 'duration', 'weight', 'trial_type', 'img_id', 'trial_num', 'run', 'rating']].copy()

# Save MclaughlinSubjectsFull
output_path = os.path.join(processed_01_path, 'MclaughlinSubjectsFull_TEMP3.csv')
mclaughlin_subjects_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 4: Create mclaughlin_subjects_with_features
# ============================================================================
print("\n" + "="*60)
print("STEP 4: Creating mclaughlin_subjects_with_features")
print("="*60)

# Match img_id to stim in clean_stim_df
# Only match non-neutral stimuli (stim-XXXX format, not stim-neu_XXX)
mclaughlin_subjects_full['stim'] = mclaughlin_subjects_full['img_id']

# Merge with stimulus features (only for stim-XXXX format)
mclaughlin_with_features = mclaughlin_subjects_full.merge(stim_features, on='stim', how='left')

# Check for unmatched stimuli
unmatched = mclaughlin_with_features[mclaughlin_with_features['ambig'].isna()]
if len(unmatched) > 0:
    print(f"Note: {len(unmatched)} rows have unmatched img_ids (likely neutral stimuli)")
    print(f"Unmatched img_ids: {unmatched['img_id'].unique()}")
else:
    print("All img_ids matched successfully")

# Save mclaughlin_subjects_with_features
output_path = os.path.join(processed_01_path, 'mclaughlin_subjects_with_features_TEMP3.csv')
mclaughlin_with_features.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 5: Process Ochsner Data
# ============================================================================
print("\n" + "="*60)
print("STEP 5: Processing Ochsner Data")
print("="*60)

ochsner_files = glob.glob(os.path.join(raw_data_path, 'sub-ochsner*.tsv'))
print(f"Found {len(ochsner_files)} Ochsner files")

ochsner_data = []
for file in ochsner_files:
    filename = os.path.basename(file)
    # Extract subject ID (e.g., ochsner00889 from sub-ochsner00889_task-reappraisal_run-01_events.tsv)
    subject_id = re.search(r'ochsner(\d+)', filename).group(1)
    
    df = pd.read_csv(file, sep='\t')
    df['subject_id'] = subject_id
    ochsner_data.append(df)

ochsner_df = pd.concat(ochsner_data, ignore_index=True)
print(f"Total Ochsner rows: {len(ochsner_df)}")

# Filter to baseline_neg and reapp_neg trials
stimulus_trials = ochsner_df[ochsner_df['trial_type'].isin(['baseline_neg', 'reapp_neg'])].copy()
print(f"Stimulus trials (baseline_neg and reapp_neg): {len(stimulus_trials)} rows")

# For each stimulus trial, find the subsequent rate trial and pull its rating
stimulus_trials_with_rating = []
for idx, row in stimulus_trials.iterrows():
    subject = row['subject_id']
    run = row['run']
    trial_num = row['trial_num']
    onset = row['onset']
    
    # Find rate trial for same subject, run, trial_num that comes after
    rate_trial = ochsner_df[
        (ochsner_df['subject_id'] == subject) &
        (ochsner_df['run'] == run) &
        (ochsner_df['trial_num'] == trial_num) &
        (ochsner_df['trial_type'] == 'rate') &
        (ochsner_df['onset'] > onset)
    ]
    
    if len(rate_trial) > 0:
        # Get the first rate trial after the stimulus
        rate_trial = rate_trial.iloc[0]
        rating = rate_trial['rating']
        
        row['rating'] = rating
        stimulus_trials_with_rating.append(row)
    else:
        print(f"WARNING: No rate trial found for subject {subject}, run {run}, trial {trial_num}")

ochsner_subjects_full = pd.DataFrame(stimulus_trials_with_rating)
print(f"After pulling ratings from rate trials: {len(ochsner_subjects_full)} rows")

# Standardize trial_type names (reapp_neg -> reapp-neg)
ochsner_subjects_full['trial_type'] = ochsner_subjects_full['trial_type'].replace('reapp_neg', 'reapp-neg')

# Select and order columns to match MatherSubjectsFull format
ochsner_subjects_full = ochsner_subjects_full[['subject_id', 'onset', 'duration', 'weight', 'trial_type', 'img_id', 'trial_num', 'run', 'rating']].copy()

# Ensure rating is numeric
ochsner_subjects_full['rating'] = pd.to_numeric(ochsner_subjects_full['rating'], errors='coerce')

# Save OchsnerSubjectsFull
output_path = os.path.join(processed_01_path, 'OchsnerSubjectsFull_TEMP3.csv')
ochsner_subjects_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 6: Create ochsner_subjects_with_features
# ============================================================================
print("\n" + "="*60)
print("STEP 6: Creating ochsner_subjects_with_features")
print("="*60)

# Match img_id to stim in clean_stim_df
ochsner_subjects_full['stim'] = ochsner_subjects_full['img_id']

# Merge with stimulus features
ochsner_with_features = ochsner_subjects_full.merge(stim_features, on='stim', how='left')

# Check for unmatched stimuli
unmatched = ochsner_with_features[ochsner_with_features['ambig'].isna()]
if len(unmatched) > 0:
    print(f"WARNING: {len(unmatched)} rows have unmatched img_ids")
    print(f"Unmatched img_ids: {unmatched['img_id'].unique()}")
else:
    print("All img_ids matched successfully")

# Save ochsner_subjects_with_features
output_path = os.path.join(processed_01_path, 'ochsner_subjects_with_features_TEMP3.csv')
ochsner_with_features.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 7: Create SubStim files in 02_processed_data
# ============================================================================
print("\n" + "="*60)
print("STEP 7: Creating SubStim files in 02_processed_data")
print("="*60)

# Load existing MatherSubStim to get column structure
mather_substim = pd.read_csv(os.path.join(processed_02_path, 'MatherSubStim.csv'))
print(f"MatherSubStim columns: {mather_substim.columns.tolist()}")

# Create GrossSubStim
gross_substim = gross_with_features[mather_substim.columns].copy()
output_path = os.path.join(processed_02_path, 'GrossSubStim_TEMP3.csv')
gross_substim.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# Create MclaughlinSubStim
mclaughlin_substim = mclaughlin_with_features[mather_substim.columns].copy()
output_path = os.path.join(processed_02_path, 'MclaughlinSubStim_TEMP3.csv')
mclaughlin_substim.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# Create OchsnerSubStim
ochsner_substim = ochsner_with_features[mather_substim.columns].copy()
output_path = os.path.join(processed_02_path, 'OchsnerSubStim_TEMP3.csv')
ochsner_substim.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 8: Create All_Data_Full.csv
# ============================================================================
print("\n" + "="*60)
print("STEP 8: Creating All_Data_Full.csv")
print("="*60)

# Load existing Both_Full_Dataset (Mather + Nilsonne)
both_full = pd.read_csv(os.path.join(processed_02_path, 'Both_Full_Dataset.csv'))
print(f"Both_Full_Dataset: {len(both_full)} rows")

# Concatenate all datasets
all_data_full = pd.concat([both_full, gross_substim, mclaughlin_substim, ochsner_substim], ignore_index=True)
print(f"All_Data_Full: {len(all_data_full)} rows")

# Save All_Data_Full
output_path = os.path.join(processed_02_path, 'All_Data_Full_TEMP3.csv')
all_data_full.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# ============================================================================
# STEP 9: Create All_Data_Minimal.csv
# ============================================================================
print("\n" + "="*60)
print("STEP 9: Creating All_Data_Minimal.csv")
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
# Gross: 16xxx and 17xxx (takes priority over Ochsner for these prefixes)
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('16'), 'study_Gross'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('17'), 'study_Gross'] = 1
# Mclaughlin: 10xxx, 11xxx, 12xxx (takes priority over Ochsner for these prefixes)
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('10'), 'study_Mclaughlin'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('11'), 'study_Mclaughlin'] = 1
all_data_minimal.loc[all_data_minimal['subject_id'].astype(str).str.startswith('12'), 'study_Mclaughlin'] = 1
# Ochsner: everything else (13xxx, 14xxx, 15xxx, 18xxx, 19xxx, 21xxx, 30xxx, 31xxx, 33xxx, 88xxx)
all_data_minimal.loc[
    (all_data_minimal['study_Mather'] == 0) &
    (all_data_minimal['study_Nilsonne'] == 0) &
    (all_data_minimal['study_Gross'] == 0) &
    (all_data_minimal['study_Mclaughlin'] == 0),
    'study_Ochsner'
] = 1

# DO NOT rescale ratings - keep original values intact
# Standardized rating transformation will be handled in fix_datasets_v2.py

# Recalculate standardized_rating across all studies (using original rating scales)
mean_rating = all_data_minimal['rating'].mean()
std_rating = all_data_minimal['rating'].std()
all_data_minimal['standardized_rating'] = (all_data_minimal['rating'] - mean_rating) / std_rating

print(f"Rating statistics after rescaling:")
print(f"Mean: {mean_rating:.4f}")
print(f"Std: {std_rating:.4f}")
print(f"Min: {all_data_minimal['rating'].min():.4f}")
print(f"Max: {all_data_minimal['rating'].max():.4f}")

print(f"\nStudy counts:")
print(f"Mather: {all_data_minimal['study_Mather'].sum()}")
print(f"Nilsonne: {all_data_minimal['study_Nilsonne'].sum()}")
print(f"Gross: {all_data_minimal['study_Gross'].sum()}")
print(f"Mclaughlin: {all_data_minimal['study_Mclaughlin'].sum()}")
print(f"Ochsner: {all_data_minimal['study_Ochsner'].sum()}")

# Save All_Data_Minimal
output_path = os.path.join(processed_02_path, 'All_Data_Minimal_TEMP3.csv')
all_data_minimal.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

print("\n" + "="*60)
print("PROCESSING COMPLETE")
print("="*60)
print("Created files:")
print("  - processed/01_processed_data/GrossSubjectsFull.csv")
print("  - processed/01_processed_data/gross_subjects_with_features.csv")
print("  - processed/01_processed_data/MclaughlinSubjectsFull.csv")
print("  - processed/01_processed_data/mclaughlin_subjects_with_features.csv")
print("  - processed/01_processed_data/OchsnerSubjectsFull.csv")
print("  - processed/01_processed_data/ochsner_subjects_with_features.csv")
print("  - processed/02_processed_data/GrossSubStim.csv")
print("  - processed/02_processed_data/MclaughlinSubStim.csv")
print("  - processed/02_processed_data/OchsnerSubStim.csv")
print("  - processed/02_processed_data/All_Data_Full.csv")
print("  - processed/02_processed_data/All_Data_Minimal.csv")
