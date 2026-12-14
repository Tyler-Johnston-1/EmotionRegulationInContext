import pandas as pd

# Load the datasets
mather_all = pd.read_csv('processed/MatherSubStimAll.csv')
nilsonne_all = pd.read_csv('processed/NilsonneSubStimAll.csv')
feature_mat = pd.read_csv('raw/reapp_behav_temp/feature_mat.csv')

print("=" * 50)
print("MISSING DATA ANALYSIS")
print("=" * 50)

# Check for missing stimulus features in Mather
missing_mather = mather_all[mather_all['ambig'].isna()]
print(f"\nMather - Missing stimulus features: {len(missing_mather)}")
print(f"Unique img_ids with missing features: {missing_mather['img_id'].unique()}")

# Check if these stimuli exist in feature_mat
missing_stimuli = missing_mather['img_id'].unique()
print(f"\nChecking if missing stimuli exist in feature_mat.csv:")
for stim in missing_stimuli:
    exists = stim in feature_mat['stim'].values
    print(f"  {stim}: {'EXISTS' if exists else 'NOT FOUND'}")

# Analyze patterns in missing data
print(f"\nMather - Trial type distribution for missing cases:")
print(missing_mather['trial_type'].value_counts())

print(f"\nMather - Trial numbers for missing cases:")
print(missing_mather['trial_num'].value_counts().sort_index())

print(f"\nMather - Subject distribution for missing cases:")
print(missing_mather['subject_id'].value_counts())

print(f"\nMather - Run distribution for missing cases:")
print(missing_mather['run'].value_counts())

# Check Nilsonne for missing data
missing_nilsonne = nilsonne_all[nilsonne_all['ambig'].isna()]
print(f"\nNilsonne - Missing stimulus features: {len(missing_nilsonne)}")

# Summary
print(f"\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)
print(f"Mather dataset: {len(mather_all)} total rows, {len(missing_mather)} missing ({len(missing_mather)/len(mather_all)*100:.1f}%)")
print(f"Nilsonne dataset: {len(nilsonne_all)} total rows, {len(missing_nilsonne)} missing ({len(missing_nilsonne)/len(nilsonne_all)*100:.1f}%)")
print(f"\nMather complete cases for analysis: {len(mather_all) - len(missing_mather)}")
print(f"Nilsonne complete cases for analysis: {len(nilsonne_all) - len(missing_nilsonne)}")
