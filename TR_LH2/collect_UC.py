import os
import pandas as pd
import numpy as np

# --- Configuration ---
# Update this to "sweeps" or "zero_t2_sweeps" depending on your target directory
sweep_dir = "zero_t2_sweeps" 
output_file = "master_sweep_UC_zeroT2_16_06.csv"
master_data = []

print(f"Scanning '{sweep_dir}' for parameter sweeps...")

# --- Helper Function for Safe Extraction ---
def safe_extract(df, roi, column):
    """Safely extracts a value from the fit dataframe, returning NaN if it failed or is missing."""
    try:
        return df.loc[roi, column]
    except KeyError:
        return np.nan

# --- Aggregate All Data ---
folders = [f for f in os.listdir(sweep_dir) if f.startswith("params_")]
print(f"Found {len(folders)} parameter folders. Extracting data...")

# Define the targets dynamically
rois = ["Upper Cross", "Lower Cross", "Lower Diagonal", "Upper Diagonal"]
metrics = ['fit_type', 'A1', 'tau1', 'A2', 'tau2', 'C', 'max_val', 't_max']

for folder in folders:
    # Extract input parameters from the folder name
    parts = folder.split('_')
    try:
        tauR_in = float(parts[1])
        tauA800_in = float(parts[2])
        tauA850_in = float(parts[3])
    except (ValueError, IndexError):
        continue # Skip improperly named folders

    fit_path = os.path.join(sweep_dir, folder, "fitted_parameters.csv")
    
    if not os.path.exists(fit_path):
        print(f"  [!] Skipping {folder} - No fitted_parameters.csv found.")
        continue

    # Read the fitted data
    df_fit = pd.read_csv(fit_path).set_index('ROI')
    
    # Initialize the row with the simulation inputs
    row_data = {
        'tauR_in': tauR_in,
        'tauA800_in': tauA800_in,
        'tauA850_in': tauA850_in
    }
    
    # Dynamically extract all 8 metrics for all 4 ROIs
    for roi in rois:
        # Strip spaces for clean CSV column names (e.g., "UpperCross_tau1")
        roi_prefix = roi.replace(" ", "")
        
        for metric in metrics:
            col_name = f"{roi_prefix}_{metric}"
            row_data[col_name] = safe_extract(df_fit, roi, metric)
            
        # --- PHYSICAL ROUTING BY AMPLITUDE SIGN ---
        if row_data[f"{roi_prefix}_fit_type"] == 'biexp':
            t1 = row_data[f"{roi_prefix}_tau1"]
            t2 = row_data[f"{roi_prefix}_tau2"]
            a1 = row_data[f"{roi_prefix}_A1"]
            a2 = row_data[f"{roi_prefix}_A2"]
            
            # Route by sign: negative amplitude is the rise, positive is the decay
            if pd.notna(a1) and a1 < 0:
                tau_rise, a_rise = t1, a1
                tau_decay, a_decay = t2, a2
            else:
                tau_rise, a_rise = t2, a2
                tau_decay, a_decay = t1, a1
                
            # Ghost Filter: Wipe out lifetimes if their amplitude is practically zero
            amplitude_threshold = 1e-4
            if pd.notna(a_rise) and abs(a_rise) < amplitude_threshold:
                tau_rise = np.nan
            if pd.notna(a_decay) and abs(a_decay) < amplitude_threshold:
                tau_decay = np.nan
                
            # Save into explicit, physically meaningful columns
            row_data[f"{roi_prefix}_tau_rise"] = tau_rise
            row_data[f"{roi_prefix}_tau_decay"] = tau_decay
            row_data[f"{roi_prefix}_A_rise"] = a_rise
            row_data[f"{roi_prefix}_A_decay"] = a_decay
        
        # For single exponential rows, it is a pure decay channel
        elif row_data[f"{roi_prefix}_fit_type"] == 'exp':
            row_data[f"{roi_prefix}_tau_rise"] = np.nan
            row_data[f"{roi_prefix}_tau_decay"] = row_data[f"{roi_prefix}_tau1"]
    
    # Append to master list
    master_data.append(row_data)

# --- Compile and Save ---
if len(master_data) == 0:
    print("\n[!] Error: No data collected. Please verify your folder paths and directory configuration.")
else:
    df_master = pd.DataFrame(master_data)

    # Sort the dataframe logically so it is easy to read
    df_master = df_master.sort_values(by=['tauR_in', 'tauA800_in', 'tauA850_in']).reset_index(drop=True)

    df_master.to_csv(output_file, index=False)

    print("\n=== Extraction Complete ===")
    print(f"Successfully processed {len(df_master)} parameter combinations.")
    print(f"Data saved to: {output_file}")