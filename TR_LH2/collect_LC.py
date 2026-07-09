import os
import pandas as pd
import numpy as np

# --- Configuration ---
sweep_dir = "zero_t2_sweeps"
output_file = "master_sweep_LC_zeroT2_10_06.csv"

# Model file routing
normal_csv_name = "fitted_parameters.csv"
biexp_csv_name = "fitted_parameters_biexp.csv"  # Contains the bi-exponential fits

turned_off_threshold = 100000.0  
master_data = []

print(f"Scanning '{sweep_dir}' for Lower Cross Peak aggregation...")

# --- Helper Function for Safe Extraction ---
def safe_extract(df, roi, column):
    try:
        return df.loc[roi, column]
    except KeyError:
        return np.nan

# --- Aggregate All Data ---
folders = [f for f in os.listdir(sweep_dir) if f.startswith("params_")]
print(f"Found {len(folders)} parameter folders. Extracting data...")

rois = ["Upper Cross", "Lower Cross", "Lower Diagonal", "Upper Diagonal"]
metrics = ['fit_type', 'A1', 'tau1', 'A2', 'tau2', 'C', 'max_val', 't_max']

for folder in folders:
    parts = folder.split('_')
    try:
        tauR_in = float(parts[1])
        tauA800_in = float(parts[2])
        tauA850_in = float(parts[3])
    except (ValueError, IndexError):
        continue 

    # Route based on the boundary condition
    if tauA850_in >= turned_off_threshold:
        csv_name = biexp_csv_name
    else:
        csv_name = normal_csv_name

    fit_path = os.path.join(sweep_dir, folder, csv_name)
    
    if not os.path.exists(fit_path):
        print(f"  [!] Skipping {folder} - {csv_name} not found.")
        continue

    # Load and process the long format file
    df_fit = pd.read_csv(fit_path).set_index('ROI')
    
    row_data = {
        'tauR_in': tauR_in,
        'tauA800_in': tauA800_in,
        'tauA850_in': tauA850_in
    }
    
    for roi in rois:
        roi_prefix = roi.replace(" ", "")
        
        for metric in metrics:
            col_name = f"{roi_prefix}_{metric}"
            row_data[col_name] = safe_extract(df_fit, roi, metric)
            
        # --- Timescale Ordering Constraint ---
        # If the sourced file used a biexponent model, force tau1 > tau2
        # This pushes the slow, growing timescale into the primary column
        if row_data[f"{roi_prefix}_fit_type"] == 'biexp':
            t1 = row_data[f"{roi_prefix}_tau1"]
            t2 = row_data[f"{roi_prefix}_tau2"]
            
            if pd.notna(t1) and pd.notna(t2) and t1 < t2:
                row_data[f"{roi_prefix}_tau1"], row_data[f"{roi_prefix}_tau2"] = t2, t1
                
                # Swap amplitudes to maintain parameter matching
                a1 = row_data[f"{roi_prefix}_A1"]
                a2 = row_data[f"{roi_prefix}_A2"]
                row_data[f"{roi_prefix}_A1"], row_data[f"{roi_prefix}_A2"] = a2, a1
    
    master_data.append(row_data)

# --- Compile and Save ---
if len(master_data) == 0:
    print("\n[!] Error: No data collected.")
else:
    df_master = pd.DataFrame(master_data)
    df_master = df_master.sort_values(by=['tauR_in', 'tauA800_in', 'tauA850_in']).reset_index(drop=True)
    df_master.to_csv(output_file, index=False)
    print(f"\n=== Extraction Complete ===")
    print(f"Successfully processed {len(df_master)} parameter combinations.")
    print(f"Data saved to: {output_file}")