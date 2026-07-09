import os
import pandas as pd
import numpy as np

# --- CONFIGURATION ---
sweep_dir = "zero_t2_sweeps"
output_file = "master_sweep_LD_zeroT2_16_06.csv"

# The 7 folders that fail to fit nicely under either model
blacklist = [
    "params_10000.0000_0.0001_1.2927",
    "params_10000.0000_0.0001_2.7850",
    "params_10000.0000_0.0001_6.0000",
    "params_10000.0000_0.0600_2.7850",
    "params_10000.0000_0.0600_6.0000",
    "params_10000.0000_0.1293_6.0000",  
]

master_data = []
rois = ["Upper Cross", "Lower Cross", "Lower Diagonal", "Upper Diagonal"]

print(f"Scanning '{sweep_dir}' for dual-source aggregation...")

for folder in os.listdir(sweep_dir):
    if not folder.startswith("params_"):
        continue
        
    parts = folder.split('_')
    try:
        tauR_in = float(parts[1])
        tauA800_in = float(parts[2])
        tauA850_in = float(parts[3])
    except (ValueError, IndexError):
        continue 

    # Paths to both available fit files
    bi_path = os.path.join(sweep_dir, folder, "fitted_parameters.csv")
    mono_path = os.path.join(sweep_dir, folder, "fitted_parameters_monoexp.csv")
    
    # Ensure at least the primary file exists
    if not os.path.exists(bi_path):
        continue

    # Load dataframes safely
    df_bi = pd.read_csv(bi_path).set_index('ROI')
    df_mono = pd.read_csv(mono_path).set_index('ROI') if os.path.exists(mono_path) else None

    # Determine if this folder is in an extreme annihilation boundary condition
    # tauA850 = 0.0001 (0) or tauA850 = 1000000.0 (inf)
    is_extreme_regime = (tauA850_in < 0.01) or (tauA850_in > 100000.0)

    row_data = {
        'tauR_in': tauR_in,
        'tauA800_in': tauA800_in,
        'tauA850_in': tauA850_in,
        'folder_name': folder
    }

    for roi in rois:
        prefix = roi.replace(" ", "")
        
        # Guard: Check Blacklist or global failures
        if folder in blacklist or roi not in df_bi.index or df_bi.loc[roi, 'fit_type'] == 'failed':
            row_data[f"{prefix}_fit_type"] = "failed_or_dropped"
            row_data[f"{prefix}_tau_decay"] = np.nan
            row_data[f"{prefix}_tau_rise"] = np.nan
            continue

        # DUAL-SOURCE ROUTING RULE: 
        # Force Lower Diagonal to read from mono-exponential file at the limits
        if roi == "Lower Diagonal" and is_extreme_regime and df_mono is not None and roi in df_mono.index:
            df_source = df_mono
        else:
            df_source = df_bi

        fit_type = df_source.loc[roi, 'fit_type']
        row_data[f"{prefix}_fit_type"] = fit_type

        # --- PROCESS AS SINGLE EXPONENTIAL ---
        if fit_type == 'exp':
            t1 = df_source.loc[roi, 'tau1']
            a1 = df_source.loc[roi, 'A1']

            if pd.notna(a1) and a1 < 0:
                row_data[f"{prefix}_tau_rise"] = t1
                row_data[f"{prefix}_tau_decay"] = np.nan
            else:
                row_data[f"{prefix}_tau_decay"] = t1
                row_data[f"{prefix}_tau_rise"] = np.nan

        # --- PROCESS AS BI-EXPONENTIAL ---
        elif fit_type == 'biexp':
            t1 = df_source.loc[roi, 'tau1']
            t2 = df_source.loc[roi, 'tau2']
            a1 = df_source.loc[roi, 'A1']
            a2 = df_source.loc[roi, 'A2']

            if pd.notna(a1) and a1 < 0:
                tau_rise, tau_decay = t1, t2
            else:
                tau_rise, tau_decay = t2, t1

            # Filter out exploding ghost values
            if pd.notna(tau_decay) and tau_decay > 20000.0: tau_decay = np.nan
            if pd.notna(tau_rise) and tau_rise > 20000.0: tau_rise = np.nan

            row_data[f"{prefix}_tau_decay"] = tau_decay
            row_data[f"{prefix}_tau_rise"] = tau_rise

    master_data.append(row_data)

# Save out the cleanly stitched Master Sweep
df_master = pd.DataFrame(master_data)
df_master = df_master.sort_values(by=['tauR_in', 'tauA800_in', 'tauA850_in']).reset_index(drop=True)
df_master.to_csv(output_file, index=False)
print(f"Aggregated file successfully written to: {output_file}")