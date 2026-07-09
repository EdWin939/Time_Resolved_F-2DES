import argparse
import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# Set up the parser
parser = argparse.ArgumentParser(description="Fit time-dependent data from 2D spectra")
parser.add_argument('--outdir', type=str, required=True, help="Input/Output directory")
args = parser.parse_args()

print(f"Inputting from and saving to: {args.outdir}")

# --- Configuration ---
time_points = np.loadtxt(os.path.join(args.outdir, 'Waitingtime.dat'), dtype=str)

# Added 'fs' to match the files you moved in the bash script. 
# Change to "2D.par.{}.dat" if the 'fs' is not actually in the file name.
file_pattern = os.path.join(args.outdir, "2Ddats", "2D.par_{}fs.dat")

xmin1, xmin2 = 11520-100, 12350-50
ymin1, ymin2 = 11520-100, 12350-50
xlen, ylen = 300, 300

rois = {
    "Lower Diagonal": (xmin1, xmin1+xlen, ymin1, ymin1+ylen),
    "Upper Diagonal": (xmin2, xmin2+xlen, ymin2, ymin2+ylen),
    "Lower Cross":    (xmin2, xmin2+xlen, ymin1, ymin1+ylen),
    "Upper Cross":    (xmin1, xmin1+xlen, ymin2, ymin2+ylen)
}

# --- Processing Loop ---
def process_file(time_ps, rois):
    file_path = file_pattern.format(time_ps)
    results = {'time_ps': float(time_ps)}
    
    # Check if file exists and has data
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        for name in rois.keys():
            results[name] = np.nan
        return results

    try:
        data = np.loadtxt(file_path)
        dim = int(np.sqrt(len(data[:,0])))
        w1 = np.reshape(data[:,0], (dim,dim))
        w3 = np.reshape(data[:,1], (dim,dim))
        plotmap = np.reshape(data[:,3], (dim,dim))
        
        for name, (w1_min, w1_max, w3_min, w3_max) in rois.items():
            mask = (w1 >= w1_min) & (w1 <= w1_max) & (w3 >= w3_min) & (w3 <= w3_max)
            results[name] = np.sum(plotmap[mask])
    except Exception:
        for name in rois.keys():
            results[name] = np.nan
            
    return results

time_series = [process_file(t, rois) for t in time_points]
df = pd.DataFrame(time_series)

# --- CLEAN THE DATA ---
df = df.dropna()

# SAFETY CHECK: Prevent the zero-size array crash if no files loaded
if df.empty:
    print("CRITICAL ERROR: The DataFrame is empty. No files were successfully loaded.")
    print(f"Check if the files in {os.path.join(args.outdir, '2Ddats')} match the pattern: {file_pattern}")
    exit(1)

# Save Raw Evolution (No Normalization)
evolution_path = os.path.join(args.outdir, 'peak_evolution.csv')
df.to_csv(evolution_path, index=False)

# Re-extract the safe time points
t_data = df['time_ps'].values

# --- Fitting Math ---
# Strict Single Exponential Decay
def exponential_decay(t, A, tau, C):
    return A * np.exp(-t/tau) + C

extracted_params = []

for roi in rois.keys():
    print(f"Fitting data for {roi}...")
    y_data = df[roi].values 
    
    max_val = np.max(y_data)
    t_max = t_data[np.argmax(y_data)]
    
    try:
        # Standard guesses for exponential decay
        C_guess = y_data[-1]                     # Offset is roughly the final value
        A_guess = y_data[0] - y_data[-1]         # Amplitude is roughly the total change
        tau_guess = 2.0                          # Initial guess for time constant
        
        # Bounds: tau must be positive. A and C can be anything.
        params, _ = curve_fit(
            exponential_decay, t_data, y_data,
            p0=[A_guess, tau_guess, C_guess],
            bounds=([-np.inf, 0, -np.inf], [np.inf, np.inf, np.inf]),
            maxfev=50000
        )
        
        A, tau, C = params
        
        # --- PEAK/DIP FINDING LOGIC ---
        t_fine = np.linspace(t_data.min(), t_data.max(), 10000)
        y_fine = exponential_decay(t_fine, A, tau, C)
        
        if roi == "Lower Cross":
            fit_critical_val = np.min(y_fine)
            fit_t_critical = t_fine[np.argmin(y_fine)]
        else:
            fit_critical_val = np.max(y_fine)
            fit_t_critical = t_fine[np.argmax(y_fine)]
        
        extracted_params.append({
            'ROI': roi, 'fit_type': 'single_exp',
            'A': A, 'tau': tau, 'C': C,
            'max_val': fit_critical_val, 't_max': fit_t_critical
        })
    except Exception as e:
        print(f"Fit failed for {roi}: {str(e)}")
        extracted_params.append({
            'ROI': roi, 'fit_type': 'failed', 
            'A': np.nan, 'tau': np.nan, 'C': np.nan,
            'max_val': max_val, 't_max': t_max
        })

fit_df = pd.DataFrame(extracted_params)
fit_params_path = os.path.join(args.outdir, 'fitted_parameters_exp.csv')
fit_df.to_csv(fit_params_path, index=False)
print("\nExtraction and Fitting Complete!")