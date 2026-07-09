import argparse
import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# ==========================================
# 1. PARSER SETUP
# ==========================================
parser = argparse.ArgumentParser(description="Fit time-dependent data (Unscaled Models)")
parser.add_argument('--outdir', type=str, required=True, help="Input/Output directory")

parser.add_argument('--raw', action='store_true', 
                    help="If provided, skips Upper Diagonal normalization and adds _raw to outputs.")
parser.add_argument('--fit_model', type=str, choices=['default', 'monoexp', 'biexp'], default='default', 
                    help="Choose fitting strategy: 'default' (mix), 'monoexp' (all single), or 'biexp' (all bi-exp).")
parser.add_argument('--weighted', action='store_true', 
                    help="If provided, performs weighted least-squares fitting and adds _weighted to outputs.")

args = parser.parse_args()

print(f"Inputting from and saving fits to: {args.outdir}")
print(f"Configuration -> Normalization: {'OFF (Raw)' if args.raw else 'ON'}, Fit Model: {args.fit_model}, Weighted: {args.weighted}")

# --- Configuration ---
time_points = np.loadtxt(os.path.join(args.outdir, 't4s.txt'), dtype=str)
file_pattern = os.path.join(args.outdir, "2Ddats", "2D.par.{}.dat")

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
    
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        for name in rois.keys(): results[name] = np.nan
        return results

    try:
        data = np.loadtxt(file_path)
        dim = int(np.sqrt(len(data[:,0])))
        w1, w3, plotmap = np.reshape(data[:,0], (dim,dim)), np.reshape(data[:,1], (dim,dim)), np.reshape(data[:,3], (dim,dim))
        
        for name, (w1_min, w1_max, w3_min, w3_max) in rois.items():
            mask = (w1 >= w1_min) & (w1 <= w1_max) & (w3 >= w3_min) & (w3 <= w3_max)
            results[name] = np.sum(plotmap[mask])
    except Exception:
        for name in rois.keys(): results[name] = np.nan
    return results

df = pd.DataFrame([process_file(t, rois) for t in time_points]).dropna()

# ==========================================
# 2. NORMALIZATION ROUTER
# ==========================================
if not args.raw:
    ref_data = df["Upper Diagonal"].copy()
    for roi in rois.keys():
        df[roi] = df[roi] / ref_data

df = df.replace([np.inf, -np.inf], np.nan).dropna()

evo_filename = 'peak_evolution_raw.csv' if args.raw else 'peak_evolution.csv'
df.to_csv(os.path.join(args.outdir, evo_filename), index=False)

t_data = df['time_ps'].values

# --- Fitting Math Models ---
def exponential_decay(t, A, tau, C):
    return A * np.exp(-t/tau) + C

def biexponential(t, A1, tau1, A2, tau2, C):
    return A1 * np.exp(-t/tau1) + A2 * np.exp(-t/tau2) + C

extracted_params = []

# ==========================================
# 3. FIT ROUTER
# ==========================================
for roi in rois.keys():
    print(f"Fitting {roi}...")
    y_data = df[roi].values 
    max_val, min_val = np.max(y_data), np.min(y_data)
    t_max = t_data[np.argmax(y_data)]
    t_fine = np.linspace(t_data.min(), t_data.max(), 10000)
    
    # If not raw, skip Upper Diagonal
    if not args.raw and roi == "Upper Diagonal":
        extracted_params.append({'ROI': roi, 'fit_type': 'reference', 'A1': 0, 'tau1': 0, 'A2': 0, 'tau2': 0, 'C': 1.0, 'max_val': 1.0, 't_max': 0.0})
        continue

    # Determine Model based on parser
    use_biexp = False
    if args.fit_model == 'biexp':
        use_biexp = True
    elif args.fit_model == 'default' and roi == "Lower Diagonal":
        use_biexp = True

    try:
        C_guess = y_data[-1]
        sigma_array = np.sqrt(np.abs(y_data)) + 1e-8 if args.weighted else None
        
        if use_biexp:
            # --- ORIGINAL BI-EXPONENTIAL FITTING BLOCK ---
            A1_guess = -abs(y_data[0] - min_val) 
            tau1_guess = 2.0     
            A2_guess = abs(y_data[-1] - min_val) 
            tau2_guess = 500.0  
            
            params, _ = curve_fit(
                biexponential, t_data, y_data,
                p0=[A1_guess, tau1_guess, A2_guess, tau2_guess, C_guess],
                bounds=([-np.inf, 0, 0, 0, -np.inf], [0, np.inf, np.inf, np.inf, np.inf]),
                sigma=sigma_array, absolute_sigma=False,
                maxfev=50000
            )
            A1, tau1, A2, tau2, C = params
            
            # Sort timescales to keep the output consistent
            if tau1 > tau2:
                tau1, tau2 = tau2, tau1
                A1, A2 = A2, A1
                
            y_fine = biexponential(t_fine, A1, tau1, A2, tau2, C)
            extracted_params.append({
                'ROI': roi, 'fit_type': 'biexp', 
                'A1': A1, 'tau1': tau1, 'A2': A2, 'tau2': tau2, 'C': C, 
                'max_val': np.max(y_fine), 't_max': t_fine[np.argmax(y_fine)]
            })

        else:
            # --- ORIGINAL SINGLE EXPONENTIAL FITTING BLOCK ---
            A_guess = y_data[0] - C_guess
            tau_guess = 2.0     
            
            params, _ = curve_fit(
                exponential_decay, t_data, y_data, 
                p0=[A_guess, tau_guess, C_guess], 
                sigma=sigma_array, absolute_sigma=False,
                maxfev=50000
            )
            A, tau, C = params
            
            y_fine = exponential_decay(t_fine, A, tau, C)
            fit_critical_val = np.min(y_fine) if roi == "Lower Cross" else np.max(y_fine)
            fit_t_critical = t_fine[np.argmin(y_fine)] if roi == "Lower Cross" else t_fine[np.argmax(y_fine)]
            
            extracted_params.append({
                'ROI': roi, 'fit_type': 'exp', 
                'A1': A, 'tau1': tau, 'A2': 0.0, 'tau2': 0.0, 'C': C, 
                'max_val': fit_critical_val, 't_max': fit_t_critical
            })
            
    except Exception as e:
        print(f"Fit failed for {roi}: {str(e)}")
        extracted_params.append({'ROI': roi, 'fit_type': 'failed', 'max_val': max_val, 't_max': t_max})

# ==========================================
# 4. FILE SAVING ROUTER
# ==========================================
fit_df = pd.DataFrame(extracted_params)

raw_suffix = "_raw" if args.raw else ""
weight_suffix = "_weighted" if args.weighted else ""

fit_params_filename = f"fitted_parameters_{args.fit_model}{raw_suffix}{weight_suffix}.csv"
fit_params_path = os.path.join(args.outdir, fit_params_filename)

fit_df.to_csv(fit_params_path, index=False)
print(f"\nExtraction and Fitting Complete! Parameters saved to: {fit_params_filename}")