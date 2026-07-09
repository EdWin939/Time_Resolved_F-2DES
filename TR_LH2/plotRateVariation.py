import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

plt.rcParams.update({
    'axes.linewidth': 2, 
    'xtick.major.size': 8, 'ytick.major.size': 8,
    'xtick.major.width': 2, 'ytick.major.width': 2,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    
    # --- NEW GLOBAL FONT UPDATES ---
    'font.size': 14,          # Scales the base font size for everything
    'axes.titlesize': 18,     # Font size of individual subplot titles
    'axes.labelsize': 18,     # Font size of x and y labels
    'xtick.labelsize': 16,    # Font size of the x-axis numbers
    'ytick.labelsize': 16,    # Font size of the y-axis numbers
    'legend.fontsize': 16,    # Font size of the text inside the box
})

# --- 1. CONFIGURATION ---
rate_scales_file = "inputs/rate_scales.txt"
base_dir = "rate_variation"
output_plot = "Rate_Scaling_Timescale_Grid_recip.pdf"

# Verify scale file exists
if not os.path.exists(rate_scales_file):
    print(f"ERROR: {rate_scales_file} not found in current directory.")
    exit(1)

# Read the scales from file
with open(rate_scales_file, 'r') as f:
    scales = [line.strip() for line in f if line.strip()]

extracted_data = []

print(f"Aggregating data across {len(scales)} scaling factors...")

# ==============================================================================
# 2. DATA AGGREGATION LOOP
# ==============================================================================
for scale_str in scales:
    folder_name = f"scale_{scale_str}"
    fit_path = os.path.join(base_dir, folder_name, "fitted_parameters_scaled.csv")
    
    if not os.path.exists(fit_path):
        print(f"  [!] Skipping scale {scale_str} - fitted_parameters_scaled.csv not found.")
        continue
        
    try:
        df_fit = pd.read_csv(fit_path).set_index('ROI')
        
        tau_upper_cross = df_fit.loc['Upper Cross', 'tau1'] if 'Upper Cross' in df_fit.index else np.nan
        tau_lower_cross = df_fit.loc['Lower Cross', 'tau1'] if 'Lower Cross' in df_fit.index else np.nan
        
        tau_ld_rise = np.nan
        tau_ld_decay = np.nan
        
        if 'Lower Diagonal' in df_fit.index:
            fit_type = df_fit.loc['Lower Diagonal', 'fit_type']
            
            if fit_type == 'biexp':
                t1 = df_fit.loc['Lower Diagonal', 'tau1']
                t2 = df_fit.loc['Lower Diagonal', 'tau2']
                a1 = df_fit.loc['Lower Diagonal', 'A1']
                
                if pd.notna(a1) and a1 < 0:
                    tau_ld_rise, tau_ld_decay = t1, t2
                else:
                    tau_ld_rise, tau_ld_decay = t2, t1
            
            elif fit_type == 'exp':
                t1 = df_fit.loc['Lower Diagonal', 'tau1']
                a1 = df_fit.loc['Lower Diagonal', 'A1']
                if pd.notna(a1) and a1 < 0:
                    tau_ld_rise, tau_ld_decay = t1, np.nan
                else:
                    tau_ld_decay, tau_ld_decay = np.nan, t1

        extracted_data.append({
            'scale': float(scale_str),
            'upper_cross': tau_upper_cross,
            'lower_cross': tau_lower_cross,
            'ld_rise': tau_ld_rise,
            'ld_decay': tau_ld_decay
        })
        
    except Exception as e:
        print(f"  [!] Failed parsing data for scale {scale_str}: {str(e)}")

# Compile data into a DataFrame
df_master = pd.DataFrame(extracted_data)

# Calculate the actual Time Scaling Factor (x = 1 / rate_scale)
df_master['time_scale'] = 1.0 / df_master['scale']

# Sort monotonically by time_scale so line plots draw smoothly left-to-right
df_master = df_master.sort_values('time_scale').reset_index(drop=True)

if df_master.empty:
    print("ERROR: No valid data points could be collected. Exiting.")
    exit(1)

# ==============================================================================
# 3. MATHEMATICAL POWER-LAW FIT DEFINITION
# ==============================================================================
def power_law(x, A, a):
    return A * np.power(x, a)

# ==============================================================================
# 4. 2x2 GRID PLOTTING WITH BOUNDED FITS
# ==============================================================================
fig, axs = plt.subplots(2, 2, figsize=(14, 11), sharex=True)
(ax_uc, ax_ud), (ax_ld, ax_lc) = axs

# Global configuration variables
x_vals = df_master['time_scale']

def style_panel(ax, y_col, color, title, ylabel):
    y_vals = df_master[y_col]
    
    # Clean out any NaNs so they don't break the optimization engine
    valid_mask = pd.notna(x_vals) & pd.notna(y_vals)
    x_clean = x_vals[valid_mask]
    y_clean = y_vals[valid_mask]
    
    # Plot the raw simulation markers
    ax.scatter(x_clean, y_clean, color=color, s=90, marker='o', zorder=3, label='Simulation')
    
    # Run the bounded power-law optimizer if we have enough points
    if len(x_clean) >= 2 and y_col!='ld_rise':  # Skip fitting for ld_rise 
        try:
            # Guesses: A = value at baseline, a = 0.5
            p0 = [y_clean.iloc[0], 0.5]
            # Constraints: A must be positive, a is strictly bounded between 0 and 1
            bounds = ([0.0, 0.0], [np.inf, 1.0])
            
            params, _ = curve_fit(power_law, x_clean, y_clean, p0=p0, bounds=bounds, maxfev=20000)
            A_fit, a_fit = params
            
            # Generate a smooth curve line using the fitted variables
            x_fine = np.linspace(x_clean.min(), x_clean.max(), 200)
            y_fine = power_law(x_fine, A_fit, a_fit)
            
            label_str = f'Fit: $A \\cdot x^a$\n$A$ = {A_fit:.2f}\n$a$ = {a_fit:.3f}'
            ax.plot(x_fine, y_fine, color=color, linestyle='--', linewidth=3, zorder=2, label=label_str)
            
        except Exception as e:
            ax.plot(x_clean, y_clean, color=color, linestyle=':', alpha=0.5, label='Fit Failed')
    
    ax.set_xscale('log')
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=16)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=16, loc='upper left')

# Top Left Slot: Upper Cross Peak Timescale
style_panel(ax_uc, 'upper_cross', 'blue', 'Upper Cross Peak', 'Rise Lifetime (ps)')

# Top Right Slot: Upper Diagonal Position -> Lower Diagonal Decay component
style_panel(ax_ud, 'ld_decay', 'magenta', 'Upper Diagonal Position\n(Lower Diagonal Decay component)', 'Decay Lifetime (ps)')

# Bottom Left Slot: Lower Diagonal Position -> Lower Diagonal Rise component
style_panel(ax_ld, 'ld_rise', 'orange', 'Lower Diagonal Position\n(Lower Diagonal Rise component)', 'Rise Lifetime (ps)')

# Bottom Right Slot: Lower Cross Peak Timescale
style_panel(ax_lc, 'lower_cross', 'forestgreen', 'Lower Cross Peak', 'Rise Lifetime (ps)')

# Apply global X labels to the bottom row panels
ax_ld.set_xlabel('Time Scaling Factor (1 / Rate Matrix scaling)', fontsize=16)
ax_lc.set_xlabel('Time Scaling Factor (1 / Rate Matrix scaling)', fontsize=16)

# Global layout adjustments
plt.tight_layout()

# Save figure out securely
plt.savefig(output_plot,format='pdf', dpi=300, bbox_inches='tight')
print(f"\n=== Plot Generation Complete ===")
print(f"Timescale coordinate grid saved successfully to: {output_plot}")