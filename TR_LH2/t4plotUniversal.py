import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. PARSER SETUP
# ==========================================
parser = argparse.ArgumentParser(description="Plot time-dependent data from fitted parameters")
# We now ask for the specific CSV file instead of the broad directory
parser.add_argument('--fit_file', type=str, required=True, 
                    help="Path to the fitted_parameters_*.csv file")
args = parser.parse_args()

# --- Auto-Detect Configuration from Filename ---
# 1. Extract the directory where the file lives
outdir = os.path.dirname(os.path.abspath(args.fit_file))
# 2. Get just the name of the file (e.g., 'fitted_parameters_monoexp_raw.csv')
filename = os.path.basename(args.fit_file)

# 3. Determine if this was a "raw" fit by checking the filename string
is_raw = "_raw" in filename

# 4. Extract the core suffix (e.g., 'monoexp_raw', 'default_weighted') to append to our output plots
suffix = filename.replace("fitted_parameters_", "").replace(".csv", "")

print(f"Loading data from {outdir}...")
print(f"Detected configuration -> Raw Data: {is_raw}, Fit Profile: {suffix}")

# ===================== Plot Configuration =======================
plt.rcParams.update({
    'axes.linewidth': 2, 
    'xtick.major.size': 8, 'ytick.major.size': 8,
    'xtick.major.width': 2, 'ytick.major.width': 2,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    
    # --- GLOBAL FONT UPDATES ---
    'font.size': 14,          
    'axes.titlesize': 18,     
    'axes.labelsize': 18,     
    'xtick.labelsize': 16,    
    'ytick.labelsize': 16,    
    'legend.fontsize': 15,    

    # --- NEW: LINE AND MARKER SIZES ---
    'lines.linewidth': 3,     # Thickness of the fit lines (Default is 1.5)
    'lines.markersize': 8,    # Size of the scatter points (Default is 6.0)
})

# ==========================================
# 2. FILE LOADING
# ==========================================
# Automatically route to the correct evolution file
evolution_filename = 'peak_evolution_raw.csv' if is_raw else 'peak_evolution.csv'
evolution_path = os.path.join(outdir, evolution_filename)
t4_path = os.path.join(outdir, 't4s.txt')

dfFD = pd.read_csv(evolution_path)
df_params = pd.read_csv(args.fit_file).set_index('ROI')
t4_times = np.loadtxt(t4_path, dtype=float)

# ===================== Plotting Loop =======================
for scale_type in ['linear', 'logX', 'loglog']:
    
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharex=True)
    (ax1, ax2), (ax3, ax4) = axs

    if scale_type in ['logX', 'loglog']:
        t_smooth = np.logspace(np.log10(t4_times[t4_times > 0].min()), np.log10(t4_times.max()), 500)
    else:
        t_smooth = np.linspace(0, t4_times.max(), 500)

    def plot_region(ax, roi_name, color, title):
        # Scatter the raw simulation data
        ax.scatter(dfFD["time_ps"], dfFD[roi_name], color=color, label='Simulation', zorder=5)
        
        if roi_name in df_params.index:
            fit_type = df_params.loc[roi_name, 'fit_type']
            
            if fit_type == 'biexp':
                A1, tau1 = df_params.loc[roi_name, 'A1'], df_params.loc[roi_name, 'tau1']
                A2, tau2 = df_params.loc[roi_name, 'A2'], df_params.loc[roi_name, 'tau2']
                C = df_params.loc[roi_name, 'C']
                
                fit_line = A1 * np.exp(-t_smooth / tau1) + A2 * np.exp(-t_smooth / tau2) + C
                ax.plot(t_smooth, fit_line, '-', color=color, label=f'Fit ($\\tau_1$={tau1:.1f} ps,\n $\\tau_2$={tau2:.1f} ps)', zorder=4)
                
            elif fit_type in ['exp', 'monoexp', 'exp_raw']: # Added monoexp to catch the new naming scheme
                A, tau, C = df_params.loc[roi_name, 'A1'], df_params.loc[roi_name, 'tau1'], df_params.loc[roi_name, 'C']
                
                fit_line = A * np.exp(-t_smooth / tau) + C
                cros = ''
                if not is_raw:
                    cros = ('_{UC}' if roi_name == 'Upper Cross' else '') 
                    if roi_name == 'Lower Cross':
                        cros = '_{LC}'
                ax.plot(t_smooth, fit_line, '-', color=color, label=f'Fit ($\\tau{cros}$={tau:.1f} ps)', zorder=4)
                
            elif fit_type == 'reference':
                C = df_params.loc[roi_name, 'C']
                ax.axhline(C, color=color, linestyle='-', label=f'Reference (Fixed at {C:.1f})', zorder=4)
                
        # Title and Legend (Stripped the local fontsize so the global rcParams take over)
        ax.set_title(title)
        ax.legend()
        
        if scale_type in ['logX', 'loglog']:
            ax.set_xscale('log') 
            
        if scale_type == 'loglog':
            ax.set_yscale('log')

    # Apply to the 4 regions
    plot_region(ax1, "Upper Cross", "blue", "Upper Cross Peak")
    plot_region(ax2, "Upper Diagonal", "magenta", "Upper Diagonal Peak")
    plot_region(ax3, "Lower Diagonal", "orange", "Lower Diagonal Peak")
    plot_region(ax4, "Lower Cross", "forestgreen", "Lower Cross Peak")

    # Global labels (Cleaned up font sizes to rely on rcParams)
    fig.text(0.5, 0.02, 'Waiting time $t_4$ (ps)', ha='center', fontsize=22)
    # Dynamic Y-axis label based on if it was normalized or raw
    y_label = 'Raw Integrated Amplitude (arb. u.)' if is_raw else 'Normalized Amplitude (Rel. to Upper Diag.)'
    fig.text(0.02, 0.5, y_label, va='center', rotation='vertical',fontsize=22)

    plt.tight_layout(rect=[0.05, 0.05, 1, 1]) 

    # Construct the final dynamic output name (e.g. RF-4peaks_monoexp_raw_logX.pdf)
    plot_filename = f"RF-4peaks_{suffix}_{scale_type}.pdf"
    plot_path = os.path.join(outdir, plot_filename)
    
    plt.savefig(plot_path, format='pdf', dpi=300)
    print(f"Saved {scale_type} plot to {plot_filename}")
    
    plt.close(fig)

print("All plotting complete!")