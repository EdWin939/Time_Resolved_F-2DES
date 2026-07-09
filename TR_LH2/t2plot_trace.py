import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set up the parser
parser = argparse.ArgumentParser(description="Plot time-dependent data")
parser.add_argument('--t4', type=str, required=True, help="Detection time t4")
parser.add_argument('--norm', action='store_true', help="Whether to normalize the data by fitted asymptote(default: True)")
args = parser.parse_args()

# 1. Construct the directory path internally
outdir = f"t2variation/run_t4_{args.t4}"

# 2. Convert to a float for the math/title later
t4_numeric = float(args.t4)

print(f"Loading data from {outdir} to plot normalized data for t4={t4_numeric} ps...")

# ===================== Plot Configuration =======================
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

# Load Data
evolution_path = os.path.join(outdir, 'peak_evolution.csv')
fit_params_path = os.path.join(outdir, 'fitted_parameters_exp.csv')
t4_path = os.path.join(outdir, 'Waitingtime.dat')

dfFD = pd.read_csv(evolution_path)
df_params = pd.read_csv(fit_params_path).set_index('ROI')
t4_times = np.loadtxt(t4_path, dtype=float)

norm_raw=('Normalized' if args.norm else 'Raw')
# ===================== Plotting Loop =======================
for scale_type in ['linear']:
    
    fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
    (ax1, ax2), (ax3, ax4) = axs

    t_smooth = np.linspace(0, t4_times.max(), 500)

    def plot_region(ax, roi_name, color, title):
        # 1. Grab the asymptote (C) FIRST to use as the normalization factor
        norm_factor = 1.0 # Fallback if fitting failed
        if roi_name in df_params.index:
            C = df_params.loc[roi_name, 'C']
            # Divide by abs(C) to keep values negative but scale the asymptote to -1.
            # (If you prefer the asymptotes to be exactly +1, just use norm_factor = C)
            if args.norm:
                norm_factor = abs(C)
        
            
        # 2. Scatter the NORMALIZED raw simulation data
        ax.scatter(dfFD["time_ps"], dfFD[roi_name] / norm_factor, color=color, label='Simulation', zorder=5)
        
        # 3. Plot the NORMALIZED fit lines
        if roi_name in df_params.index:
            fit_type = df_params.loc[roi_name, 'fit_type']
            max_val = df_params.loc[roi_name, 'max_val']
            t_max = df_params.loc[roi_name, 't_max']
            
            if fit_type == 'biexp':
                A1, tau1 = df_params.loc[roi_name, 'A1'], df_params.loc[roi_name, 'tau1']
                A2, tau2 = df_params.loc[roi_name, 'A2'], df_params.loc[roi_name, 'tau2']
                
                # Reconstruct the original line, then divide by the normalization factor
                fit_line = A1 * np.exp(-t_smooth / tau1) + A2 * np.exp(-t_smooth / tau2) + C
                norm_fit_line = fit_line / norm_factor
                
                label_text = f'Fit ($\\tau_1$={tau1:.1f}, $\\tau_2$={tau2:.1f})'
                ax.plot(t_smooth, norm_fit_line, '-', color=color, label=label_text, zorder=4)
                
            elif fit_type in ['exp', 'exp_raw', 'single_exp']:
                A = df_params.loc[roi_name, 'A']
                tau = df_params.loc[roi_name, 'tau']
                
                # Reconstruct the original line, then divide by the normalization factor
                fit_line = A * np.exp(-t_smooth / tau) + C
                norm_fit_line = fit_line / norm_factor
                
                ax.plot(t_smooth, norm_fit_line, '-', color=color, label=f'Fit ($\\tau$={tau:.1f} fs)', zorder=4)
                
            elif fit_type == 'reference':
                # Normalizing a fixed reference line
                ax.axhline(C / norm_factor, color=color, linestyle='-', label=f'Reference (Asymptote)', zorder=4)
                
        ax.set_title(title)
        ax.legend()
        if args.norm:
            ax.set_ylim(top=0.1,bottom=min(-1.1,min(dfFD[roi_name] / norm_factor)))
    # Apply to the 4 regions
    plot_region(ax1, "Upper Cross", "blue", "Upper Cross Peak")
    plot_region(ax2, "Upper Diagonal", "magenta", "Upper Diagonal Peak")
    plot_region(ax3, "Lower Diagonal", "orange", "Lower Diagonal Peak")
    plot_region(ax4, "Lower Cross", "forestgreen", "Lower Cross Peak")

    # Global labels
    fig.text(0.5, 0.02, 'Waiting time $t_2$ (fs)', ha='center', fontsize=18)
    # Updated Y-axis label to reflect the normalization
    norm_insert = (' (Rel. to Asymptote)' if args.norm else '')
    fig.text(0.02, 0.5, f'{norm_raw} Amplitude{norm_insert}', va='center', rotation='vertical', fontsize=18)
    
    # fig.suptitle(f"Normalized FD-2DES detection for t4 = {t4_numeric} ps", fontsize=16)
    plt.tight_layout(rect=[0.05, 0.05, 1, 1]) 

    # Saved with a new suffix so it doesn't overwrite your raw plot
    plot_path = os.path.join(outdir, f"RF-4peaks_{norm_raw}_{scale_type}.pdf")
    plt.savefig(plot_path,format='pdf', dpi=400, bbox_inches='tight')
    print(f"Saved {norm_raw} {scale_type} plot to {plot_path}")
    
    plt.close(fig)

print("All plotting complete!")