import copy
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# --- GLOBAL PRINT OPTIMIZATION ---
plt.rcParams.update({
    'font.size': 14,          
    'axes.titlesize': 16,     # Prominent panel titles
    'axes.labelsize': 14,     # Clear axis labels
    'xtick.labelsize': 12,    # Readable numbers
    'ytick.labelsize': 12,    
    'legend.fontsize': 11,    
    'lines.linewidth': 2.5,   
    'axes.linewidth': 1.5,    
})

# --- 1. CONFIGURATION ---
fixed_tauR = 10000.0
turned_off_val = 1000000.0
input_file = 'master_sweep_LD_zeroT2_16_06.csv'
output_plot = 'LowerDiagonal_MixedRegime_Heatmaps.pdf' # Updated to PDF for consistency

# Load the master data table
df = pd.read_csv(input_file)

# --- 2. DATA CLEANING & AXIS ROUTING ---
def clean_tau(x):
    if x > 1000: return 1000000.0
    if x < 0.01: return 0.0001
    return np.round(x, 2)

df['tauA800_in'] = df['tauA800_in'].apply(clean_tau)
df['tauA850_in'] = df['tauA850_in'].apply(clean_tau)

# Isolate the current parameter slice
df_fixed = df[df['tauR_in'] == fixed_tauR].copy()

# Set up a 1x2 subfigure grid using constrained layout
fig, axs = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)

# Standard label formatting for extreme boundaries
def format_label(val):
    if val >= turned_off_val: return "1000000.0"
    if val < 0.01: return "0.0001"
    return f"{val:.2f}"

# ==============================================================================
# PANEL 1: Lower Diagonal Decay Component (tau_decay)
# ==============================================================================
ax_decay = axs[1]
ax_decay.set_facecolor('#d3d3d3')  # Gray background highlights NaN cells

# Pivot data into matrix form
hm_decay = df_fixed.pivot(index='tauA800_in', columns='tauA850_in', values='LowerDiagonal_tau_decay')
hm_decay = hm_decay.sort_index(ascending=False)

# Calculate dynamic color boundaries for the active coupled space
coupled_max_1 = df_fixed[(df_fixed['tauA800_in'] < turned_off_val) & 
                         (df_fixed['tauA850_in'] < turned_off_val)]['LowerDiagonal_tau_decay'].max()
vmax_1 = np.ceil(coupled_max_1) if pd.notna(coupled_max_1) else None

# Copy and set up the colormap to match your other dashboards
cmap_decay = copy.copy(plt.get_cmap('viridis'))
cmap_decay.set_over('darkred')

# NON-NEGOTIABLE: fmt=".1f" for Decay
sns.heatmap(hm_decay.values, ax=ax_decay, annot=True, fmt=".1f", cmap=cmap_decay,
            vmin=0, vmax=vmax_1, linewidths=0.5, 
            xticklabels=[format_label(c) for c in hm_decay.columns], 
            yticklabels=[format_label(i) for i in hm_decay.index],
            cbar_kws={'extend': 'max', 'label': r'Decay Lifetime ($\tau_{UD}$) (ps)'},
            annot_kws={"size": 11})

ax_decay.tick_params(axis='y', rotation=0)
ax_decay.tick_params(axis='x', rotation=45)
ax_decay.set_title(r'Lower Diagonal Decay Component ($\tau_{UD}$)', fontsize=16)
ax_decay.set_xlabel(r'$\tau^{A}_{B850}$ (ps)', fontsize=15)
ax_decay.set_ylabel(r'$\tau^{A}_{B800}$ (ps)', fontsize=15)

# ==============================================================================
# PANEL 2: Lower Diagonal Rise Component (tau_rise)
# ==============================================================================
ax_rise = axs[0]
ax_rise.set_facecolor('#d3d3d3')  # Gray background highlights NaN cells

# Pivot data into matrix form
hm_rise = df_fixed.pivot(index='tauA800_in', columns='tauA850_in', values='LowerDiagonal_tau_rise')
hm_rise = hm_rise.sort_index(ascending=False)

# Calculate dynamic color boundaries for the active coupled space
coupled_max_2 = df_fixed[(df_fixed['tauA800_in'] < turned_off_val) & 
                         (df_fixed['tauA850_in'] < turned_off_val)]['LowerDiagonal_tau_rise'].max()
vmax_2 = np.ceil(coupled_max_2) if pd.notna(coupled_max_2) else None

# Copy and set up the colormap to match your other dashboards
cmap_rise = copy.copy(plt.get_cmap('viridis'))
cmap_rise.set_over('darkred')

# NON-NEGOTIABLE: fmt=".2f" for Rise
sns.heatmap(hm_rise.values, ax=ax_rise, annot=True, fmt=".2f", cmap=cmap_rise,
            vmin=0, vmax=vmax_2, linewidths=0.5, 
            xticklabels=[format_label(c) for c in hm_rise.columns], 
            yticklabels=[format_label(i) for i in hm_rise.index],
            cbar_kws={'extend': 'max', 'label': r'Rise Lifetime ($\tau_{LD}$) (ps)'},
            annot_kws={"size": 11})

ax_rise.tick_params(axis='y', rotation=0)
ax_rise.tick_params(axis='x', rotation=45)
ax_rise.set_title(r'Lower Diagonal Rise Component ($\tau_{LD}$)', fontsize=16)
ax_rise.set_xlabel(r'$\tau^{A}_{B850}$ (ps)', fontsize=15)
ax_rise.set_ylabel(r'$\tau^{A}_{B800}$ (ps)', fontsize=15)

# ==============================================================================
# RENDER AND SAVE
# ==============================================================================
# plt.tight_layout() is removed because constrained_layout=True is handling it
plt.savefig(output_plot, format='pdf', dpi=300)
print(f"Mixed-regime heatmaps successfully generated and saved to: {output_plot}")