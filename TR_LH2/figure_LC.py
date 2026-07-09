import sys
import copy
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.optimize import curve_fit

# --- GLOBAL PRINT OPTIMIZATION ---
plt.rcParams.update({
    'font.size': 14,          
    'axes.titlesize': 16,     # Prominent panel titles
    'axes.labelsize': 14,     # Clear axis labels
    'xtick.labelsize': 12,    # Readable numbers
    'ytick.labelsize': 12,    
    'legend.fontsize': 11,    # Slightly smaller to fit inside panels
    'lines.linewidth': 2.5,   # Thicker lines to survive printing
    'axes.linewidth': 1.5,    # Thicker panel borders
})

# --- 1. CONFIGURATION ---
target_peak_col = 'LowerCross_tau1'
target_peak_name = 'Lower Cross Peak'

fixed_tauR = 10000.0
turned_off_val = 1000000.0

df = pd.read_csv('master_sweep_LC_zeroT2_10_06.csv')

# --- 2. DATA CLEANING ---
def clean_tau(x):
    if x > 1000: return 1000000.0
    if x < 0.01: return 0.0001
    return np.round(x, 2)

df['tauA800_in'] = df['tauA800_in'].apply(clean_tau)
df['tauA850_in'] = df['tauA850_in'].apply(clean_tau)

df_fixed = df[df['tauR_in'] == fixed_tauR].copy()

# Mathematical equations for trend lines
def power(x, A, a):
    return A * np.power(x, a)

def sigmoid_log(x, y_max, K, n, C):
    return y_max / (1 + (K / x)**n) + C

def sigmoid_decreasing(x, A, K, n, C):
    with np.errstate(over='ignore', invalid='ignore'):
        val = np.power(x / K, n)
        return A / (1.0 + val) + C

# Set up the 2x2 grid
fig, axs = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)

# ==============================================================================
# PANEL A: The Out-of-Bounds Heatmap (Top Left)
# ==============================================================================
ax_hm = axs[0, 0]

hm_df = df_fixed.pivot(index='tauA800_in', columns='tauA850_in', values=target_peak_col)
hm_df = hm_df.sort_index(ascending=False)

coupled_max = df_fixed[(df_fixed['tauA800_in'] < turned_off_val) & (df_fixed['tauA850_in'] < turned_off_val)][target_peak_col].max()
vmax_cap = np.ceil(coupled_max)

my_cmap = copy.copy(plt.get_cmap('viridis'))
my_cmap.set_over('darkred')

def format_label(val):
    if val >= turned_off_val: return "1000000.0"
    if val < 0.01: return "0.0001"
    return f"{val:.2f}"

x_labels = [format_label(val) for val in hm_df.columns]
y_labels = [format_label(val) for val in hm_df.index]

sns.heatmap(hm_df.values, ax=ax_hm, annot=True, fmt=".1f", cmap=my_cmap,
            vmin=0, vmax=vmax_cap, linewidths=0.5, 
            xticklabels=x_labels, yticklabels=y_labels,
            cbar_kws={'extend': 'max', 'label': 'Transfer Time (ps)'},
            annot_kws={"size": 11})

ax_hm.tick_params(axis='y', rotation=0)
ax_hm.tick_params(axis='x', rotation=45)
ax_hm.set_title(f'{target_peak_name} Annihilation Parameter Space', fontsize=16)
ax_hm.set_xlabel(r'$\tau^{A}_{B850}$ (ps)', fontsize=15)
ax_hm.set_ylabel(r'$\tau^{A}_{B800}$ (ps)', fontsize=15)

# ==============================================================================
# PANEL B: tauA850 dependence w/ Fits (ALL tauA800, including turned off)
# ==============================================================================
ax_850 = axs[0, 1]

tau800_vals = sorted(df_fixed['tauA800_in'].unique())
colors_b = plt.cm.plasma(np.linspace(0, 0.9, len(tau800_vals)))

for j, t800 in enumerate(tau800_vals):
    df_to_plot = df_fixed[df_fixed['tauA800_in'] == t800].sort_values('tauA850_in')
    df_to_plot = df_to_plot[df_to_plot['tauA850_in'] < turned_off_val]
    
    if df_to_plot.empty: continue

    x_data = df_to_plot['tauA850_in']
    y_data = df_to_plot[target_peak_col]
    
    ax_850.scatter(x_data, y_data, s=60, color=colors_b[j], marker='o')

    try:
        params, _ = curve_fit(power, x_data, y_data, p0=[1, 0.5], bounds=[(-np.inf, 0), (np.inf, 1)], maxfev=10000)
        x_fit = np.linspace(x_data.min(), x_data.max(), 100)
        y_fit = power(x_fit, *params)
        
        linestyle = '--' if t800 >= turned_off_val else '-'
        label_str = f"$\\tau^{{A}}_{{B800}}$={format_label(t800)}ps | A={params[0]:.2f}, a={params[1]:.1f}"
        
        ax_850.plot(x_fit, y_fit, color=colors_b[j], linewidth=2, linestyle=linestyle, label=label_str)
    except Exception:
        ax_850.plot(x_data, y_data, color=colors_b[j], linewidth=2, linestyle=':', label=f"$\\tau^{{A}}_{{B800}}$={format_label(t800)}ps (Fit Failed)")

ax_850.legend(fontsize=9, ncol=1, loc='upper left')
ax_850.set_title(r'Dependence on finite $\tau^{A}_{B850}$', fontsize=16)
ax_850.set_xlabel(r'$\tau^{A}_{B850}$ (ps)', fontsize=15)
ax_850.set_ylabel(r'Fitted $\tau_{LC}$ (ps)', fontsize=15)
# ax_850.set_xscale('log')
ax_850.grid(True, which="both", ls="--", alpha=0.3)

# ==============================================================================
# PANEL C: tauA800 dependence Scatter (Coupled tauA850 ONLY)
# ==============================================================================
ax_800 = axs[1, 0]

df_active_850 = df_fixed[df_fixed['tauA850_in'] < turned_off_val]
tau850_vals = sorted(df_active_850['tauA850_in'].unique())
colors_c = plt.cm.viridis(np.linspace(0, 0.9, len(tau850_vals)))

for j, t850 in enumerate(tau850_vals):
    df_to_plot = df_active_850[df_active_850['tauA850_in'] == t850].sort_values('tauA800_in')
    # df_to_plot = df_to_plot[df_to_plot['tauA800_in'] < turned_off_val]
    
    if df_to_plot.empty: continue

    x_data = df_to_plot['tauA800_in']
    y_data = df_to_plot[target_peak_col]
    
    ax_800.scatter(x_data, y_data, s=60, color=colors_c[j], marker='s')
    try:
        A_guess = max(y_data.max() - y_data.min(), 1e-4) 
        C_guess = y_data.min()
        initial_guesses = [A_guess, 1.0, 1.0, C_guess]
        bounds = ([0, 0.0001, 0.1, 0], [np.inf, np.inf, 20.0, np.inf])
        
        params, _ = curve_fit(sigmoid_decreasing, x_data, y_data, p0=initial_guesses, bounds=bounds, maxfev=50000)
        x_fit = np.logspace(np.log10(x_data.min()), np.log10(x_data.max()), 200)
        
        label_str = f"$\\tau^{{A}}_{{B850}}$={format_label(t850)} ps | n={params[2]:.2f}, K={params[1]:.1f}"
        ax_800.plot(x_fit, sigmoid_decreasing(x_fit, *params), color=colors_c[j], linewidth=2, label=label_str)
    except Exception:
        ax_800.plot(x_data, y_data, color=colors_c[j], linewidth=2, linestyle=':', label=f"$\\tau^{{A}}_{{B850}}$={format_label(t850)} ps (Fit Failed)")

ax_800.legend(fontsize=9, ncol=1, loc='upper left', bbox_to_anchor=(0.52, 0.95))
ax_800.set_title(r'Dependence on $\tau^{A}_{B800}$', fontsize=16)
ax_800.set_xlabel(r'$\tau^{A}_{B800}$ (ps)', fontsize=15)
ax_800.set_ylabel(r'Fitted $\tau_{LC}$ (ps)', fontsize=15)
ax_800.set_xscale('log')
ax_800.grid(True, which="both", ls="--", alpha=0.3)

# ==============================================================================
# PANEL D: tauA800 dependence Scatter (tauA850 TURNED OFF)
# ==============================================================================
ax_extreme = axs[1, 1]

df_extreme = df_fixed[df_fixed['tauA850_in'] >= turned_off_val].sort_values('tauA800_in')

if not df_extreme.empty:
    x_data = df_extreme['tauA800_in']
    y_data = df_extreme[target_peak_col]
    
    ax_extreme.scatter(x_data, y_data, s=80, color='crimson', marker='^', label=r'$\tau_{A850} = \infty$ (Bi-exponential $\tau_1$)')
    try:
        initial_guesses = [y_data.max(), 10.0, 1.0, y_data.min()]
        params, _ = curve_fit(sigmoid_log, x_data, y_data, p0=initial_guesses, bounds=(0, np.inf), maxfev=50000)
        x_fit = np.logspace(np.log10(x_data.min()), np.log10(x_data.max()), 200)
        
        label_str = fr'$\tau^{{A}}_{{B850}} = \infty$ | $n$={params[2]:.2f}, K={params[1]:.1f}'
        # ax_extreme.plot(x_fit, sigmoid_log(x_fit, *params), color='crimson', linewidth=2, label=label_str)
    except Exception:
        ax_extreme.plot(x_data, y_data, color='crimson', linewidth=2, linestyle=':', label=r'$\tau_{A850} = \infty$ (Fit Failed)')
    ax_extreme.legend(fontsize=10)
    ax_extreme.set_xscale('log')
    ax_extreme.grid(True, which="both", ls="--", alpha=0.3)
    ax_extreme.set_xlabel(r'$\tau^{A}_{B800}$ (ps)', fontsize=15)
    ax_extreme.set_title(r'Dependence on $\tau^{A}_{B800}$ (No B850 annihilation)', fontsize=16)
    ax_extreme.set_ylabel(r'Fitted $\tau_{LC}$ (ps)', fontsize=15)
else:
    ax_extreme.text(0.5, 0.5, "No Data Found", ha='center', va='center', transform=ax_extreme.transAxes)

# ==============================================================================
# FINAL RENDER
# ==============================================================================
# plt.tight_layout(rect=[0, 0.03, 1, 0.95])
out_name = f"{target_peak_name.replace(' ', '')}_zeroT2_Dashboard_lin.pdf"
plt.savefig(out_name, format='pdf', dpi=300)
print(f"Plot saved successfully as {out_name}.")