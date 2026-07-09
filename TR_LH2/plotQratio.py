import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


plt.rcParams.update({
    'axes.linewidth': 2, 
    'xtick.major.size': 8, 'ytick.major.size': 8,
    'xtick.major.width': 2, 'ytick.major.width': 2,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.labelsize': 16,    
    'ytick.labelsize': 16,
})


def get_q_ratio(filename):
    """
    Loads a ManyQs file, calculates the average Q1 and Q2, 
    and returns t4 along with the ratio of Q2_avg / Q1_avg.
    """
    data = np.loadtxt(filename, delimiter=',')
    
    t4 = data[0]
    Q1_all = data[1:11]
    Q2_all = data[11:]
    
    Q1_avg = np.mean(Q1_all, axis=0)
    Q2_avg = np.mean(Q2_all, axis=0)
    
    ratio = Q2_avg / Q1_avg
    return t4, ratio

# ==========================================
# 1. Define the custom Sigmoid Function
# ==========================================
def bounded_sigmoid(log_t, k, log_t_mid):
    """
    Sigmoid function that goes from 2 down to 1.
    log_t: the base-10 logarithm of t4.
    k: steepness of the curve.
    log_t_mid: the log10 of the time where the ratio is exactly 1.5.
    """
    return 1 + 1 / (1 + np.exp(k * (log_t - log_t_mid)))

# ==========================================
# 2. Define filenames and Process Data
# ==========================================
file1 = 'zero_t2_sweeps/params_10000.0000_0.6000_0.6000/ManyQs.dat'
file2 = 'zero_t2_sweeps/params_10000.0000_1000000.0000_1000000.0000/ManyQs.dat'

t4_1, ratio_1 = get_q_ratio(file1)
t4_2, ratio_2 = get_q_ratio(file2)

# ==========================================
# 3. Fit the Sigmoid to the Standard Curve
# ==========================================
# We must filter out t4 = 0, because log10(0) is undefined
valid_idx = t4_1 > 0
t4_fit = t4_1[valid_idx]
ratio_fit = ratio_1[valid_idx]

# curve_fit expects initial guesses (p0). 
# We guess k=2, and log_t_mid=2 (which means 10^2 = 100 ps for the midpoint)
popt, pcov = curve_fit(bounded_sigmoid, np.log10(t4_fit), ratio_fit, p0=[2.0, 2.0])
k_fit, log_t_mid_fit = popt
t_midpoint_ps = 10**log_t_mid_fit # Convert the midpoint back to real time (ps)

# Generate a high-resolution smooth line for plotting the fit
t4_smooth = np.logspace(np.log10(t4_fit[0]), np.log10(t4_fit[-1]), 200)
ratio_smooth = bounded_sigmoid(np.log10(t4_smooth), k_fit, log_t_mid_fit)

# ==========================================
# 4. Plot the comparison
# ==========================================
plt.figure(figsize=(8, 6))

plt.scatter(t4_1, ratio_1, label='Standard', color='purple', marker='o',s=100)
plt.scatter(t4_2, ratio_2, label='No EEA', color='green', marker='s')

# Add the fitted sigmoid curve
# plt.plot(t4_smooth, ratio_smooth, label=f'Sigmoid Fit ($t_{{1/2}}$ = {t_midpoint_ps:.0f} ps)', 
        #  color='black', linestyle='-', linewidth=2, zorder=3)

# --- NEW: Shaded Region ---
# Define the start and end of your interesting region (in ps)
# For example, if the interesting behavior happens between 10 ps and 300 ps:
x_shade_start = 0.1
x_shade_end = 100

# axvspan creates the vertical block. 
# alpha controls the transparency (0 is invisible, 1 is solid).
plt.axvspan(x_shade_start, x_shade_end, color='gold', alpha=0.15, label='Annihilation Region')

# Add reference line
plt.plot(t4_1, 2*np.ones(len(t4_1)), color='grey', linestyle='--', linewidth=1, label='(Ratio=2)')
plt.plot(t4_1, np.ones(len(t4_1)), color='blue', linestyle='-.', linewidth=1, label='(Ratio=1)')

# Format the plot
plt.xscale('log')
plt.xlabel('$t_4$ (ps)', fontsize=16)
plt.ylabel('Ratio ($Q_2 / Q_1$)', fontsize=16)
# plt.title('Comparison of $Q_2 / Q_1$ versus $t_4$', fontsize=14)
plt.legend(fontsize=16)
plt.ylim(bottom=0)
plt.tight_layout()

# Save the figure
plt.savefig('ratio_Q2_Q1_comparison.pdf', format='pdf', dpi=300)
print(f"Plot successfully saved as 'ratio_Q2_Q1_comparison.pdf'")
print(f"Fit Results: Steepness (k) = {k_fit:.2f}, Annihilation Midpoint = {t_midpoint_ps:.1f} ps")