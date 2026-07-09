import numpy as np
import matplotlib.pyplot as plt


plt.rcParams.update({
    'axes.linewidth': 2, 
    'xtick.major.size': 8, 'ytick.major.size': 8,
    'xtick.major.width': 2, 'ytick.major.width': 2,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.labelsize': 16,    
    'ytick.labelsize': 16,
})
# 1. Load the data
# Since it's a comma-separated text file, we can use numpy's loadtxt
data = np.loadtxt('zero_t2_sweeps/params_10000.0000_0.6000_0.6000/ManyQs.dat', delimiter=',')

# 2. Extract t4 (the very first row)
t4 = data[0]

# 3. Separate Q1 and Q2 based on the LH2 segment math
# Q1 has 10 values (rows 1 through 10)
# Q2 has 55 combinations (rows 11 through 65)
Q1_all = data[1:11]
Q2_all = data[11:]

# 4. Calculate the averages across the columns
Q1_avg = np.mean(Q1_all, axis=0)
Q2_avg = np.mean(Q2_all, axis=0)

# 5. Plot the results
plt.scatter(t4, Q1_avg, label='Average $Q_1$', color='blue', linewidth=2)
plt.scatter(t4, Q2_avg, label='Average $Q_2$', color='red', linewidth=2)

# Format the plot
plt.xscale('log') # Log scale is best since t4 spans from 0 to 10,000
plt.yscale('log')
plt.xlabel('$t_4$ (ps)',fontsize=16)
plt.ylabel('Quantum Yield ($Q$)',fontsize=16)
# plt.title('Average $Q_1$ and $Q_2$ versus $t_4$')
plt.legend(fontsize=16)
plt.tight_layout()

# Save the figure
plt.savefig('average_Q_vs_t4.pdf',format='pdf', dpi=300)