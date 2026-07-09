import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from matplotlib import pyplot as plt
import matplotlib.patches as patches

# ==========================================
# Argument Parsing
# ==========================================
parser = argparse.ArgumentParser(description="Fit time-dependent data (Mixed Models)")
parser.add_argument('--input_file', type=str, required=True, help="Path to the specific 2D spectrum .dat file")
parser.add_argument('--outdir', type=str, default=None, help="Output directory for the plot (defaults to the input file's directory)")
parser.add_argument('--plot_rois', action='store_true', help="Whether to plot the ROI rectangles (default: False)")
args = parser.parse_args()

# ==========================================
# File Validation & Loading
# ==========================================
if not os.path.isfile(args.input_file):
    print(f"Error: The file '{args.input_file}' does not exist.")
    sys.exit(1)

try:
    # Quick header check to ensure we have enough columns for Data[:, 3]
    with open(args.input_file, 'r') as f:
        first_line = f.readline().split()
        if len(first_line) < 4:
            print(f"Error: Expected at least 4 columns in {args.input_file}, found {len(first_line)}.")
            sys.exit(1)
            
    # Load the full array
    Data = np.loadtxt(args.input_file)
except Exception as e:
    print(f"Error loading file {args.input_file}. Ensure it contains numeric tabular data.")
    print(f"Details: {e}")
    sys.exit(1)

# Check if data can be reshaped into a square grid
num_rows = len(Data[:,0])
w1Dim = int(np.sqrt(num_rows))
w3Dim = w1Dim

if w1Dim * w1Dim != num_rows:
    print(f"Error: The number of rows ({num_rows}) is not a perfect square. Cannot safely reshape into a 2D grid.")
    sys.exit(1)

# Determine output paths
if args.outdir is None:
    args.outdir = os.path.dirname(os.path.abspath(args.input_file))

os.makedirs(args.outdir, exist_ok=True)
base_name = os.path.splitext(os.path.basename(args.input_file))[0]
output_img = os.path.join(args.outdir, f"{base_name}.png")

print(f"Successfully loaded: {args.input_file}")
print(f"Saving plot to: {output_img}")

# ==========================================
# Plot Configuration
# ==========================================
plt.rcParams['axes.linewidth'] = 2
plt.rcParams['xtick.major.size'] = 8
plt.rcParams['ytick.major.size'] = 8
plt.rcParams['xtick.major.width'] = 2
plt.rcParams['ytick.major.width'] = 2
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

# --- Define Region of Interest (ROI) Parameters ---
xmin1 = 11520 - 100
xmin2 = 12350 - 50
ymin1 = 11520 - 100
ymin2 = 12350 - 50
xlen = 300
ylen = 300

def draw_rois(ax):
    """Applies the 4 bounding boxes to the provided axes."""
    # Upper Cross (Blue)
    ax.add_patch(patches.Rectangle((xmin1, ymin2), width=xlen, height=ylen, 
                                   linewidth=2, edgecolor='blue', facecolor='none'))
    # Upper Diagonal (Magenta)
    ax.add_patch(patches.Rectangle((xmin2, ymin2), width=xlen, height=ylen, 
                                   linewidth=2, edgecolor='magenta', facecolor='none'))
    # Lower Cross (Forest Green)
    ax.add_patch(patches.Rectangle((xmin2, ymin1), width=xlen, height=ylen, 
                                   linewidth=2, edgecolor='forestgreen', facecolor='none'))
    # Lower Diagonal (Orange)
    ax.add_patch(patches.Rectangle((xmin1, ymin1), width=xlen, height=ylen, 
                                   linewidth=2, edgecolor='orange', facecolor='none'))

# ==========================================
# Data Processing & Plotting
# ==========================================
wmin = 11000
wmax = 13000
step = 500

mmax = np.max(np.abs(Data[:,3]))
Data[:,3] = Data[:,3] / mmax
Data[1,3] = 1
Data[2,3] = -1

w1 = np.reshape(Data[:,0], (w1Dim, w3Dim))
w3 = np.reshape(Data[:,1], (w1Dim, w3Dim))
PlotMap = np.reshape(Data[:,3], (w1Dim, w3Dim))

fig = plt.figure()
cf = plt.contourf(w1, w3, PlotMap, 20, cmap=plt.cm.bwr)
plt.xlabel(r'$\omega_1$ [cm$^{-1}$]', fontsize=16)
plt.ylabel(r'$\omega_3$ [cm$^{-1}$]', fontsize=16)

ax = plt.gca()
ax.set_aspect('equal')

cbar = plt.colorbar(cf, ax=ax, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
cbar.set_label('Normalized Amplitude', fontsize=14)

plt.xlim(wmin, wmax)
plt.ylim(wmin, wmax)
plt.plot([wmin, wmax], [wmin, wmax], color='black')
plt.xticks(np.arange(wmin, wmax+1, step), fontsize=12, rotation=0)
plt.yticks(np.arange(wmin, wmax+1, step), fontsize=12, rotation=0)

# Apply the highlighting rectangles before showing/saving
if args.plot_rois:
    draw_rois(ax)

# Remove plt.show() if running in batch jobs on a cluster without a display
# plt.show() 
fig.savefig(output_img, dpi=400)