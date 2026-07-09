import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import argparse

# Set up the parser
parser = argparse.ArgumentParser(description="Create gif from 2D spectra")
parser.add_argument('--outdir', type=str, required=True, help="Input/Output directory")
args = parser.parse_args()

W_t = np.loadtxt('inputs/t4s.txt', dtype=str)

wmin, wmax = 11000, 13000

plt.rcParams.update({
    'axes.linewidth': 2,
    'xtick.major.size': 8,
    'ytick.major.size': 8,
    'xtick.major.width': 2,
    'ytick.major.width': 2,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
})

par_images = []
per_images = []

step = 500

for i in range(len(W_t)):
    # Load both datasets
    par_data = np.loadtxt(os.path.join(args.outdir, f'2Ddats/2D.par.{W_t[i]}.dat'))
    per_data = np.loadtxt(os.path.join(args.outdir, f'2Ddats/2D.per.{W_t[i]}.dat'))
   
    # Determine dimensions
    w1Dim = int(np.sqrt(len(par_data[:, 0])))
    w3Dim = w1Dim

    # Find shared mmax
    mmax = max(
        np.max(np.abs(par_data[:, 3])),
        np.max(np.abs(per_data[:, 3]))
    )

    # Normalize
    for data in (par_data, per_data):
        data[:, 3] /= 0.9*mmax
        data[1, 3] = 1
        data[2, 3] = -1

    # Function to plot and save
    def plot_and_save(data, label):
        w1 = np.reshape(data[:, 0], (w1Dim, w3Dim))
        w3 = np.reshape(data[:, 1], (w1Dim, w3Dim))
        plot_map = np.reshape(data[:, 3], (w1Dim, w3Dim))

        fig = plt.figure()
        plt.contourf(w1, w3, plot_map, 20, cmap=plt.cm.bwr)
        plt.xlabel('$\omega_1$ [cm$^{-1}$]', fontsize=16)
        plt.ylabel('$\omega_3$ [cm$^{-1}$]', fontsize=16)
        plt.title(f'{label} $t_4$ = {W_t[i]} ps')
        plt.gca().set_aspect('equal')
        plt.xlim(wmin, wmax)
        plt.ylim(wmin, wmax)
        plt.plot([wmin, wmax], [wmin, wmax], color='black')
        plt.xticks(np.arange(wmin, wmax + 1, step), fontsize=12, rotation=30)
        plt.yticks(np.arange(wmin, wmax + 1, step), fontsize=12, rotation=30)
        plt.show()

        fname = os.path.join(args.outdir, f'gif/2D{label}_{W_t[i]}.png')
        fig.savefig(fname, dpi=150, bbox_inches='tight')
        return fname

    # Plot and save both
    par_images.append(Image.open(plot_and_save(par_data, 'par')))
    per_images.append(Image.open(plot_and_save(per_data, 'per')))

# Save GIFs
if par_images:

    par_images[0].save(os.path.join(args.outdir, '2D_par.gif'), save_all=True, append_images=par_images[1:], duration=800, loop=0)
if per_images:
    per_images[0].save(os.path.join(args.outdir, '2D_per.gif'), save_all=True, append_images=per_images[1:], duration=800, loop=0)

print("Both GIFs saved.")
