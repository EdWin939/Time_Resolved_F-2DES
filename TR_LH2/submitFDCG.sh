#!/bin/bash
#SBATCH --time=1-24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=FDCG_2DES
#SBATCH --mem=4000



module load  foss
srun /home6/s5749956/Thesis/NISE_2017/bin/NISE    inputs/inputFDCG  #here you need to change the folder for NISE
srun /home6/s5749956/Thesis/NISE_2017/bin/2DFFT inputs/inputFDCG 