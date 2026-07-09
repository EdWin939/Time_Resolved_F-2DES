#!/bin/bash
#SBATCH --time=1-24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=FDCG_2DES
#SBATCH --mem=4000

module load foss/2022b
module load Anaconda3

T4_VAL="1000000000000" # ps


# 1. Define base paths
INPUT_DIR="${SLURM_SUBMIT_DIR}/inputs"
RUN_PATH="${SLURM_SUBMIT_DIR}/t2variation/run_t4_${T4_VAL}"


# 2. Create the unique output directory and move into it
mkdir -p "$RUN_PATH"
cd "$RUN_PATH"

# 3. Link heavy fixed files AND the main input file from the inputs directory
ln -sf "${INPUT_DIR}/doorway.dat" "${RUN_PATH}/"
ln -sf "${INPUT_DIR}/windows_"*.dat "${RUN_PATH}/"
ln -sf "${INPUT_DIR}/ProjectCG.txt" "${RUN_PATH}/"
ln -sf "${INPUT_DIR}/Energy.bin" "${RUN_PATH}/"
ln -sf "${INPUT_DIR}/Dipole.bin" "${RUN_PATH}/"
ln -sf "${INPUT_DIR}/RateMatrix.dat" "${RUN_PATH}/"
ln -sf "${INPUT_DIR}/Waitingtime.dat" "${RUN_PATH}/"
# Link the primary configuration file as well, so NISE finds it locally
ln -sf "${INPUT_DIR}/inputFDCGt2" "${RUN_PATH}/"

# 4. Generate the Q-factors using the Python script
python "${SLURM_SUBMIT_DIR}/QFacs_TR_forT2.py" \
    --tauR 10000 \
    --tauA1_800 0.59 \
    --tauA1_850 0.59 \
    --t4 "$T4_VAL" \
    --outdir "$RUN_PATH"


# 4. Execute the programs
# Since inputFDCG is now linked into the current directory, we just call the filename
srun /home6/s5749956/Thesis/NISE_2017/bin/NISE inputFDCGt2
srun /home6/s5749956/Thesis/NISE_2017/bin/2DFFT inputFDCGt2

# 5. Cleanup and Organize Outputs

# Create the directory and safely tuck away your 2D results
mkdir -p 2Ddats
mv 2D*fs.dat 2Ddats/

# Explicitly delete the specific NISE output files you listed
rm -f R*.dat PP*.dat Kpop.dat NISE.log

# Explicitly delete the symbolic links we brought in at the start
# Reminder: This only deletes the local link, your inputs folder remains completely untouched.
rm -f doorway.dat windows_*.dat ProjectCG.txt Energy.bin Dipole.bin RateMatrix.dat inputFDCGt2