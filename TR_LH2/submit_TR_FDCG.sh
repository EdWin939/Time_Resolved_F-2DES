#!/bin/bash
#SBATCH --job-name NISE_FD
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-00:33:00

module load foss
module load Anaconda3

MAIN_DIR=$SLURM_SUBMIT_DIR
cd $MAIN_DIR

# --- Configuration ---
INPUT_DIR="${MAIN_DIR}/inputs"
OUTPUT_FOLDER="${MAIN_DIR}/default_params"

echo "Setting up workspace in $OUTPUT_FOLDER..."
mkdir -p "$OUTPUT_FOLDER"
mkdir -p "$OUTPUT_FOLDER/2Ddats"
mkdir -p "$OUTPUT_FOLDER/gif"

# --- 1. Link heavy fixed files FROM THE INPUTS DIR ---
ln -sf ${INPUT_DIR}/doorway.dat ${OUTPUT_FOLDER}/
ln -sf ${INPUT_DIR}/windows_*.dat ${OUTPUT_FOLDER}/
ln -sf ${INPUT_DIR}/ProjectCG.txt ${OUTPUT_FOLDER}/
ln -sf ${INPUT_DIR}/Energy.bin ${OUTPUT_FOLDER}/
ln -sf ${INPUT_DIR}/Dipole.bin ${OUTPUT_FOLDER}/
ln -sf ${INPUT_DIR}/RateMatrix.dat ${OUTPUT_FOLDER}/

# --- 2. Copy light files needed for the run ---
cp ${INPUT_DIR}/t4s.txt ${OUTPUT_FOLDER}/
cp ${INPUT_DIR}/inputFDCG ${OUTPUT_FOLDER}/

# --- 3. Enter the target folder & Generate ManyQs.dat ---
cd ${OUTPUT_FOLDER}

echo "Generating ManyQs.dat..."

python ${MAIN_DIR}/QFacs_TR.py --outdir .

index=0

# Read t4s.txt locally
while IFS= read -u 3 -r t4 || [[ -n "$t4" ]]; do
    
    t4=$(echo "$t4" | tr -d '\r')
    [[ -z "$t4" ]] && continue

    echo "------------------------------------------"
    echo "Processing t4 = $t4 (Index: $index)"

    col=$((index + 1))

    rm -f Q1s.dat Q2s.dat

    awk -F',' -v c="$col" '
        NR>=2 && NR<=11  {print $c > "Q1s.dat"}
        NR>=12 && NR<=66 {print $c > "Q2s.dat"}
    ' "ManyQs.dat"

    # Force a quick sync to disk
    sync

    # --- CLEANUP PREVIOUS RUN ---
    rm -f 2D.cro.dat 2D.par.dat 2D.per.dat
    rm -f Rpar*.dat Rper*.dat Rcro*.dat

    # --- EXECUTION ---
    echo "Starting simulation for t4=$t4..."
    srun /home6/s5749956/Thesis/NISE_2017/bin/NISE inputFDCG
    srun /home6/s5749956/Thesis/NISE_2017/bin/2DFFT inputFDCG

    # --- MOVE AND RENAME ---
    for file_type in cro par per; do
        SRC="2D.${file_type}.dat"
        DEST="2Ddats/2D.${file_type}.${t4}.dat"
        
        if [[ -f "$SRC" ]]; then
            mv "$SRC" "$DEST"
            echo "Successfully moved $SRC to $DEST"
        else
            echo "WARNING: $SRC was not found! Simulation may have failed for t4=$t4"
        fi
    done
    ((index++))

done 3< "t4s.txt"

# --- 4. FINAL CLEANUP ---
echo "Cleaning up intermediate files and symlinks..."
rm -f doorway.dat windows_*.dat ProjectCG.txt Energy.bin Dipole.bin RateMatrix.dat
rm -f inputFDCG NISE.log Q1s.dat Q2s.dat ManyQs.dat t4s.txt
rm -f Rpar*.dat Rper*.dat Rcro*.dat
rm -f Rw*.dat KPop.dat PP.*.dat

echo "Run complete."