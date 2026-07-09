#!/bin/bash
#SBATCH --job-name NISE_SCALE
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-02:00:00

module load foss/2022b
module load Anaconda3
 
MAIN_DIR=$SLURM_SUBMIT_DIR

# --- DEFINE DIRECTORY STRUCTURE ---
INPUT_DIR="${MAIN_DIR}/inputs"
BASE_SWEEP_DIR="${MAIN_DIR}/rate_variation"
SCALE_FILE="${INPUT_DIR}/rate_scales.txt"

# Ensure the base variation directory exists before starting
mkdir -p "$BASE_SWEEP_DIR"

# Safety Check: Verify that the scale file actually exists
if [[ ! -f "$SCALE_FILE" ]]; then
    echo "ERROR: $SCALE_FILE not found! Please create it with one scale per line."
    exit 1
fi

echo "Reading rate scales from: $SCALE_FILE"
echo "========================================"

# ==============================================================================
# MAIN LOOP: READ RATE SCALES LINE BY LINE FROM FILE
# ==============================================================================
# Using file descriptor 5 to cleanly separate it from the inner kinetic loop
while read -u 5 -r scale || [[ -n "$scale" ]]; do

    # Strip out carriage returns and skip empty lines
    scale=$(echo "$scale" | tr -d '\r')
    [[ -z "$scale" ]] && continue

    echo "=================================================================="
    echo " Starting batch for rate scale: $scale"
    echo "=================================================================="

    # Create a specific folder for this scaling factor
    RUN_NAME="scale_${scale}"
    RUN_PATH="${BASE_SWEEP_DIR}/${RUN_NAME}"
    
    mkdir -p "$RUN_PATH"
    echo "Processing directory: $RUN_PATH"

    # 1. Link heavy fixed files FROM THE INPUTS DIR
    ln -sf ${INPUT_DIR}/doorway.dat ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/windows_*.dat ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/ProjectCG.txt ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/Energy.bin ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/Dipole.bin ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/RateMatrix.dat ${RUN_PATH}/

    # 2. Copy light files needed for the run FROM THE INPUTS DIR
    cp ${INPUT_DIR}/t4s.txt ${RUN_PATH}/
    cp ${INPUT_DIR}/inputFDCG ${RUN_PATH}/
    
    # 3. ENTER THE RUN FOLDER
    cd ${RUN_PATH}
    
    # 4. Generate the Q factors using your updated script (relying on default taus)
    python ${MAIN_DIR}/QFacs_TR.py --outdir . --rate_scale $scale
    
    # Create the subfolder to hold the final .dat files
    mkdir -p 2Ddats
    
    # KINETIC LOOP OVER T4 TIMESCALES
    index=0
  
    while IFS= read -u 3 -r t4 || [[ -n "$t4" ]]; do
        
        t4=$(echo "$t4" | tr -d '\r')
        [[ -z "$t4" ]] && continue

        echo "Processing t4 = $t4 (Index: $index)"

        col=$((index + 1))
        rm -f Q1s.dat Q2s.dat
        
        awk -F',' -v c="$col" '
            NR>=2 && NR<=11  {print $c > "Q1s.dat"}
            NR>=12 && NR<=66 {print $c > "Q2s.dat"}
        ' "ManyQs.dat"

        sync

        rm -f 2D.cro.dat 2D.par.dat 2D.per.dat
        rm -f Rpar*.dat Rper*.dat Rcro*.dat

        /home6/s5749956/Thesis/NISE_2017/bin/NISE inputFDCG
        /home6/s5749956/Thesis/NISE_2017/bin/2DFFT inputFDCG

        for file_type in cro par per; do
            SRC="2D.${file_type}.dat"
            DEST="2Ddats/2D.${file_type}.${t4}.dat"
            
            if [[ -f "$SRC" ]]; then
                mv "$SRC" "$DEST"
            else
                echo "WARNING: $SRC was not found for t4=$t4"
            fi
        done
        ((index++))

    done 3< "t4s.txt"

    # 5. RETURN TO MAIN FOLDER FOR RUN ANALYSIS
    cd ${MAIN_DIR}

    # Run fitting and plotting on the scaling folder explicitly
    python TimeDependenceFit.py --outdir ${RUN_PATH}
    python Plot_t4_trace.py --outdir ${RUN_PATH}

    echo "Cleaning up intermediate files and symlinks..."
    rm -f ${RUN_PATH}/doorway.dat ${RUN_PATH}/windows_*.dat ${RUN_PATH}/ProjectCG.txt 
    rm -f ${RUN_PATH}/Energy.bin ${RUN_PATH}/Dipole.bin ${RUN_PATH}/RateMatrix.dat
    rm -f ${RUN_PATH}/inputFDCG ${RUN_PATH}/NISE.log ${RUN_PATH}/Q1s.dat ${RUN_PATH}/Q2s.dat 
    rm -f ${RUN_PATH}/Rpar*.dat ${RUN_PATH}/Rper*.dat ${RUN_PATH}/Rcro*.dat 
    rm -f ${RUN_PATH}/Rw*.dat ${RUN_PATH}/KPop.dat ${RUN_PATH}/PP.*.dat
    
    echo "Completed batch for scale: $scale"

done 5< "$SCALE_FILE"

echo "========================================"
echo "RATE SCALING VARIATION COMPLETE!"
echo "========================================"