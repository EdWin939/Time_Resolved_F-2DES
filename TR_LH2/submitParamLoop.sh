#!/bin/bash
#SBATCH --job-name NISE_SWEEP
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=0-09:00:00

module load foss/2022b
module load Anaconda3
 
MAIN_DIR=$SLURM_SUBMIT_DIR

# --- DEFINE NEW DIRECTORY STRUCTURE ---
INPUT_DIR="${MAIN_DIR}/inputs"
SWEEP_DIR="${MAIN_DIR}/zero_t2_sweeps"

# Ensure the sweeps directory exists before we start
mkdir -p "$SWEEP_DIR"


# Read inputs/pars.txt line by line. 
while read -u 4 -r p1 p2 p3 || [[ -n "$p1" ]]; do
    
    # Skip empty lines
    [[ -z "$p1" ]] && continue 

    # 1. Create a uniquely named folder IN THE SWEEPS DIR
    RUN_NAME="params_${p1}_${p2}_${p3}"
    RUN_PATH="${SWEEP_DIR}/${RUN_NAME}"
    
    mkdir -p "$RUN_PATH"
    echo "========================================"
    echo "Starting run: $RUN_NAME"

    # 2. Link heavy fixed files FROM THE INPUTS DIR
    ln -sf ${INPUT_DIR}/doorway.dat ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/windows_*.dat ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/ProjectCG.txt ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/Energy.bin ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/Dipole.bin ${RUN_PATH}/
    ln -sf ${INPUT_DIR}/RateMatrix.dat ${RUN_PATH}/

    # 3. Copy light files needed for the run FROM THE INPUTS DIR
    cp ${INPUT_DIR}/t4s.txt ${RUN_PATH}/
    cp ${INPUT_DIR}/inputFDCG ${RUN_PATH}/
    
    # 4. ENTER THE NEW FOLDER FIRST
    cd ${RUN_PATH}
    
    # 5. Generate the Q factors directly inside the current folder
    python ${MAIN_DIR}/QFacs_TR.py --tauR $p1 --tauA1_800 $p2 --tauA1_850 $p3 --outdir .
    
    # Create the subfolder to hold the final .dat files
    mkdir -p 2Ddats
    
    # MAIN LOOP
    index=0
  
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
        /home6/s5749956/Thesis/NISE_2017/bin/NISE inputFDCG
        /home6/s5749956/Thesis/NISE_2017/bin/2DFFT inputFDCG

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

    # 6. RETURN TO MAIN FOLDER TO RUN ANALYSIS
    cd ${MAIN_DIR}

    # Run fitting and plotting, telling them which folder to process
    python TimeDependenceFit.py --outdir ${RUN_PATH}
    python Plot_t4_trace.py --outdir ${RUN_PATH}

    echo "Cleaning up intermediate files and symlinks..."
    
    # Target the run path explicitly for cleanup
    rm -f ${RUN_PATH}/doorway.dat ${RUN_PATH}/windows_*.dat ${RUN_PATH}/ProjectCG.txt 
    rm -f ${RUN_PATH}/Energy.bin ${RUN_PATH}/Dipole.bin ${RUN_PATH}/RateMatrix.dat
    
    rm -f ${RUN_PATH}/inputFDCG ${RUN_PATH}/NISE.log ${RUN_PATH}/Q1s.dat ${RUN_PATH}/Q2s.dat 
    
    rm -f ${RUN_PATH}/Rpar*.dat ${RUN_PATH}/Rper*.dat ${RUN_PATH}/Rcro*.dat 
    rm -f ${RUN_PATH}/Rw*.dat ${RUN_PATH}/KPop.dat ${RUN_PATH}/PP.*.dat
    
    echo "Completed run: $RUN_NAME"

done 4< inputs/pars.txt