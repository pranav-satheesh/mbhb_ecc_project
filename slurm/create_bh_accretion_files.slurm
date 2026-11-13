#!/bin/bash
#SBATCH --qos=lblecha
#SBATCH -J brahma_bh_accretion
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --array=0-4
#SBATCH --mail-user=pranavsatheesh@ufl.edu
#SBATCH --mail-type=END,FAIL
#SBATCH -t 04:00:00
#SBATCH --mem-per-cpu=32000
#SBATCH --output=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/create_bh_accretion_files_%A_%a.out
#SBATCH --error=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/create_bh_accretion_files_%A_%a.err

# One array task per run.  Each writes ${savePath}/bh-accretion_brahma_<run>.hdf5:
# B(t) for every row of bh-mergers_brahma_<run>_holodeck.hdf5, with the strict,
# swallow and chained windows.  Replaces create_bh_accretion_tracks.slurm plus the
# hand-run kt_windows_from_tracks.py.  Run one run only with, e.g., --array=0.
#
# --mem-per-cpu: the old track job peaked near 8 GB on SM5_TNG.  The chained
# window also loads every BH that swallows a remnant, so this leaves more room.
#
# Repositioning runs only.  The two DFD runs write no repositioning events.
# Only SM5_TNG and SM5_LW10_LOWSPIN_RICH_TNG ship blackhole_details.hdf5; for the
# others it is built once from the text files into ${detailsRoot} (on /blue: the
# files are 1-2 GB, and the simulation directories are not writable).

runs=(
    SM5_TNG
    SM5_LW10_LOWSPIN_RICH_TNG
    SM5_LW10_TNG
    SM5_LW10_LOWSPIN_TNG
    SM5_FOF3000_STOCHASTIC_DGB_1e3_ESD_1e5
)
run=${runs[$SLURM_ARRAY_TASK_ID]}

codePath=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/py_files
savePath=/orange/lblecha/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Data
runRoot=/orange/lblecha/aklantbhowmick/GAS_BASED_SEED_MODEL_UNIFORM_RUNS/L12p5n512/AREPO
detailsRoot=/blue/lblecha/pranavsatheesh/brahma_details

ml conda
conda activate cosmosims
set -e

echo "=== BH accretion histories for ${run} (array task ${SLURM_ARRAY_TASK_ID}) ==="

mergerFile=${savePath}/bh-mergers_brahma_${run}_holodeck.hdf5
if [ ! -f "${mergerFile}" ]; then
    echo "!!! no merger file at ${mergerFile}; build it with bh_merger_file_from_brahma.py first"
    exit 1
fi

detailsFile=${runRoot}/${run}/blackhole_details.hdf5
if [ ! -f "${detailsFile}" ]; then
    detailsFile=${detailsRoot}/${run}/blackhole_details.hdf5
    if [ ! -f "${detailsFile}" ]; then
        echo "--- consolidating blackhole_details/*.txt for ${run}"
        python ${codePath}/consolidate_bh_details.py ${runRoot}/${run} --out ${detailsFile}
    fi
fi

python ${codePath}/bh_accretion_from_brahma.py \
    ${runRoot}/${run} \
    ${mergerFile} \
    --details-file ${detailsFile} \
    --save-path ${savePath}
