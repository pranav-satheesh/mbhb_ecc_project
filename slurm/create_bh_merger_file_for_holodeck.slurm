#!/bin/sh
#SBATCH --qos=lblecha
#SBATCH -J brahma_bh_mrg_holodeck
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --mail-user=pranavsatheesh@ufl.edu
#SBATCH --mail-type=END,FAIL
#SBATCH -t 04:00:00
#SBATCH --mem-per-cpu=4000
#SBATCH --output=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/create_bh_merger_file_for_holodeck_%j.out
#SBATCH --error=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/create_bh_merger_file_for_holodeck_%j.err

ml conda
conda activate cosmosims

codePath=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/py_files
savePath=/orange/lblecha/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Data
runRoot=/orange/lblecha/aklantbhowmick/GAS_BASED_SEED_MODEL_UNIFORM_RUNS/L12p5n512/AREPO

mkdir -p ${savePath}

# Hosts are traced through the subhalo merger tree (the script's default):
#   descendant = subhalo of the BH left standing at the end of the merger chain
#   progenitors = FirstProgenitor / NextProgenitor of that descendant (SubLink)
# --min-nstar 10 is applied to the DESCENDANT, i.e. keep only BH mergers that
# happen in a resolvable subhalo.  Requires postprocessing/tree_extended.hdf5.
minNstar=10

# List of brahma runs to convert.
# Writes ${savePath}/bh-mergers_brahma_<run>_holodeck.hdf5 for each.
runs="
SM5_TNG
SM5_LW10_TNG
SM5_LW10_DFD_3_TNG
SM5_LW10_LOWSPIN_TNG
SM5_LW10_LOWSPIN_RICH_TNG
SM5_DFD_3_TNG
SM5_FOF3000_STOCHASTIC_DGB_1e3_ESD_1e5
"
# NOTE: SM5_LW10_LOWSPIN_RICH_DFD_3_TNG is deliberately omitted -- it only has 13
# groups_*_postprocessed directories (vs 33 for the others), so its snapshot table
# is incomplete and most mergers would fall outside the bracketing range.

for run in $runs; do
    basePath=${runRoot}/${run}

    echo ""
    echo "=========================================================="
    echo "=== BH merger file for ${run}"
    echo "=========================================================="

    python ${codePath}/bh_merger_file_from_brahma.py \
        ${basePath} \
        ${savePath} \
        --min-nstar ${minNstar}

    if [ $? -ne 0 ]; then
        echo "!!! FAILED: ${run}"
    fi
done

echo ""
echo "=== done; output files: ==="
ls -lh ${savePath}/bh-mergers_brahma_*_holodeck.hdf5
