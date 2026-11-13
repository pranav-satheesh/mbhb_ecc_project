#!/bin/sh
#SBATCH --qos=lblecha
#SBATCH -J convert_brahma_to_holodeck
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --mail-user=pranavsatheesh@ufl.edu
#SBATCH --mail-type=END,FAIL
#SBATCH -t 04:00:00
#SBATCH --mem-per-cpu=8000
#SBATCH --output=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/convert_brahma_to_holodeck.out
#SBATCH --error=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/convert_brahma_to_holodeck.err

ml conda
conda activate cosmosims
codePath=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/py_files

# List of brahma runs to convert
runs="
SM5_FOF3000_STOCHASTIC_DGB_1e3_ESD_1e5
"
for run in $runs; do
    basePath=/orange/lblecha/aklantbhowmick/GAS_BASED_SEED_MODEL_UNIFORM_RUNS/L12p5n512/AREPO/${run}
    mergerFile=/orange/lblecha/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Data/galaxy-mergers_brahma_${run}_gas-010_dm-010_star-010_bh-001.hdf5
    outFile=/orange/lblecha/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Data/galaxy-mergers_brahma_${run}_holodeck.hdf5

    echo "=== Converting ${run} ==="
    python ${codePath}/convert_brahma_to_holodeck_format.py $basePath $mergerFile $outFile
done
