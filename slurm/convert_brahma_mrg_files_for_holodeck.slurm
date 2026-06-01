#!/bin/sh
#SBATCH --qos=lblecha
#SBATCH -J convert_brahma_to_holodeck
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --mail-user=pranavsatheesh@ufl.edu
#SBATCH --mail-type=END,FAIL
#SBATCH -t 04:00:00
#SBATCH --mem-per-cpu=8000
#SBATCH --output=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/convert_brahma_to_holodeck_%j.out
#SBATCH --error=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/convert_brahma_to_holodeck_%j.err

ml conda
conda activate cosmosims

basePath=/orange/lblecha/aklantbhowmick/GAS_BASED_SEED_MODEL_UNIFORM_RUNS/L12p5n512/AREPO/SM5_DFD_3_TNG
mergerFile=/home/pranavsatheesh/host_galaxies/data/merger_files/galaxy-mergers_brahma_SM5_DFD_3_TNG_gas-000_dm-000_star-010_bh-001.hdf5
outFile=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Data/galaxy-mergers_brahma_SM5_DFD_3_TNG_holodeck.hdf5
codePath=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/py_files

python ${codePath}/convert_brahma_to_holodeck_format.py $basePath $mergerFile $outFile
