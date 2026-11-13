#!/bin/sh
#SBATCH --qos=lblecha-b
#SBATCH -J brahma_cEvolution_plots
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --mail-user=pranavsatheesh@ufl.edu
#SBATCH --mail-type=END,FAIL
#SBATCH -t 10:00:00
#SBATCH --mem-per-cpu=16000
#SBATCH --output=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/brahma_cEvolution_plots_%A_%a.out
#SBATCH --error=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/brahma_cEvolution_plots_%A_%a.err

ml conda
conda activate holo-triple

basePath=/orange/lblecha/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Data/
codePath=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/py_files
outdir=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Figures
datadir=/orange/lblecha/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Data

# one seed model per array task; keep --array above in sync with this list (0-N)
runs=(
SM5_FOF3000_STOCHASTIC_DGB_1e3_ESD_1e5
)

run=${runs[$SLURM_ARRAY_TASK_ID]}
fname=galaxy-mergers_brahma_${run}_holodeck.hdf5

echo "=== Building evolutions for ${run} (task ${SLURM_ARRAY_TASK_ID}) -> ${datadir} ==="
python ${codePath}/brahma_cEvolution_plots.py $basePath $fname --outdir $outdir --datadir $datadir
