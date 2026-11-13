#!/bin/sh
#SBATCH --qos=lblecha
#SBATCH -J brahma_bh_accretion_tracks
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --mail-user=pranavsatheesh@ufl.edu
#SBATCH --mail-type=END,FAIL
#SBATCH -t 04:00:00
#SBATCH --mem-per-cpu=24000
#SBATCH --output=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/create_bh_accretion_tracks_%j.out
#SBATCH --error=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/create_bh_accretion_tracks_%j.err

# NOTE on --mem-per-cpu: far more than the merger-file job needs.  The details
# files run to 3-6 GB and the filtered columns are held in RAM, so 4000 (what
# create_bh_merger_file_for_holodeck.slurm asks for) is not enough.  SM5_TNG
# peaks around 8 GB; 24000 leaves room for the 6.2 GB SM5_LW10_DFD_3_TNG.

ml conda
conda activate cosmosims

codePath=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/py_files
savePath=/orange/lblecha/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Data
runRoot=/orange/lblecha/aklantbhowmick/GAS_BASED_SEED_MODEL_UNIFORM_RUNS/L12p5n512/AREPO

# Post-merger accretion time series of the remnant BH of every merger, aligned
# row-for-row with the bh-mergers_brahma_<run>_holodeck.hdf5 files.  Writes
# ${savePath}/bh-accretion-tracks_brahma_<run>.hdf5 for each run.
#
# No --window-gyr here, so each track runs from the merger to the end of the
# simulation.  Tracks are shared between the mergers of one remnant BH, so the
# whole remaining history costs little more than a 1 Gyr window would (1.36 GB
# vs 0.94 GB of samples on the full SM5_TNG catalog).  Pass e.g.
# --window-gyr 1 to truncate.

# Repositioning runs only: these five each write 512 non-empty
# blackhole_details/blackhole_repositioning_*.txt files, i.e. the run really did
# recentre its BHs.  The two DFD runs (SM5_DFD_3_TNG, SM5_LW10_DFD_3_TNG) write
# none and are excluded.
#
# Classify by those output files, NOT by parameters-usedvalues.  Repositioning is
# a compile-time option and AREPO writes known runtime parameters out regardless,
# so SM5_LW10_DFD_3_TNG lists BlackHoleCenteringMassMultiplier = 1000 and no
# dynamical-friction keys while writing zero repositioning events -- it is a DFD
# run despite looking like a repositioning one in that file.
#
# Only SM5_TNG and SM5_LW10_LOWSPIN_RICH_TNG ship a consolidated
# blackhole_details.hdf5.  The other three have just the raw
# blackhole_details_*.txt, so consolidate_bh_details.py builds the file first and
# it is passed in with --details-file below.  All five cover the full z range, so
# every merger in every run gets a track.
#
# The consolidated files go to /blue, not /home: they are 1-2 GB each and the
# home quota is 40 GB.  The simulation directories are owned by another user and
# are not writable, so they cannot live beside the run.
detailsRoot=/blue/lblecha/pranavsatheesh/brahma_details

runs="
SM5_TNG
SM5_LW10_LOWSPIN_RICH_TNG
SM5_LW10_TNG
SM5_LW10_LOWSPIN_TNG
SM5_FOF3000_STOCHASTIC_DGB_1e3_ESD_1e5
"

for run in $runs; do
    mergerFile=${savePath}/bh-mergers_brahma_${run}_holodeck.hdf5

    echo ""
    echo "=========================================================="
    echo "=== BH accretion tracks for ${run}"
    echo "=========================================================="

    if [ ! -f "${mergerFile}" ]; then
        echo "!!! SKIPPED: no merger file at ${mergerFile}"
        echo "    run create_bh_merger_file_for_holodeck.slurm first"
        continue
    fi

    # prefer the shipped details file; otherwise build one from the text files
    detailsFile=${runRoot}/${run}/blackhole_details.hdf5
    if [ ! -f "${detailsFile}" ]; then
        detailsFile=${detailsRoot}/${run}/blackhole_details.hdf5
        if [ ! -f "${detailsFile}" ]; then
            echo "--- consolidating blackhole_details/*.txt for ${run}"
            python ${codePath}/consolidate_bh_details.py \
                ${runRoot}/${run} --out ${detailsFile}
            if [ $? -ne 0 ]; then
                echo "!!! FAILED to consolidate details for ${run}"
                continue
            fi
        fi
    fi

    python ${codePath}/bh_accretion_tracks_from_brahma.py \
        ${runRoot}/${run} \
        ${mergerFile} \
        --details-file ${detailsFile} \
        --save-path ${savePath}

    if [ $? -ne 0 ]; then
        echo "!!! FAILED: ${run}"
    fi
done
