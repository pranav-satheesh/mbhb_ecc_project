#!/bin/sh
#SBATCH --qos=lblecha-b
#SBATCH -J bh_merger_rates_cbd
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --mail-user=pranavsatheesh@ufl.edu
#SBATCH --mail-type=END,FAIL
#SBATCH -t 12:00:00
#SBATCH --mem-per-cpu=64000
#SBATCH --output=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/bh_merger_rates_cbd_%j.out
#SBATCH --error=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/slurm/bh_merger_rates_cbd_%j.err

# Execute notebooks/bh_merger_rates_cbd.ipynb end to end: generate the BH merger
# files (cached), evolve each seed model with the CBD f_Edd=0.1 model, then build
# the merger-rate and GWB figures.  Every heavy step caches to Data/, so re-running
# after a timeout picks up where it stopped.

PY=/blue/lblecha/pranavsatheesh/.conda/envs/holo-triple/bin/python
NBDIR=/home/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/notebooks
NB=bh_merger_rates_cbd.ipynb

# The python3 kernelspec registered in the holo-triple env points at
# /blue/.../envs/holo/bin/python, which no longer exists, so write a correct one
# into the job's scratch and point JUPYTER_PATH at it.
KERNELDIR=${SLURM_TMPDIR:-/tmp}/jupyter_$$/kernels/python3
mkdir -p ${KERNELDIR}
cat > ${KERNELDIR}/kernel.json <<EOF
{
 "argv": ["${PY}", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
 "display_name": "holo-triple",
 "language": "python"
}
EOF
export JUPYTER_PATH=${SLURM_TMPDIR:-/tmp}/jupyter_$$
# Deliberately NOT setting MPLBACKEND=Agg: it overrides the ipykernel inline backend,
# so figures stop being captured into the notebook (the savefig PDFs still appear, but
# the executed notebook comes back with no plots in it).

cd ${NBDIR}
status=0
for nb in ${NB} bh_merger_lisa_gwb.ipynb; do
    echo "=== executing ${nb} ==="
    date
    ${PY} -m nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=python3 \
        ${nb}
    rc=$?
    echo "=== ${nb} exit ${rc} ==="
    [ ${rc} -ne 0 ] && status=${rc}
done
date
rm -rf ${SLURM_TMPDIR:-/tmp}/jupyter_$$
exit ${status}
