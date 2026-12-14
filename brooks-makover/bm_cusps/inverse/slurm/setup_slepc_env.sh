#!/bin/bash
# One-time: conda environment with PETSc/SLEPc (real scalars, MUMPS) for slepc_spectrum.py.
set -euo pipefail
source /home/jupyter/anaconda3/etc/profile.d/conda.sh
ENV=/home/esul01/envs/slepc
conda create -y -p "$ENV" -c conda-forge python=3.12 "petsc=*=*real*" petsc4py slepc slepc4py \
      "mumps-mpi" openmpi numpy scipy
conda activate "$ENV"
export OMPI_MCA_pml=^ucx OMPI_MCA_osc=^ucx OMPI_MCA_btl=^uct   # UCX hangs on rci-head
pip install triangle
python - <<'PY'
from petsc4py import PETSc
import slepc4py
print('PETSc', PETSc.Sys.getVersion(), '| MUMPS:', PETSc.Sys.hasExternalPackage('mumps'),
      '| scalar:', PETSc.ScalarType)
PY
