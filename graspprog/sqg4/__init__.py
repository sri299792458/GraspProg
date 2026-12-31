# One numerical thread per process, set before numpy loads (coordinator 2026-11-19).  A run already uses one process per
# core; without this every worker also starts 64 BLAS threads, which fight each other and more than double the CPU spent
# on the same work.  The sandbox sets the same limits for the program's two steps.  Results do not depend on it.
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "1")
