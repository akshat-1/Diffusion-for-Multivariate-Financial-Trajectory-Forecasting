# Sourced by FinFlow cluster jobs (AQUA). Needs PROJECT_DIR. Sets PY, LD_LIBRARY_PATH, PYTHONPATH.
# Same runtime fixes as ~/avoid_fixed/avoid_fixed/cpu_env.sh (openblas symlinks, numpy._core alias).
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$HOME/miniforge3/envs/venv_gpu}"
PY="${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}"
_TAG="$(printf '%s' "${PBS_JOBID:-local$$}_$(hostname -s)" | tr -c 'A-Za-z0-9_.-' '_')"
RUNTIME_FIX_DIR="/tmp/finflow_runtime_${_TAG}"
mkdir -p "$RUNTIME_FIX_DIR/lib" "$RUNTIME_FIX_DIR/py_site"
REAL_OPENBLAS="$(find "$HOME/miniforge3/pkgs" "$CONDA_ENV_PREFIX" -name 'libopenblas*.so*' -type f 2>/dev/null | head -n 1 || true)"
if [[ -n "$REAL_OPENBLAS" && -f "$REAL_OPENBLAS" ]]; then
    for _n in libopenblas.so.0 libblas.so.3 libcblas.so.3 liblapack.so.3; do ln -sf "$REAL_OPENBLAS" "$RUNTIME_FIX_DIR/lib/$_n"; done
fi
_SITE="$CONDA_ENV_PREFIX/lib/python3.11/site-packages"
_LD="$RUNTIME_FIX_DIR/lib:$CONDA_ENV_PREFIX/lib"
for _d in "$_SITE/torch/lib" "$_SITE/numpy.libs" "$_SITE/scipy.libs"; do [[ -d "$_d" ]] && _LD="$_LD:$_d"; done
export LD_LIBRARY_PATH="$_LD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cat > "$RUNTIME_FIX_DIR/py_site/sitecustomize.py" <<'PYEOF'
import importlib, sys
try:
    import numpy.core
    sys.modules["numpy._core"] = numpy.core
    for _sub in ("multiarray", "_multiarray_umath", "umath", "numeric", "numerictypes", "_methods",
                 "_dtype", "_dtype_ctypes", "overrides", "fromnumeric", "shape_base", "arrayprint",
                 "defchararray", "records", "memmap", "function_base", "getlimits", "einsumfunc", "_internal"):
        try:
            sys.modules[f"numpy._core.{_sub}"] = importlib.import_module(f"numpy.core.{_sub}")
        except Exception:
            pass
except Exception:
    pass
PYEOF
# private extras (threadpoolctl is missing from venv_gpu and breaks sklearn); shared env untouched
export PYTHONPATH="$RUNTIME_FIX_DIR/py_site:$PROJECT_DIR:$HOME/scratch/finflow/pylib"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
trap 'rm -rf "$RUNTIME_FIX_DIR"' EXIT
