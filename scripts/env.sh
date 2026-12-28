#!/usr/bin/env bash
# Source this file from Bash after building MLIR and the AIC dialect.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Run 'source scripts/env.sh' in your current Bash shell." >&2
    exit 2
fi

_aic_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_aic_mlir="$_aic_root/build/tools/mlir/python_packages/mlir_core"
if [[ ! -d "$_aic_mlir/mlir" ]]; then
    echo "MLIR bindings are missing. Run 'bash scripts/build_mlir.sh' first." >&2
    unset _aic_root _aic_mlir
    return 1
fi
export PYTHONPATH="$_aic_root:$_aic_mlir${PYTHONPATH:+:$PYTHONPATH}"
export AIC_MLIR_RUNTIME_LIBS="$_aic_root/build/lib/libmlir_c_runner_utils.so:$_aic_root/build/lib/libmlir_runner_utils.so"
unset _aic_root _aic_mlir
