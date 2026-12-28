#!/usr/bin/env bash
# Build MLIR, Python bindings and the AIC compute dialect, into <repo>/build.
#
#   scripts/build_mlir.sh                       # clone the pinned source, configure, build
#   JOBS=4 PYTHON="$(command -v python)" bash scripts/build_mlir.sh
#   scripts/build_mlir.sh --compute-only     # rebuild the AIC dialect extension
#   scripts/build_mlir.sh --no-fetch         # use LLVM sources already present
#   scripts/build_mlir.sh --configure-only   # configure without compiling
#
# Run 'source scripts/env.sh' in each shell after a successful build.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=$REPO/third_party/llvm-project
BUILD=$REPO/build
PIN=8bf87b80068fd21a34d73d8022b047d423e50b88
JOBS=${JOBS:-4}
PYTHON=${PYTHON:-python}
FETCH=1
COMPUTE_ONLY=0
CONFIGURE_ONLY=0

for arg in "$@"; do
  case $arg in
    --compute-only) COMPUTE_ONLY=1 ;;
    --no-fetch) FETCH=0 ;;
    --configure-only) CONFIGURE_ONLY=1 ;;
    -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if ((COMPUTE_ONLY && CONFIGURE_ONLY)); then
  echo "Choose either --compute-only or --configure-only." >&2
  exit 2
fi
PYTHON_BIN=$(command -v "$PYTHON")

build_compute_dialect() {
  local csrc="$REPO/aic/csrc" inc="$SRC/mlir/include" gen="$BUILD/aic_compute"
  local dest="$BUILD/tools/mlir/python_packages/mlir_core"
  local py_inc suffix
  local -a flags tblgen
  if [[ ! -x "$BUILD/bin/mlir-tblgen" || ! -x "$BUILD/bin/llvm-config" || ! -d "$dest" ]]; then
    echo "error: missing MLIR build. Run scripts/build_mlir.sh first." >&2
    return 1
  fi
  echo "== building AIC compute dialect from $csrc"
  mkdir -p "$gen"
  tblgen=("$BUILD/bin/mlir-tblgen" -I "$inc" -I "$BUILD/tools/mlir/include" "$csrc/AIC.td")
  "${tblgen[@]}" -gen-dialect-decls -o "$gen/AICDialect.h.inc"
  "${tblgen[@]}" -gen-dialect-defs  -o "$gen/AICDialect.cpp.inc"
  "${tblgen[@]}" -gen-op-decls      -o "$gen/AICOps.h.inc"
  "${tblgen[@]}" -gen-op-defs       -o "$gen/AICOps.cpp.inc"

  read -r -a flags <<< "$("$BUILD/bin/llvm-config" --cxxflags)"
  py_inc=$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("include"))')
  suffix=$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
  "${CXX:-c++}" "${flags[@]}" -fPIC -shared -I"$gen" -I"$py_inc" -I"$inc" \
    -I"$BUILD/tools/mlir/include" "$csrc/AIC.cpp" -L"$BUILD/lib" \
    -Wl,-rpath,"$BUILD/lib" -lMLIRIR -lMLIRSideEffectInterfaces -lLLVMSupport \
    -o "$gen/_aic_compute$suffix"
  mv "$gen/_aic_compute$suffix" "$dest/"
  echo "== built $dest/_aic_compute$suffix"
}

if [[ $COMPUTE_ONLY == 1 ]]; then
  build_compute_dialect
  exit 0
fi

# 1. source at the pinned commit
if [ ! -f "$SRC/llvm/CMakeLists.txt" ]; then
  if [ "$FETCH" = 0 ]; then
    echo "error: $SRC/llvm is missing and --no-fetch was given" >&2
    exit 1
  fi
  echo "== fetching llvm-project @ $PIN (several GB on the first run)"
  git -C "$REPO" submodule update --init --depth 1 third_party/llvm-project ||
    git -C "$REPO" submodule update --init third_party/llvm-project
fi

if [[ -e "$SRC/.git" ]]; then
  have=$(git -C "$SRC" rev-parse HEAD)
  if [[ "$have" != "$PIN" ]]; then
    echo "LLVM is at $have. Run 'git submodule update --init third_party/llvm-project' to select $PIN." >&2
    exit 1
  fi
else
  echo "Using local LLVM sources without Git metadata. Verify the revision matches $PIN." >&2
fi

# Configure host execution and the NVPTX code generator in the same build.
HOST_ARCH=$(uname -m | sed 's/^x86_64$/X86/; s/^aarch64$/AArch64/')
CMAKE_BIN=${CMAKE:-cmake}
"$PYTHON_BIN" -c 'import nanobind' || {
  echo "Install build dependencies with '$PYTHON_BIN -m pip install -r requirements.txt'." >&2
  exit 1
}

if [ ! -f "$BUILD/CMakeCache.txt" ]; then
  # Shared libraries also keep individual AArch64 links within branch range.
  "$CMAKE_BIN" -G Ninja -S "$SRC/llvm" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DLLVM_ENABLE_PROJECTS=mlir \
    -DLLVM_TARGETS_TO_BUILD="$HOST_ARCH;NVPTX" \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
    -DLLVM_APPEND_VC_REV=OFF \
    -DPython3_EXECUTABLE="$PYTHON_BIN" \
    -DPython_EXECUTABLE="$PYTHON_BIN"
else
  echo "== reusing $BUILD/CMakeCache.txt"
  if ! grep -Fqx "Python_EXECUTABLE:UNINITIALIZED=$PYTHON_BIN" "$BUILD/CMakeCache.txt" &&
     ! grep -Fqx "Python_EXECUTABLE:FILEPATH=$PYTHON_BIN" "$BUILD/CMakeCache.txt"; then
    echo "Interpreter changed. Use the original Python or move build/ aside before rebuilding." >&2
    exit 1
  fi
fi

if [[ $CONFIGURE_ONLY == 1 ]]; then
  exit 0
fi

"$CMAKE_BIN" --build "$BUILD" --parallel "$JOBS"
build_compute_dialect
echo "Build complete. Run 'source scripts/env.sh' from the repository root."
