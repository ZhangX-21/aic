# 从源码编译 AIC

[返回项目首页](../README.md) · [常用环境变量](../README.md#configuration) · [编译器架构](architecture.md)

第一次使用时，建议先在 CPU 上运行示例，查看生成的 MLIR。CUDA 和 SGLang 都是可选项。

## 1. 准备环境

在 Linux 上用 Git 克隆仓库，进入包含 `aic/`、`scripts/` 和 `.gitmodules` 的仓库根目录。以下命令使用 Bash。需要 Git、支持 C++17 的编译器、Python 开发头文件和足够的磁盘空间。LLVM 源码和中间产物会占用数 GB 以上。

AIC 要求 PyTorch 2.11 或更高版本，建议使用 Python 3.12。已有兼容环境时，激活该环境并跳过前两条命令。使用 GPU 时，请先在目标环境中安装与机器匹配的 CUDA 版 PyTorch，再执行最后一条命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

[依赖清单](../requirements.txt)包含 PyTorch、islpy、CMake、Ninja 和 MLIR Python 绑定所需的依赖。

## 2. 编译 LLVM、MLIR 和 AIC Dialect

```bash
JOBS=4 PYTHON="$(command -v python)" bash scripts/build_mlir.sh
```

[构建脚本](../scripts/build_mlir.sh)按以下顺序执行。

1. 初始化 `third_party/llvm-project` 子模块，使用仓库固定的 LLVM 提交 `8bf87b80`。
2. 使用 CMake 和 Ninja 构建宿主机目标、NVPTX、MLIR 共享库和 Python 绑定。仅运行 CPU 示例也会构建 NVPTX 代码生成器。
3. 用 `mlir-tblgen` 处理 [AIC.td](../aic/csrc/AIC.td)，再编译 [AIC.cpp](../aic/csrc/AIC.cpp)，得到 `_aic_compute` 扩展。

初次构建需要下载 LLVM 源码并编译大量 C++ 文件。内存有限时可把 `JOBS` 改为 `2`。使用同一环境重复执行构建命令可以继续增量编译。

| 场景 | 命令 |
| --- | --- |
| 只验证 CMake 配置 | `bash scripts/build_mlir.sh --configure-only` |
| 本地已有对应版本的 LLVM 源码 | `bash scripts/build_mlir.sh --no-fetch` |
| 已完整构建，只修改了 AIC 方言原生代码 | `bash scripts/build_mlir.sh --compute-only` |

## 3. 配置当前终端并验证

每次打开新终端，在仓库根目录重新激活 Python 环境，然后加载本地构建路径。

```bash
source .venv/bin/activate
source scripts/env.sh
python - <<'PY'
from mlir import ir
from aic.core.dialects.compute import register_dialect

with ir.Context() as ctx:
    register_dialect(ctx)
    assert ctx.is_registered_operation("aic.compute")
    assert ctx.is_registered_operation("aic.yield")
print("AIC dialect registered")
PY
```

如果使用已有环境，把第一行换成对应的激活命令。看到 `AIC dialect registered` 表示 MLIR Python 绑定和原生方言扩展均可使用。

## 4. 运行 CPU 示例

```bash
python examples/quickstart.py
AIC_TARGET=cpu AIC_TEST_DEVICE=cpu AIC_SCHEDULE=poly python tests/test_m0.py
```

第一条命令通过 `torch.compile(f, backend=aic.aic_backend)` 编译逐元素计算，并与 PyTorch 比较。第二条命令验证逐元素、广播加法、矩阵乘法和两层神经网络，预期有四行 `PASS`。

**`PASS` 只表示数值结果符合预期。** 即使整个图都回退到 PyTorch eager 模式，四项测试也可能全部通过。要确认 AIC 编译了矩阵乘法，可以对比两种 CPU 调度生成的 IR。

```bash
AIC_SCHEDULE=base python examples/matmul.py --dump-dir .cache/base
AIC_SCHEDULE=poly python examples/matmul.py --dump-dir .cache/poly
```

每次运行都会创建独立目录，检查数值结果并输出两个文件的路径。缺少任一文件时，示例会报错。两次生成的 `1_llvm.mlir` 都应包含 `llvm.func`。

查看 `0_input.mlir` 可以判断实际使用的调度。基线路径应有 `linalg.matmul`，Poly 路径应有 `scf.for`。如果 Poly 无法调度某个图，AIC 会打印原因并使用基线路径。

## 5. 可选的 NVIDIA GPU 验证

CUDA 路径支持计算能力 10.0 和 10.3，部分专用解码内核仅支持 10.0。请准备兼容的 NVIDIA 驱动、CUDA 版 PyTorch 和支持 PTX 8.8 的 CUDA 工具链。

```bash
(
  set -e
  python -c 'import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
  mkdir -p .cache
  dump=$(mktemp -d .cache/gpu.XXXXXX)
  echo "GPU dump directory: $dump"
  AIC_TARGET=cuda AIC_TEST_DEVICE=cuda AIC_DUMP_DIR="$dump" python tests/test_m0.py
  for file in gpu_kernels.mlir kernels.ptx; do
    test -s "$dump/$file" || { echo "Missing or empty $dump/$file" >&2; exit 1; }
  done
)
```

每次测试都创建新目录，避免误用上次生成的文件。`gpu_kernels.mlir` 和 `kernels.ptx` 非空说明 AIC 为至少一个图生成了 GPU 代码。同一次测试中，后续图可能覆盖之前的文件。

`AIC_TEST_DEVICE` 指定测试模型和输入所在的设备。`AIC_TARGET` 只限制编译目标，不会移动张量。`AIC_SCHEDULE` 控制 CPU 调度。要在 CUDA 上跳过 Direct 路径，请设置 `AIC_COMPILE_MODE=poly`。更多选项见[常用环境变量](../README.md#configuration)。

## 6. 回归与排查

请在完整构建后的 Git 仓库根目录执行以下命令。方言测试和审计脚本依赖 `build/bin/mlir-translate` 和 `build/bin/opt`，部分测试还会读取 `build/tools/mlir/include/` 下生成的头文件。

```bash
python -m pip install 'pytest>=9'
python -m pytest -q -rs tests
python scripts/audit_compiler_paths.py --check
python scripts/audit_dialects.py --check
```

- CMake 版本低于 3.20 时，用 `CMAKE=/path/to/cmake bash scripts/build_mlir.sh` 指定新版程序。
- 遇到 `No module named mlir`，先检查构建是否成功，再执行 `source scripts/env.sh`。
- 更换 Python 解释器或移动仓库后，建议先把原 `build/` 目录移到其他位置，再完整构建。CMake 缓存会记录绝对路径，原生扩展也依赖 Python ABI。
- `aic/module/` 和 `aic/integration/` 包含模型及框架适配。部分路径要求配套的 SGLang 接口、算子定义或多卡通信环境。使用 `pytest -rs` 可以查看跳过原因。
