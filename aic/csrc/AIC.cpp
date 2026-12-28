// Register into the MLIR context owned by the existing Python bindings.
#include <Python.h>
#include "mlir-c/Bindings/Python/Interop.h"
#include "mlir/CAPI/IR.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace mlir;
#include "AICDialect.h.inc"
#define GET_OP_CLASSES
#include "AICOps.h.inc"
#include "AICDialect.cpp.inc"
#define GET_OP_CLASSES
#include "AICOps.cpp.inc"

void aic::AICDialect::initialize() { addOperations<ComputeOp, YieldOp>(); }

LogicalResult aic::ComputeOp::verifyRegions() {
  if (getOpKind().empty() || getOrigin().empty())
    return emitOpError("requires nonempty op_kind and origin");
  if (!getBody().hasOneBlock() || getBody().front().getNumArguments())
    return emitOpError("requires one block without arguments");
  Block &block = getBody().front();
  if (block.empty() || !isa<YieldOp>(block.back()))
    return emitOpError("requires an aic.yield terminator");
  if (!getNumResults() || !llvm::equal(block.back().getOperandTypes(), getResultTypes()))
    return emitOpError("yield types must match nonempty result list");
  auto check = getBody().walk([&](Operation *op) {
    if (isa<ComputeOp>(op) || !isMemoryEffectFree(op)) {
      op->emitError("nested compute or memory effect inside aic.compute");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(check.wasInterrupted());
}

static PyObject *registerDialect(PyObject *, PyObject *capsule) {
  MlirContext ctx = mlirPythonCapsuleToContext(capsule);
  if (!ctx.ptr)
    return nullptr;
  unwrap(ctx)->getOrLoadDialect<aic::AICDialect>();
  Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"register_dialect", registerDialect, METH_O, "Load aic in a context."},
    {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_aic_compute", nullptr,
                             -1, methods};
PyMODINIT_FUNC PyInit__aic_compute() { return PyModule_Create(&module); }
