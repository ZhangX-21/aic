// Pure tensor computation boundaries. Shape and element types use builtin MLIR.
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def AIC_Dialect : Dialect {
  let name = "aic";
  let cppNamespace = "::aic";
}

def AIC_ComputeOp : Op<AIC_Dialect, "compute", [SingleBlock, RecursiveMemoryEffects]> {
  let summary = "Group a tensor computation with implicit SSA captures";
  let arguments = (ins StrAttr:$op_kind, StrAttr:$origin);
  let results = (outs Variadic<AnyRankedTensor>:$outputs);
  let regions = (region AnyRegion:$body);
  let hasRegionVerifier = 1;
}

def AIC_YieldOp : Op<AIC_Dialect, "yield",
                      [Terminator, HasParent<"ComputeOp">, Pure]> {
  let summary = "Return tensor results in source operator order";
  let arguments = (ins Variadic<AnyRankedTensor>:$values);
}
