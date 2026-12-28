"""Exercise the live checks with in-memory fixtures and no repository snapshots."""

import pytest
from mlir import ir

from aic.core.dialects import arith
from aic.core.ir.builder import Value

from scripts import audit_dialects as audit, probe_dialects as probes


def test_probe_report(capsys):
    rows = {"my.op": ["builder", "my.py:1"], "my.on": ["binding", "my.py:2"]}
    record = dict(result="typed", ir=["%r1 = my.op %x, %y"], actual=["T"], expected=["T"],
                  types={"%x": "T", "%y": "T"}, mutations={"%y": "mlir", "%x": "builder"})
    audit.report(rows, {"my.op": {"typed": 1}}, {"my.op": record})
    header, row = capsys.readouterr().out.splitlines()
    fields = dict(zip(header.split("\t"), row.split("\t"), strict=True))
    assert fields["api"] == "my.op"
    assert fields["observed_returns"] == "typed"
    assert fields["operand_stages"] == "%x=builder,%y=mlir"
    assert fields["fixture_ir"] == record["ir"][0]


def test_live_checks_detect_missing_or_invalid_probes():
    rows = {"my.op": ["builder"]}
    valid = dict(result="void", ir=["my.op %x"], actual=[], expected=[], types={"%x": "T"}, mutations={"%x": "mlir"})
    audit.check_probes(rows, {"my.op": valid})
    with pytest.raises(SystemExit, match="missing or obsolete"):
        audit.check_probes(rows, {})
    for change in (
        {"fixture_error": "could not verify sample"}, {"ir": []}, {"actual": ["T"]},
        {"result": "raw"}, {"mutations": {}}, {"mutations": {"%z": "mlir"}},
        {"mutations": {"%x": "accepted-valid"}}, {"family": "mlir-pass"}, {"family": "partial"},
    ):
        with pytest.raises(SystemExit, match="my.op"):
            audit.check_probes(rows, {"my.op": {**valid, **change}})


def test_equal_type_results_keep_definition_order():
    lines = ["%x, %y = example.pair"]
    probes.check_results(lines, ("%x", "%y"))
    with pytest.raises(ValueError, match="SSA names"):
        probes.check_results(lines, ("%y", "%x"))


def test_variants_distinguish_dimensions():
    changes = dict(probes.variants("vector<2x4xf32>"))
    assert changes["first"] == "vector<3x4xf32>"
    assert changes["last"] == "vector<2x7xf32>"
    assert changes["i16"] == "vector<2x4xi16>"
    assert "scalable" not in changes
    assert dict(probes.variants("vector<4xf32>"))["scalable"] == "vector<[4]xf32>"


def test_probe_compares_result_types_in_mlir():
    def emit(builder, x, result_type):
        value = arith.addf(builder, x, x, "vector<4x f32>")
        return Value(value, result_type)

    with ir.Context():
        record = probes.exercise(arith.addf, ("%x", "%x", "vector<4x f32>"), {})
        assert record["variants"]["ty.first"] == "pass"
        assert record["result"] == "typed"
        assert record["actual"] == record["expected"] == ["vector<4xf32>"]
        assert "vector<4x f32>" in record["ir"][0]
        assert probes.exercise(emit, ("%x", "vector<4xi32>"), {})["result"] == "type-review"


def test_binding_probe_consumes_alternate_result_metadata():
    def emit(builder, x, ty):
        value = arith.addf(builder, x, x, ty)
        return Value(value, "vector<2xf32>") if " <" in ty else value

    sample = (("%x", "vector<4xf32>"), {})
    with ir.Context():
        baseline = probes.exercise(emit, *sample)
        with pytest.raises(ValueError, match="incorrect result metadata"):
            probes.check_bindings(emit, sample, "my.op", baseline)
