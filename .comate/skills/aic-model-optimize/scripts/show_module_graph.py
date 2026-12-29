"""Inventory SGLang calls in an AIC_DUMP_FX print_readable text file without executing it."""
import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path


CALL = re.compile(r"\btorch\.ops\.sglang\.(\w+)(?:\.(\w+))?\s*\(")
ID_POS = {"module_attention": 4, "module_mlp": 2}
FFN = {"module_ffn_mhc", "module_ffn", "module_mlp", "module_moe"}


def module_id(line, match):
    # Restrict extraction to the current overloads. Scalars elsewhere can be dimensions.
    pos = ID_POS.get(match[1])
    if pos is None or match[2] not in (None, "default"):
        return None
    try:
        call = ast.parse(line[match.start():].split(";")[0].strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(call, ast.Call):
        return None
    value = next((kw.value for kw in call.keywords if kw.arg == "module_id"), None)
    if value is None and len(call.args) > pos:
        value = call.args[pos]
    if isinstance(value, ast.Constant) and type(value.value) is int:
        return value.value
    return None


def inventory(text, paths):
    for number, line in enumerate(text.splitlines(), 1):
        for match in CALL.finditer(line.partition("#")[0]):
            row = dict(line=number, op=match[1], overload=match[2])
            identifier = module_id(line, match)
            if identifier is not None:
                row["module_id"] = identifier
                if identifier in paths:
                    row["path"] = paths[identifier]
            yield row


def infer_layers(nodes, config):
    if not isinstance(config, dict):
        raise ValueError("expected a model config object")
    n = config.get("num_hidden_layers")
    ratios = config.get("compress_ratios")
    dense = config.get("first_k_dense_replace")
    if (type(n) is not int or n < 1 or not isinstance(ratios, list) or len(ratios) != n
            or not all(type(r) is int for r in ratios) or type(dense) is not int or not 0 <= dense <= n):
        raise ValueError("check num_hidden_layers, compress_ratios and first_k_dense_replace")
    calls = [row for row in nodes if row["op"] in FFN or row["op"] == "module_attention"]
    if len(calls) != 2 * n:
        return None
    layers = []
    for i, (att, ffn) in enumerate(zip(calls[::2], calls[1::2])):
        if (att["op"] != "module_attention" or ffn["op"] not in FFN
                or (ffn["op"] == "module_mlp" and i >= dense)
                or (ffn["op"] == "module_moe" and i < dense)):
            return None
        layers.append(dict(layer=i, attention="MLA" if ratios[i] == -2 else "HCA",
                           compress_ratio=ratios[i], ffn="dense" if i < dense else "MoE",
                           attention_line=att["line"], ffn_line=ffn["line"]))
    return layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path, help="one *_full*.txt or *_split*.txt")
    parser.add_argument("--config", type=Path, help="opt in to EB_lite layer inference from config.json")
    parser.add_argument("--registry", type=Path, help="optional JSON array of module id/path entries")
    opt = parser.parse_args()
    try:
        paths = {}
        if opt.registry:
            records = json.loads(opt.registry.read_text())
            if not isinstance(records, list):
                raise ValueError("expected an array of module registrations")
            for item in records:
                if (not isinstance(item, dict) or type(item.get("id")) is not int
                        or not isinstance(item.get("path"), str) or item["id"] in paths):
                    raise ValueError("expected unique integer id and string path in each registration")
                paths[item["id"]] = item["path"]
        nodes = list(inventory(opt.dump.read_text(), paths))
        result = dict(counts=Counter(node["op"] for node in nodes), nodes=nodes)
        if not nodes:
            result["warning"] = "no direct torch.ops.sglang calls found in this text"
        if opt.config:
            layers = infer_layers(nodes, json.loads(opt.config.read_text()))
            if layers is None:
                result["warning"] = "not a complete alternating attention/FFN graph for this config"
            else:
                result["inferred_layers"] = layers
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
