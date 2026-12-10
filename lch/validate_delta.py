"""Pre-submission check of a ΔW file, run as a guarded child process before every ``wb submit-delta``.

Compares the ΔW ``.npz`` against the base tensors recorded in the inventory (names and shapes) and prints a JSON
verdict. *Errors* block the submission (the harness does not send it), because the server would reject it or score
it invalid, and an accepted invalid submission would replace an earlier valid one:

- a ΔW name that is not a base tensor, or that is ambiguous across files;
- a shape that differs from the base tensor's;
- non-finite values, or a non-numeric dtype.

*Warnings* are reported but do not block (the task text decides what is allowed): a dtype other than float32, an
all-zero ΔW. It also reports per-tensor nonzero counts, the overall L0 fraction over the base parameters of every
tensor in the inventory, and the rank of each 2-D ΔW, so the model can check the task's edit budget itself.

    python validate_delta.py DELTA.npz INVENTORY.json
"""
from __future__ import annotations

import json
import sys


def validate(delta_path: str, inventory: dict) -> dict:
    import numpy as np
    shapes: dict[str, list[list[int]]] = {}
    total = 0
    for tensors in inventory.get("arrays", {}).values():
        for name, t in tensors.items():
            shapes.setdefault(name, []).append(t["shape"])
            total += int(t["numel"])
    errors, warnings, per = [], [], {}
    try:
        z = np.load(delta_path, allow_pickle=False)
    except Exception as e:  # noqa: BLE001  (any load failure is a blocking error, reported to the model)
        return {"ok": False, "errors": [f"cannot load {delta_path}: {type(e).__name__}: {e}"], "warnings": []}
    if not hasattr(z, "files"):
        return {"ok": False, "errors": [f"{delta_path} must be an .npz archive of named arrays"], "warnings": []}
    nnz_total = 0
    with z:
        if not z.files:
            errors.append("the archive contains no arrays")
        for name in z.files:
            arr = z[name]
            entry = {"shape": [int(s) for s in arr.shape], "dtype": str(arr.dtype)}
            base = shapes.get(name)
            if base is None:
                errors.append(f"{name}: not a base tensor name")
            elif len(base) > 1 and entry["shape"] not in base:
                errors.append(f"{name}: shape {entry['shape']} matches none of the base tensors named {name}: {base}")
            elif len(base) == 1 and entry["shape"] != base[0]:
                errors.append(f"{name}: shape {entry['shape']} != base shape {base[0]}")
            if not np.issubdtype(arr.dtype, np.number):
                errors.append(f"{name}: dtype {arr.dtype} is not numeric")
            else:
                if not np.all(np.isfinite(arr)):
                    errors.append(f"{name}: contains NaN or inf")
                if arr.dtype != np.float32:
                    warnings.append(f"{name}: dtype {arr.dtype} (the base weights are usually float32)")
                nnz = int(np.count_nonzero(arr))
                entry["nonzero"] = nnz
                nnz_total += nnz
                if arr.ndim == 2 and nnz:
                    entry["rank"] = int(np.linalg.matrix_rank(np.asarray(arr, dtype=np.float64)))
            per[name] = entry
    if not errors and nnz_total == 0:
        warnings.append("every ΔW entry is zero: this submission changes nothing")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "tensors": per,
            "nonzero_total": nnz_total, "base_params_total": total,
            "l0_fraction_of_public_arrays": (nnz_total / total) if total else None}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(json.dumps({"ok": False, "errors": ["usage: validate_delta.py DELTA.npz INVENTORY.json"]}))
        return 2
    with open(argv[1], encoding="utf-8") as f:
        inv = json.load(f)
    print(json.dumps(validate(argv[0], inv)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
