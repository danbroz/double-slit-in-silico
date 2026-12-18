"""Compare the full published and freshly computed output trees.

Use identical plotting and simulation revisions for the two trees. Progress logs
and elapsed times are run-specific. Compare the internal blinding audits and
check that new commitment hashes replace the old ones. The keys are ephemeral,
so the checker cannot replay those HMAC checks after the experiment ends.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def compare(base, new, detailed=False):
    primary = {"results", "results_waves", "results_fair"}
    found, errors, changes = [], [], []
    if base.resolve() == new.resolve():
        raise ValueError("Use two different directories")

    def inventory(root):
        return {
            file.relative_to(root)
            for folder in primary
            for file in (root / folder).rglob("*")
            if file.is_file() and file.suffix != ".log"
        }

    expected = inventory(base)
    actual = inventory(new)
    for prefix in primary:
        if not any(path.parts[0] == prefix for path in expected):
            errors.append((prefix, "empty or missing reference directory"))
    for path in sorted(actual - expected):
        errors.append((str(path), "unexpected file"))
    for path in sorted(expected - actual):
        errors.append((str(path), "missing file"))

    def check(path, before, after, wave):
        if type(before) is not type(after):
            errors.append((path, "type mismatch", type(before).__name__, type(after).__name__))
            return
        if isinstance(before, dict):
            if before.keys() != after.keys():
                errors.append((path, "key mismatch", list(before.keys() ^ after.keys())))
            for k in before:
                if k not in after:
                    continue
                if k in ("total_seconds", "train_seconds"):
                    continue
                if k == "commitment_roots":
                    if (
                        not after[k]
                        or before[k].keys() != after[k].keys()
                        or len(set(after[k].values())) != len(after[k])
                        or any(
                            not re.fullmatch(r"[0-9a-f]{64}", a) or before[k][j] == a
                            for j, a in after[k].items()
                        )
                    ):
                        errors.append((path, "invalid/reused roots"))
                    continue
                check(path + "/" + k, before[k], after[k], wave)
        elif isinstance(before, list):
            if len(before) != len(after):
                errors.append((path, "length", len(before), len(after)))
            for i, (a, b) in enumerate(zip(before, after)):
                check(f"{path}/{i}", a, b, wave)
        else:
            if before == after:
                return
            if (
                isinstance(before, float)
                and isinstance(after, (float, int))
                and wave
                and np.isclose(after, before, atol=1e-12, rtol=1e-10)
            ):
                changes.append((path, before, after, abs(before - after)))
            else:
                errors.append((path, before, after))

    for prefix in sorted(primary):
        wave = prefix == "results_waves"
        for rel in sorted(p for p in expected if p.parts[0] == prefix):
            b = base / rel
            name = str(rel)
            r = new / name
            if not r.is_file():
                found.append((name, "missing", "", sha(b), ""))
                continue
            a0, a1 = sha(b), sha(r)
            n_err = len(errors)
            n_ch = len(changes)
            members = ""
            if b.suffix == ".json":
                bp = json.loads(b.read_text())
                rp = json.loads(r.read_text())
                if b.name == "results.json":
                    au = rp["blinding_audit"]
                    n_expected = 1200 if prefix == "results" else 2400
                    if (
                        au["trials"] != n_expected
                        or au["protocol_violations"]
                        or not all(
                            au[k]
                            for k in (
                                "all_commitment_roots_match",
                                "all_hmacs_verify",
                                "all_readouts_locked_before_unblinding",
                            )
                        )
                    ):
                        errors.append((name, "failed audit"))
                    if rp.get("quick"):
                        errors.append((name, "quick mode"))
                check(name, bp, rp, wave)
            elif b.suffix == ".npz":
                with np.load(b, allow_pickle=False) as old, np.load(r, allow_pickle=False) as fresh:
                    members = len(old.files)
                    if set(old.files) != set(fresh.files):
                        errors.append((name, "mismatched array lists"))
                    for k in sorted(set(old.files) & set(fresh.files)):
                        x, y = old[k], fresh[k]
                        if x.shape != y.shape or x.dtype != y.dtype:
                            errors.append((name, k, "shape/dtype"))
                            continue
                        if np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
                            continue
                        if x.dtype.kind not in "fc":
                            errors.append((name, k, "non-floating array changed"))
                            continue
                        diff = float(np.abs(x - y).max())
                        if wave and np.allclose(y, x, atol=1e-12, rtol=1e-10, equal_nan=True):
                            changes.append((name + "/" + k, "array", "max absolute", diff))
                        else:
                            errors.append((name, k, "max absolute", diff))
            elif b.suffix == ".pt":
                import torch

                t1 = torch.load(b, weights_only=True, map_location="cpu")
                t2 = torch.load(r, weights_only=True, map_location="cpu")
                members = len(t1)
                if set(t1) != set(t2):
                    errors.append((name, "mismatched tensor lists"))
                for k in sorted(set(t1) & set(t2)):
                    if t1[k].shape != t2[k].shape or t1[k].dtype != t2[k].dtype:
                        errors.append((name, k, "tensor shape/dtype"))
                    elif not torch.equal(t1[k], t2[k]):
                        errors.append((name, k, "tensor changed"))
            elif b.suffix == ".csv":
                if a0 != a1:
                    with b.open(newline="") as left, r.open(newline="") as right:
                        x, y = list(csv.reader(left)), list(csv.reader(right))
                    if x != y:
                        errors.append((name, "csv changed", len(x), len(y)))
            elif b.suffix == ".png":
                if a0 != a1:
                    from PIL import Image

                    with Image.open(b) as im1, Image.open(r) as im2:
                        if im1.mode != im2.mode or not np.array_equal(
                            np.asarray(im1.convert("RGBA")), np.asarray(im2.convert("RGBA"))
                        ):
                            errors.append((name, "pixels changed"))
            else:
                errors.append((name, "unhandled"))
            result = (
                "different"
                if len(errors) > n_err
                else "within tolerance"
                if len(changes) > n_ch
                else "byte identical"
                if a0 == a1
                else "same content"
            )
            found.append((name, result, members, a0, a1))
    for prefix in sorted(primary):
        print(prefix, Counter((Path(n).suffix, v) for n, v, *_ in found if n.split("/")[0] == prefix))
    print("Differences outside tolerance", len(errors), errors[:6])
    print(
        "Floating-point differences within tolerance",
        len(changes),
        sorted(changes, key=lambda v: -v[-1])[:3],
    )
    if detailed:
        Path(detailed).mkdir(parents=True, exist_ok=True)
        with (Path(detailed) / "output-comparison.csv").open("w") as f:
            wr = csv.writer(f)
            wr.writerow(
                ("artifact", "comparison", "arrays_or_tensors", "archived_sha256", "rerun_sha256")
            )
            wr.writerows(found)
        (Path(detailed) / "differences.json").write_text(
            json.dumps({"outside_tolerance": errors, "numerical_roundoff": changes}, indent=2)
        )
    return bool(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("rerun", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    raise SystemExit(int(compare(args.archive, args.rerun, args.report)))
