from pathlib import Path
from statistics import mean, stdev
from collections import Counter, defaultdict
import csv
import hashlib
import math

PAPER = Path(__file__).resolve().parent
DATA = PAPER / "data"
CASES = PAPER.parent / "evaluation" / "manifests" / "test_cases.csv"
SIZES = {"FMB": 99, "LLVIP": 44, "M3FD": 31}
DEG9 = ("VIS_lowlight", "VIS_haze", "VIS_noise", "IR_lowcontrast", "IR_stripes",
        "IR_noise", "VIS_compound", "IR_compound", "BOTH_compound")
FUSION = ("SD", "MI", "EN", "CC", "SCD", "VIF")
RESTORATION = ("vis_PSNR", "vis_SSIM", "ir_PSNR", "ir_SSIM")
SEEDS = ("42", "123", "3407")
IMAGE_BASELINES = ("ReCoFuse", "SHIP", "LRRNet", "MRFS", "Text-IF", "U2Fusion")
CONDITION_BASELINES = ("SpeciFuse", "OmniFuse", "CrossFuse", "DCEvo")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def case_key(r):
    return r["dataset"], r["pair_id"], r["condition"]


def check_integrity():
    records = rows(DATA / "file_hashes.csv")
    if len(records) != len({r["path"] for r in records}):
        raise ValueError("Duplicate file in integrity manifest")
    for row in records:
        path = PAPER.parent / row["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"File hash mismatch: {path}")
    checkpoints = rows(DATA / "checkpoints.csv")
    if [r["seed"] for r in checkpoints] != list(SEEDS):
        raise ValueError("Formal checkpoint seed list differs")
    for r in checkpoints:
        path = PAPER.parent / r["inference_path"]
        if r["step"] != "10000" or path.stat().st_size != int(r["inference_bytes"]):
            raise ValueError(f"Incorrect formal checkpoint metadata: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["inference_sha256"]:
            raise ValueError(f"Formal inference checkpoint hash mismatch: {path}")


def number(row, metric):
    value = float(row[metric])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {metric}: {row}")
    return value


def locked_cases():
    case_rows = rows(CASES)
    expected = {case_key(r): r["input_hash"] for r in case_rows}
    if len(expected) != len(case_rows) or len(expected) != 1740:
        raise ValueError("Locked case count or uniqueness mismatch")
    groups = Counter((d, c) for d, _, c in expected)
    if groups != {(d, c): n for d, n in SIZES.items() for c in (*DEG9, "CLEAN")}:
        raise ValueError("Unexpected locked case distribution")
    return expected


def from_images(path, metrics, expected):
    records = rows(path)
    found = {case_key(r): r["input_hash"] for r in records}
    if found != expected or len(records) != len(expected):
        raise ValueError(f"Case keys, hashes or record count differ for {path}")
    grouped = defaultdict(list)
    for r in records:
        if r["condition"] in DEG9:
            grouped[r["dataset"], r["condition"]].append(r)
    return {(d, k): mean(mean(number(r, k) for r in grouped[d, c]) for c in DEG9)
            for d in SIZES for k in metrics}


def from_conditions():
    archive = rows(DATA / "baselines" / "condition_means.csv")
    by_key = {(r["model"], r["dataset"], r["condition"]): r for r in archive}
    expected = {(m, d, c) for m in CONDITION_BASELINES for d in SIZES for c in DEG9}
    if set(by_key) != expected or len(expected) != len(archive):
        raise ValueError("Missing or repeated baseline condition mean")
    for (_, d, _), row in by_key.items():
        if int(row["n_inputs"]) != SIZES[d]:
            raise ValueError(f"Unexpected condition sample count: {row}")
    return {m: {(d, k): mean(number(by_key[m, d, c], k) for c in DEG9)
                for d in SIZES for k in FUSION} for m in CONDITION_BASELINES}


def check_table(path, subject, values, metrics):
    printed = rows(path)
    pairs = {(r[subject], r["dataset"]) for r in printed}
    if pairs != {(key, d) for key in values for d in SIZES} or len(pairs) != len(printed):
        raise ValueError(f"Incomplete table: {path}")
    for row in printed:
        for metric in metrics:
            key, dataset = row[subject], row["dataset"]
            precision = len(row[metric].split(".")[1])
            result = f"{values[key][dataset, metric]:.{precision}f}"
            if result != row[metric]:
                raise ValueError(f"{key}, {dataset}, {metric}: computed {result}, printed {row[metric]}")
    return len(printed) * len(metrics)


def main():
    check_integrity()
    expected = locked_cases()
    seed_values = {s: from_images(DATA / "RSSFuse" / f"seed_{s}.csv", FUSION + RESTORATION, expected)
                   for s in SEEDS}
    seed_mean = {key: mean(v[key] for v in seed_values.values()) for key in seed_values["42"]}
    seed_sd = {key: stdev(v[key] for v in seed_values.values()) for key in seed_values["42"]}
    baseline = from_conditions()
    for method in IMAGE_BASELINES:
        baseline[method] = from_images(DATA / "baselines" / f"{method}.csv", FUSION, expected)
    table1 = check_table(DATA / "table1.csv", "method", {**baseline, "RSSFuse": seed_mean}, FUSION)
    table2 = check_table(DATA / "table2.csv", "seed", {**seed_values, "mean": seed_mean, "sample_sd": seed_sd}, RESTORATION)
    print(f"Table 1: {table1} cells match. Table 2: {table2} cells match.")
    print("RSSFuse: 3 seeds x 1,740 unique locked cases; 1,566 cases per seed contribute to DEG9.")
    for k in FUSION:
        scores = [mean(seed_values[s][d, k] for d in SIZES) for s in SEEDS]
        print(f"{k}: {mean(scores):.6f} +/- {stdev(scores):.6f}")


if __name__ == "__main__":
    main()
