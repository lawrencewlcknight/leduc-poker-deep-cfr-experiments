"""Worker preflight, embedded in the Batch script without changing the trainer."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys


def pinned_packages(text):
    result = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s;]+)", line)
        if not match:
            raise ValueError(f"Expected an exact dependency pin: {line}")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in result:
            raise ValueError(f"Duplicate dependency pin: {name}")
        result[name] = match[2]
    if not result:
        raise ValueError("Empty dependency lock")
    return result


def verify_reference(repository, lock, reference):
    repository, lock = Path(repository), Path(lock)
    if hashlib.sha256(lock.read_bytes()).hexdigest() != reference["reference_environment_sha256"]:
        raise ValueError("Original dependency lock hash mismatch")
    if platform.python_version() != reference["python_version"]:
        raise ValueError(f"Use original Python {reference['python_version']}")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True
    ).strip()
    if commit != reference["original_commit"]:
        raise ValueError("Original Git revision mismatch")
    for name, expected in reference["source_sha256"].items():
        if hashlib.sha256((repository / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Original source hash mismatch: {name}")
    packages = pinned_packages(lock.read_text())
    for name, expected in packages.items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError(f"Original {name} version required: {expected}; installed {actual}")
    return {"verified": True, "git_commit": commit,
            "python_version": platform.python_version(), "packages": packages}


def main():
    repository, output, seed, run_id, kind, resume = sys.argv[1:]
    output = Path(output)
    reference = json.loads((output / "cohort.json").read_text())
    expected_claim = {"experiment_id": 34, "seed": int(seed), "run_id": run_id,
                      "kind": kind, "original_commit": reference["original_commit"],
                      "cohort_version": reference["cohort_version"],
                      "machine_type": reference["machine_type"],
                      "torch_num_threads": reference["torch_num_threads"],
                      "training_hours": reference["training_hours"]}
    claim_path = output / "cloud_run_claim.json"
    if resume == "1" and json.loads(claim_path.read_text()) != expected_claim:
        raise ValueError("Resume requires a matching Experiment 34 cohort, hardware and seed/run claim")
    if resume == "0":
        claim_path.write_text(json.dumps(expected_claim, indent=2) + "\n")
    result = verify_reference(repository, output / "reference_environment_requirements.txt", reference)
    (output / "reference_verification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
