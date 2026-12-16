"""Reproduce numerical results and verify their certificates."""

import sys
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
if __name__ == "__main__":
    import os
    if not (sys.flags.isolated and sys.flags.utf8_mode and sys.dont_write_bytecode):
        os.execv(sys.executable, [sys.executable, "-I", "-X", "utf8", "-B", *sys.argv])
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    os.environ.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)

from pathlib import Path
import argparse
import json
import subprocess
import sys
import time
import zipfile
import gzip
import shutil
import tempfile
import uuid
import hashlib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def validate(root):
    """Check scientific files; leave documentation and local work unpinned."""
    import re
    from pathlib import PurePosixPath

    folders = {"code", "tests", "inputs", "certificates", "data", "results", "figures"}
    manifest = root / "SCIENTIFIC_SHA256SUMS.txt"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Missing scientific manifest")
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise ValueError("Invalid scientific manifest entry")
        digest, name = match.groups()
        relative = PurePosixPath(name)
        if (relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name
                or "\\" in name or name in expected
                or (relative.parts[0] not in folders and name != "requirements.txt")):
            raise ValueError("Invalid scientific path: " + name)
        path = root.joinpath(*relative.parts)
        if any((root.joinpath(*relative.parts[:i])).is_symlink()
               for i in range(1, len(relative.parts) + 1)) or not path.is_file():
            raise ValueError("Missing or linked scientific file: " + name)
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("Scientific file changed: " + name)
        expected[name] = digest
    required = {"code/reproduce.py", "requirements.txt", "inputs/SOURCE.json"}
    if not required <= expected.keys():
        raise ValueError("Incomplete scientific manifest")
    actual = {"requirements.txt"}
    for folder in folders:
        for path in (root / folder).rglob("*"):
            if "__pycache__" in path.parts or path.name in {".DS_Store", "Thumbs.db"}:
                continue
            if path.is_symlink():
                raise ValueError("Linked scientific file: " + path.relative_to(root).as_posix())
            if path.is_file():
                actual.add(path.relative_to(root).as_posix())
    if actual != expected.keys():
        raise ValueError("Unlisted scientific files: " + ", ".join(sorted(actual - expected.keys())))
    return len(expected)


def core_platform():
    import platform
    import importlib.metadata
    import numpy as np
    bits = np.finfo(np.longdouble).nmant
    machine = platform.machine().lower()
    print(f"Core: {sys.platform} {machine}, Python {platform.python_version()}, longdouble.nmant={bits}", flush=True)
    if (sys.platform != "linux" or machine not in ("x86_64", "amd64")
            or sys.version_info[:2] != (3, 12) or bits != 63):
        raise RuntimeError("Core requires Linux x86-64, Python 3.12 and NumPy longdouble.nmant == 63.")
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, version = line.split("==")
            if importlib.metadata.version(name) != version:
                raise RuntimeError("Install the pinned dependencies before running Core: "+line)


def main(output, full=False, database=None, quick=True):
    start = time.perf_counter()
    validate(ROOT)
    import os
    for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[name]="1"
    if full:
        core_platform()
    parent = Path(output).resolve()
    protected = {"code", "tests", "inputs", "certificates", "data", "results", "docs", "figures", "notebooks", "LICENSES"}
    if parent == ROOT or any(parent == ROOT / name or parent.is_relative_to(ROOT / name) for name in protected):
        raise ValueError("Select a results parent outside the scientific source folders.")
    parent.mkdir(parents=True, exist_ok=True)
    run_id = "ERE_" + ("Core" if full else "Quick") + "_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = parent / run_id
    if database is not None:
        database = Path(database).resolve()
    if output in [ROOT, ROOT / "data", ROOT / "certificates", ROOT / "inputs"]:
        raise ValueError(
            "Select a separate output directory to preserve the scientific inputs."
        )
    output.mkdir(parents=False, exist_ok=False)
    temporary_source = None
    if full and database is None:
        temporary_source = tempfile.TemporaryDirectory(prefix="eu23_source_")
        folder = Path(temporary_source.name)
        compressed = folder / "eu23.sqlite.gz"
        database = folder / "eu23.sqlite"
        with compressed.open("wb") as target:
            for part in sorted((ROOT / "inputs").glob("eu23_coefficients.sqlite.gz.part*")):
                with part.open("rb") as source:
                    shutil.copyfileobj(source, target)
        with gzip.open(compressed, "rb") as source, database.open("wb") as target:
            shutil.copyfileobj(source, target)
        compressed.unlink()

    def run(script, *args):
        log = Path(script).stem in {"identify_support","verify_menus","scenario_order","verify_guarantees","certify_frontiers"}
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", str(ROOT / script), *map(str, args)],
            stdout=subprocess.PIPE if log else None, cwd=ROOT
        )
        if log:
            folder=output/"checks"
            folder.mkdir(exist_ok=True,parents=True)
            (folder/(Path(script).stem+".txt")).write_bytes(result.stdout)
            print(result.stdout.decode("utf-8"),flush=True)
        result.check_returncode()

    if database is not None:
        with database.open("rb") as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=json.loads((ROOT/'inputs/SOURCE.json').read_text())['uncompressed_sha256']:
                raise ValueError("Coefficient database mismatch")
    if quick:
        run("code/check.py", "--output", output / "checks")
    run("code/consolidate.py", "--output", output)
    if full:
        from concurrent.futures import ThreadPoolExecutor
        def comparison():
            continuous = output / "data/continuous"
            run("code/continuous_beta.py", "--database", database,
                "--repository", ROOT, "--output", continuous)
            run("code/verify_continuous.py", "--database", database,
                "--repository", ROOT, "--production", continuous,
                "--output", output / "checks/continuous_independent.json")
        def extensions():
            dest=output/"data/guarantees"
            frontier_job.result()
            run("code/guarantees.py", ROOT, dest, 1)
            run("code/verify_guarantees.py", database, ROOT, dest)
            run("code/scenario_order.py", ROOT)
        pool=ThreadPoolExecutor(max_workers=3)
        frontier_job=pool.submit(run,"code/certify_frontiers.py", output/"data/frontiers")
        economic=pool.submit(comparison)
        extra_checks=pool.submit(extensions)
        args = ["--output", output / "matrix_replay"]
        if database is not None:
            args += ["--database", database]
        run("code/verify_matrices.py", *args)
        extra = ["--repository", ROOT, "--output", output / "safeguard",
                 "--intervals", output / "matrix_replay/exact_climate_only_intervals.json"]
        if database is not None:
            extra += ["--database", database]
        run("code/safeguard_sensitivity.py", *extra)
        check = ["--repository", ROOT, "--results", output / "safeguard",
                 "--output", output / "safeguard/independent_verification.json"]
        if database is not None:
            check += ["--database", database]
        run("code/verify_safeguard.py", *check)
    else:
        run("tests/test_safeguard.py", "--output", output / "safeguard_quick.json")
    if full:
        run("code/architecture_accounts.py", "--database", database,
            "--output", output / "architecture")
        run("code/verify_architecture_accounts.py", "--database", database,
            "--results", output / "architecture",
            "--output", output / "architecture/independent_verification.json")
        shutil.copytree(output / "architecture", output / "data/architecture", dirs_exist_ok=True)
    else:
        shutil.copytree(ROOT / "data/architecture", output / "data/architecture", dirs_exist_ok=True)
    if full:
        run("code/component_stress.py", "--database", database,
            "--policies", output / "data/architecture/policies.csv",
            "--output", output / "component_stress")
        shutil.copytree(output / "component_stress", output / "data/component_stress", dirs_exist_ok=True)
    else:
        shutil.copytree(ROOT / "data/component_stress", output / "data/component_stress", dirs_exist_ok=True)
    run("code/check_component_tables.py", "--results", output / "data/component_stress",
        "--output", output / "checks/component_quick.json")
    if full:
        run("code/independent_sensitivity.py", "--repository", ROOT,
            "--database", database, "--output", output / "sensitivity/results",
            "--baseline-intervals", output / "matrix_replay/exact_climate_only_intervals.json")
        run("code/constructive_search.py", "--repository", ROOT,
            "--database", database, "--previous", output / "sensitivity/results",
            "--output", output / "sensitivity/search_results")
        shutil.move(output / "sensitivity", output / "data/sensitivity_v7")
    else:
        shutil.copytree(ROOT / "data/sensitivity_v7", output / "data/sensitivity_v7", dirs_exist_ok=True)
        for name in ("frontiers","guarantees"):
            shutil.copytree(ROOT/"data"/name,output/"data"/name)
    if full:
        frontier_job.result()
    if not full:
        run("tests/test_results.py",output/"data")
    run("code/finalize_results.py", output/"data")
    run("code/check_sensitivity_tables.py", "--results", output / "data/sensitivity_v7",
        "--output", output / "checks/sensitivity_quick.json")
    run("code/check_architecture_tables.py", "--results", output / "data/architecture",
        "--output", output / "checks/architecture_quick.json")
    run("tests/test_response_edges.py")
    check_frontier = ["--intervals", output / "data/sensitivity_v7/results/exact_scenario_intervals.json",
                      "--output", output / "checks/primary_frontier.json"]
    if full:
        check_frontier += ["--database", database]
    run("code/check_primary_frontier.py", *check_frontier)
    controlled = output / "data/controlled"
    resistance = output / "data/resistance"
    reach = output / "data/reach"
    weighted = output / "data/weighted_costs"
    continuous = output / "data/continuous"
    if full:
        run("code/controlled_comparison.py", "--database", database, "--output", controlled)
        run("code/verify_controlled.py", "--database", database, "--results", controlled,
            "--output", controlled / "controlled_verification.json")
        run("code/inverse_payments.py", "--database", database, "--output", controlled)
        run("code/verify_inverse.py", "--database", database, "--results", controlled,
            "--output", controlled / "inverse_verification.json")
        run("code/resistance.py", "--database", database, "--out", resistance, "--add-interval")
        run("code/verify_resistance.py", "--database", database, "--data", resistance, "--out", resistance)
        run("code/reach_resistance.py", "--database", database, "--data", resistance, "--out", reach)
        run("code/weighted_costs.py", "--database", database, "--output", weighted)
        economic.result()
        extra_checks.result()
        pool.shutdown()
        run("code/identify_support.py", ROOT, reach)
        run("code/verify_menus.py", ROOT, output / "data")
    else:
        for folder in (controlled, resistance, reach, weighted, continuous):
            shutil.copytree(ROOT / "data" / folder.name, folder, dirs_exist_ok=True)
    if full:
        run("tests/test_results.py",output/"data")
    run("code/check_comparison_records.py", "--data", output / "data",
        "--output", output / "checks/comparison_records.json")
    run("code/check_weighted_costs.py", "--data", output / "data",
        "--output", output / "checks/weighted_frontier.json")
    run("code/check_reach_records.py", "--data", output / "data",
        "--output", output / "checks/reach_records.json")
    continuous_check = ["--data", continuous, "--repository", ROOT,
                        "--output", output / "checks/continuous_records.json"]
    if full:
        continuous_check += ["--verification", output / "checks/continuous_independent.json"]
    run("code/check_continuous_records.py", *continuous_check)
    run("code/tables.py", "--data", output / "data", "--output", output / "tables")
    run("tests/test_regression.py", "--output", output, *(["--full"] if full else []))
    report = {
        "source_coefficient_replay": full,
        "figure_generation": False,
        "analysis_seconds_before_archiving": time.perf_counter() - start,
        "run_id": run_id,
        "scope": (
            "Source coefficient replay, rational envelopes, regional certificates, original architectures and sensitivities, controlled two-rate comparisons, fixed-allocation payment bounds, resistance, reach from 14 through 23 complements, monitoring-cost frontiers and exhaustive continuous biodiversity-coefficient optimization at climate rates 0.18/0.27 with independent verification, 744 attained bounds and both assignment objectives under four guarantee combinations"
            if full
            else "Released records, arithmetic checks for 744 attained bounds and both objectives, independent coverage enumeration, monitoring-cost certificates, selected allocation and scenario arithmetic including reach from 14 through 23 complements, continuous-optimization certificates and finite response tests; national source accounts, continuous interval proofs and reach selections are precomputed inputs"
        ),
    }
    (output / "reproduction.json").write_text(json.dumps(report, indent=2) + "\n")
    archive = output.parent / (output.name + ".zip")
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as target:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                target.write(path, path.relative_to(output))
    if temporary_source is not None:
        temporary_source.cleanup()
    receipt = {**report, "wall_seconds_including_preparation_and_archive": time.perf_counter() - start,
               "results_directory": output.name, "archive": archive.name, "archive_bytes": archive.stat().st_size,
               "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
    receipt_path = parent / (run_id + ".run.json")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    (parent / "latest.json").write_text(json.dumps({"receipt": receipt_path.name}, indent=2) + "\n")
    print(f'Reproduction completed in {receipt["wall_seconds_including_preparation_and_archive"]:.1f} seconds including preparation and archiving.')
    print(f"Output archive: {archive.name}")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs", help="Parent folder for a new isolated run directory")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Replay all source coefficients and certificates",
    )
    parser.add_argument(
        "--database",
        type=Path,
        help="Optional exact uncompressed European coefficient database",
    )
    parser.add_argument("--no-figures", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--skip-quick",
        action="store_true",
        help="Use after code/check.py has completed",
    )
    args = parser.parse_args()
    main(
        args.output, args.full, args.database, not args.skip_quick
    )
