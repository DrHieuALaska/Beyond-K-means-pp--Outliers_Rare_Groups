import argparse
import json
import platform
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_info, threadpool_limits

from .config import SCENARIO_DATASETS, load_config
from .evaluation.benchmark import benchmark
from .evaluation.pool_pilot import benchmark_pool, pool_deltas
from .evaluation.results import compare_to_paper, load_paper_reference, paired_deltas, summarize, write_csv


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _environment():
    root = Path(__file__).parent
    sources = {path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
               for path in sorted(root.rglob("*.py"))}
    return {
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {package: version(package) for package in ("numpy", "scipy", "scikit-learn", "threadpoolctl", "joblib")},
        "threadpools": threadpool_info(), "source_files_sha256": sources,
    }


def run(config_path, data_dir, output=None, progress=print):
    config = load_config(config_path)
    start = datetime.now(timezone.utc)
    if output is None:
        output = Path("results", config["name"], start.strftime("%Y%m%dT%H%M%S%fZ"))
    output = output.absolute()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    reference = load_paper_reference(config, config_path) if "paper_reference" in config else None
    if reference is not None and not {"uniform", "kmeans_pp"} <= set(config["methods"]):
        raise ValueError("Paper comparison requires both uniform and kmeans_pp")

    with threadpool_limits(limits=1):
        environment = _environment()
        runner = benchmark_pool if "pool_pilot" in config else benchmark
        rows, datasets = runner(config, data_dir, progress)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.staging-", dir=output.parent) as temporary_dir:
        staging = Path(temporary_dir)
        write_csv(staging / "runs.csv", rows)
        write_csv(staging / "summary.csv", summarize(rows))
        if config["dataset"] in SCENARIO_DATASETS:
            deltas = paired_deltas(rows)
            if deltas:
                write_csv(staging / "paired_deltas.csv", deltas)
        if "pool_pilot" in config:
            deltas = pool_deltas(config, rows)
            if deltas:
                write_csv(staging / "pool_deltas.csv", deltas)
        if reference is not None:
            write_csv(staging / "paper_comparison.csv", compare_to_paper(rows, reference))
            _write_json(staging / "paper_reference.json", {config["dataset"]: reference})
            config = {**config, "paper_reference": "paper_reference.json"}
        _write_json(staging / "config.json", config)
        _write_json(staging / "metadata.json", {
            "started_utc": start.isoformat(), "config_source": config_path.name, "run_count": len(rows),
            "datasets": datasets, "environment": environment,
        })
        staging.rename(output)
    return output, len(rows)


def main():
    parser = argparse.ArgumentParser(description="Run a k-means benchmark from a JSON config")
    parser.add_argument("config", type=Path, help="Experiment config")
    parser.add_argument("--data-dir", type=Path, default=Path("data/cache"), help="Cloud download/cache directory")
    parser.add_argument("--output", type=Path, help="New directory for the result files")
    args = parser.parse_args()
    try:
        output, count = run(args.config, args.data_dir, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Experiment failed: {error}\n")
    print(f"Wrote {count} runs to {output}")


if __name__ == "__main__":
    main()
