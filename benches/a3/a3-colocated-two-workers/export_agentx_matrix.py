# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Export AgentX results as CSV, or as XLSX sheets grouped by concurrency.

Standalone Python 3.10+. CSV uses only the standard library; XLSX requires
openpyxl (python3 -m pip install openpyxl). Neither mode imports model packages.
Example:
    python3 export_agentx_matrix.py /path/to/matrix --output metrics.csv
    python3 export_agentx_matrix.py /path/to/matrix --output metrics.xlsx
    python3 export_agentx_matrix.py /path/to/both /path/to/consistent_hash -o comparison.xlsx

Rows are metadata or metric.stat pairs. Profiling metrics keep their original
units and values; count is labelled in records. Warmup and device telemetry
are not mixed into profiling.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

SCENARIOS = {"both": "Program+KV", "consistent_hash": "Consistent Hash", "rr": "RR", "program": "Program", "kv": "KV"}
RUN_NAME = re.compile(r"^(?:(\d+)-)?(both|consistent_hash|rr|program|kv)-c([1-9]\d*)$")
STAT_ORDER = ("avg", "p50", "p90", "p95", "p99", "min", "max", "std", "p1", "p5", "p10", "p25", "p75", "count", "sum")
METRIC_ORDER = (
    "time_to_first_token",
    "time_to_second_token",
    "time_to_first_output_token",
    "request_latency",
    "decode_duration",
    "full_decode_duration",
    "inter_token_latency",
    "full_response_inter_token_latency",
    "output_token_throughput_per_user",
    "e2e_output_token_throughput_per_user",
    "full_response_output_token_throughput_per_user",
    "input_sequence_length",
    "output_sequence_length",
    "output_token_throughput",
    "input_token_throughput",
    "request_throughput",
    "request_count",
    "error_request_count",
    "request_error_rate",
)
META_ORDER = (
    "run_status",
    "artifact_status",
    "diagnostic",
    "arm",
    "concurrency",
    "actual_client_concurrency",
    "topology",
    "worker_count",
    "dp_per_worker",
    "total_dp_targets",
    "worker_success_deltas",
    "worker_components",
    "agentx_version",
    "transformers_version",
    "prefill_progress",
    "router_profile",
    "router_version",
    "router_sha256",
    "router_connection",
    "router_source_tag",
    "router_source_commit",
    "program_scheduling",
    "router_policy_default",
    "router_policy_program",
    "l0_cache",
    "l1_cache",
    "token_capacity_per_dp_rank",
    "benchmark_duration_s",
    "model",
    "dataset",
    "max_context_length",
    "random_seed",
    "schema_version",
    "aiperf_version",
    "benchmark_id",
    "start_time",
    "end_time",
    "was_cancelled",
    "submission_valid",
    "submission_invalid_reasons",
    "run_dir",
    "source_json",
)


@dataclass
class Experiment:
    directory: Path
    arm: str
    concurrency: int
    metadata: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)

    @property
    def column(self) -> str:
        return f"{SCENARIOS[self.arm]}_C{self.concurrency}"

    @property
    def source(self) -> Path:
        return self.directory / "artifacts/profile_export_aiperf.json"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def discover(matrix: Path) -> list[Experiment]:
    if not matrix.is_dir():
        raise ValueError(f"Matrix directory does not exist: {matrix}")
    plan_file = matrix / "plan.json"
    experiments = []
    if plan_file.is_file():
        plan = read_json(plan_file)
        items = plan.get("experiments") if isinstance(plan, dict) else None
        if not isinstance(items, list) or not items:
            raise ValueError(f"No experiments in {plan_file}")
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("directory"), str):
                raise ValueError(f"Invalid experiment in {plan_file}: {item!r}")
            # Plans record absolute container paths. Resolve the local copy by
            # basename so a downloaded matrix works on another host/Windows.
            name = PurePosixPath(item["directory"].replace("\\", "/")).name
            if name in ("", ".", ".."):
                raise ValueError(f"Invalid experiment directory: {item['directory']!r}")
            arm, concurrency = item.get("arm"), item.get("concurrency")
            if arm not in SCENARIOS or type(concurrency) is not int or concurrency < 1:
                raise ValueError(f"Invalid arm/concurrency in {plan_file}: {item!r}")
            relative = item.get("relative_directory")
            if relative is not None:
                if not isinstance(relative, str):
                    raise ValueError("relative_directory must be a string")
                parts = PurePosixPath(relative.replace("\\", "/"))
                if parts.is_absolute() or ".." in parts.parts or any(":" in part for part in parts.parts):
                    raise ValueError(f"Invalid relative experiment directory: {relative!r}")
                directory = matrix.joinpath(*parts.parts)
                if not directory.resolve().is_relative_to(matrix.resolve()):
                    raise ValueError("Experiment directory escapes the downloaded matrix")
            else:
                directory = matrix / name
            experiments.append(Experiment(directory, arm, concurrency))
    else:
        candidates = [(path, RUN_NAME.fullmatch(path.name)) for path in matrix.iterdir() if path.is_dir()]
        for path, match in sorted(candidates, key=lambda item: item[0].name):
            if match:
                experiments.append(Experiment(path, match[2], int(match[3])))
    if not experiments:
        raise ValueError(f"No experiment directories found in {matrix}; pass one matrix-... directory")
    columns = [experiment.column for experiment in experiments]
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate arm/concurrency columns in this matrix; export repeated trials separately")
    return experiments


def optional_json(path: Path, experiment: Experiment) -> Any:
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except (OSError, ValueError) as error:
        experiment.issues.append(f"Cannot read {path.name}: {error}")
        return None


def command(path: Path, experiment: Experiment, *, wrapped: bool = False) -> list[str] | None:
    data = optional_json(path, experiment)
    if data is None:
        return None
    if wrapped:
        data = data.get("argv") if isinstance(data, dict) else None
    if not isinstance(data, list) or not all(isinstance(value, str) for value in data):
        experiment.issues.append(f"Invalid command format: {path.name}")
        return None
    return data


def option(argv: list[str] | None, name: str) -> str | None:
    if argv is None:
        return None
    result = None
    for index, item in enumerate(argv):
        if item.startswith(name + "="):
            result = item[len(name) + 1 :]
        elif item == name and index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            result = argv[index + 1]
    return result


def collect(experiment: Experiment) -> None:
    directory, meta = experiment.directory, experiment.metadata
    meta.update(
        arm=experiment.arm,
        concurrency=experiment.concurrency,
        run_dir=str(directory),
        source_json=str(experiment.source),
    )
    state = optional_json(directory / "status.json", experiment)
    meta["run_status"] = (
        state.get("status", "not_recorded")
        if isinstance(state, dict)
        else ("not_recorded" if directory.exists() else "not_started")
    )
    if meta["run_status"] not in ("completed", "not_recorded"):
        experiment.issues.append(f"Run status is {meta['run_status']}")
    if isinstance(state, dict) and state.get("error"):
        experiment.issues.append(str(state["error"]))

    router = optional_json(directory / "configuration.json", experiment)
    versions = optional_json(directory.parent / "versions.json", experiment)
    if isinstance(versions, dict):
        for key in ("router_profile", "router_version", "router_sha256"):
            meta[key] = versions.get(key)
        receipt = versions.get("binary_receipt")
        if isinstance(receipt, dict):
            meta["router_source_tag"] = receipt.get("source_tag")
            meta["router_source_commit"] = receipt.get("source_commit")
        workers = versions.get("workers", {})
        meta["worker_components"] = {
            name: {key: row.get(key) for key in ("vllm", "vllm-ascend", "torch", "torch-npu")}
            for name, row in workers.items()
        }
        client = next((row["client"] for row in workers.values() if "client" in row), {})
        meta["agentx_version"] = client.get("agentx-harness")
        meta["transformers_version"] = client.get("transformers")
    if isinstance(router, dict):
        for key in ("topology", "dp_per_worker", "total_dp_targets"):
            meta[key] = router.get(key)
        meta["worker_count"] = len(router.get("worker_urls", []))
        meta["router_connection"] = router.get("connection")
        if router.get("arm") is not None and router["arm"] != experiment.arm:
            experiment.issues.append(f"Router arm {router['arm']!r} differs from planned {experiment.arm!r}")
        policy = router.get("policy") or {}
        if isinstance(policy, dict):
            meta.update(router_policy_default=policy.get("default"), router_policy_program=policy.get("program"))
        elif isinstance(policy, str):
            meta["router_policy_default"] = policy
        meta.update(l0_cache=router.get("l0"), l1_cache=router.get("l1"))
        if "program" in router:
            meta["program_scheduling"] = isinstance(router["program"], dict)
            if isinstance(router["program"], dict):
                meta["token_capacity_per_dp_rank"] = router["program"].get("token_capacity_per_dp_rank")

    workers = [
        command(directory / f"{name}-launch.json", experiment, wrapped=True) for name in ("worker112", "worker113")
    ]
    if not any(workers):
        workers = [command(directory / "worker-command.json", experiment, wrapped=True)]
    progress = []
    for worker in workers:
        if worker is None:
            continue
        enabled = False
        for item in worker:
            if item == "--enable-prefill-progress":
                enabled = True
            elif item == "--no-enable-prefill-progress":
                enabled = False
        progress.append(enabled)
    if progress:
        meta["prefill_progress"] = all(progress) if len(progress) == len(workers) else None
    observed = optional_json(directory / "worker-coverage.json", experiment)
    if isinstance(observed, dict):
        meta["worker_success_deltas"] = observed.get("deltas")
    client = command(directory / "client-command.json", experiment)
    actual = option(client, "--concurrency")
    if actual is not None:
        meta["actual_client_concurrency"] = actual
        if actual != str(experiment.concurrency):
            experiment.issues.append(f"Client concurrency {actual} differs from planned {experiment.concurrency}")
    for name, flag in (
        ("benchmark_duration_s", "--benchmark-duration"),
        ("model", "--model"),
        ("dataset", "--public-dataset"),
        ("max_context_length", "--max-context-length"),
        ("random_seed", "--random-seed"),
    ):
        meta[name] = option(client, flag)

    if not experiment.source.is_file():
        meta["artifact_status"] = "missing"
        experiment.issues.append("profile_export_aiperf.json is missing")
    else:
        try:
            data = read_json(experiment.source)
            if not isinstance(data, dict):
                raise ValueError("Export must be a JSON object")
            metrics = {
                name: value
                for name, value in data.items()
                if isinstance(value, dict) and isinstance(value.get("unit"), str)
            }
            if not any(
                isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                for metric in metrics.values()
                for key, value in metric.items()
                if key != "unit"
            ):
                raise ValueError("No numeric top-level profiling metrics found")
            experiment.metrics = metrics
            meta["artifact_status"] = "ok"
            for name in ("schema_version", "aiperf_version", "benchmark_id", "start_time", "end_time", "was_cancelled"):
                meta[name] = data.get(name)
            metadata = data.get("metadata") or {}
            if isinstance(metadata, dict):
                meta["submission_valid"] = metadata.get("submission_valid")
                meta["submission_invalid_reasons"] = metadata.get("submission_invalid_reasons")
            if data.get("was_cancelled") is True:
                experiment.issues.append("AgentX was_cancelled=true")
            if meta.get("submission_valid") is False:
                experiment.issues.append(f"AgentX submission invalid: {meta.get('submission_invalid_reasons')}")
        except (OSError, ValueError) as error:
            meta["artifact_status"] = "invalid"
            experiment.issues.append(f"Invalid profile_export_aiperf.json: {error}")
    meta["diagnostic"] = " | ".join(experiment.issues)


def ordered(values: set[str], preferred: tuple[str, ...]) -> list[str]:
    ranks = {name: index for index, name in enumerate(preferred)}
    return sorted(values, key=lambda name: (ranks.get(name, len(ranks)), name))


def cell(value: Any) -> Any:
    if value is None or isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def result_unit(metric: dict[str, Any], statistic: str) -> str:
    return "records" if statistic == "count" else str(metric["unit"])


def csv_rows(experiments: list[Experiment], *, metric_source: list[Experiment] | None = None):
    schema = metric_source if metric_source is not None else experiments
    yield ["metric", "unit", *(experiment.column for experiment in experiments)]
    for name in META_ORDER:
        yield [name, "", *(cell(experiment.metadata.get(name)) for experiment in experiments)]
    names = ordered({name for experiment in schema for name in experiment.metrics}, METRIC_ORDER)
    for name in names:
        statistics = ordered(
            {
                key
                for experiment in schema
                if name in experiment.metrics
                for key, value in experiment.metrics[name].items()
                if key != "unit" and (value is None or isinstance(value, (int, float)) and not isinstance(value, bool))
            },
            STAT_ORDER,
        )
        for statistic in statistics:
            # count describes contributing records, not milliseconds/tokens.
            # Other statistics keep the source metric's unit, including sum.
            units = sorted(
                {
                    result_unit(experiment.metrics[name], statistic)
                    for experiment in schema
                    if name in experiment.metrics and statistic in experiment.metrics[name]
                }
            )
            # Keep mixed source units on separate rows; do not convert or mix them.
            for unit in units:
                yield [
                    f"{name}.{statistic}",
                    unit,
                    *(
                        cell(experiment.metrics.get(name, {}).get(statistic))
                        if name in experiment.metrics and result_unit(experiment.metrics[name], statistic) == unit
                        else ""
                        for experiment in experiments
                    ),
                ]


def write_workbook(path: Path, experiments: list[Experiment]) -> int:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as error:
        raise ValueError("XLSX export requires openpyxl: python3 -m pip install openpyxl") from error

    workbook = Workbook()
    workbook.remove(workbook.active)
    total_rows = 0
    try:
        for concurrency in sorted({experiment.concurrency for experiment in experiments}):
            group = [experiment for experiment in experiments if experiment.concurrency == concurrency]
            sheet = workbook.create_sheet(f"C{concurrency}")
            data = csv_rows(group, metric_source=experiments)
            next(data)  # The sheet name already states the concurrency.
            sheet.append(["metric", "unit", *(SCENARIOS[experiment.arm] for experiment in group)])
            for row in data:
                sheet.append(row)
                total_rows += 1
            # Keep metadata as literal text, including strings beginning with '='.
            for row in sheet:
                for item in row:
                    if isinstance(item.value, str):
                        item.data_type = "s"
            for item in sheet[1]:
                item.font = Font(bold=True, color="FFFFFF")
                item.fill = PatternFill("solid", fgColor="24476B")
            sheet.freeze_panes = "C2"
            sheet.auto_filter.ref = sheet.dimensions
            sheet.column_dimensions["A"].width = 56
            sheet.column_dimensions["B"].width = 20
            for index in range(3, len(group) + 3):
                sheet.column_dimensions[get_column_letter(index)].width = 24
        workbook.save(path)
    finally:
        workbook.close()
    return total_rows


def export_matrix(matrix: Path | list[Path], output: Path) -> tuple[list[Experiment], int]:
    matrices = matrix if isinstance(matrix, list) else [matrix]
    experiments = [experiment for item in matrices for experiment in discover(item)]
    columns = [experiment.column for experiment in experiments]
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate arm/concurrency across input matrices; select one trial per scenario")
    inputs = {item / "plan.json" for item in matrices}
    for experiment in experiments:
        inputs.update(
            experiment.directory / name
            for name in (
                "status.json",
                "configuration.json",
                "worker-command.json",
                "worker112-launch.json",
                "worker113-launch.json",
                "worker-coverage.json",
                "client-command.json",
                "artifacts/profile_export_aiperf.json",
            )
        )
        inputs.add(experiment.directory.parent / "versions.json")
    if output.resolve() in {path.resolve() for path in inputs}:
        raise ValueError("Output path must not overwrite an input artifact")
    for experiment in experiments:
        collect(experiment)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output.name}.",
            suffix=".tmp",
            dir=output.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        if output.suffix.lower() == ".xlsx":
            rows = write_workbook(temporary, experiments)
        else:
            with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                rows = 0
                for row in csv_rows(experiments):
                    writer.writerow(row)
                    rows += 1
            rows -= 1
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return experiments, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "matrix_dir", type=Path, nargs="+", help="One or more matrix directories; combine both and consistent_hash runs"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Use .xlsx for one sheet per concurrency; default: MATRIX/metrics_by_scenario.csv",
    )
    parser.add_argument(
        "--require-complete", action="store_true", help="Write output, but return 1 if any group has issues"
    )
    args = parser.parse_args(argv)
    matrices = [path.resolve() for path in args.matrix_dir]
    output = args.output.resolve() if args.output else matrices[0] / "metrics_by_scenario.csv"
    try:
        experiments, rows = export_matrix(matrices, output)
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    available = sum(experiment.metadata["artifact_status"] == "ok" for experiment in experiments)
    problematic = [experiment for experiment in experiments if experiment.issues]
    if output.suffix.lower() == ".xlsx":
        sheets = ", ".join(f"C{value}" for value in sorted({experiment.concurrency for experiment in experiments}))
        print(f"Wrote sheets {sheets}, {len(experiments)} experiment columns in total, to {output}")
    else:
        print(f"Wrote {len(experiments)} experiment columns and {rows} rows to {output}")
    print(f"Readable exports: {available}/{len(experiments)}; groups with issues: {len(problematic)}")
    for experiment in problematic:
        print(f"  {experiment.column}: {experiment.metadata['diagnostic']}", file=sys.stderr)
    return int(args.require_complete and bool(problematic))


if __name__ == "__main__":
    raise SystemExit(main())
