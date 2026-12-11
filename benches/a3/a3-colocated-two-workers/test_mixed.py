"""Offline acceptance and failure tests; no model, NPU, SSH or Docker needed."""

import argparse
import contextlib
import copy
import csv
import io
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import checks
import export_agentx_matrix as exporter
import mixed_config as cfg
import node_control as node
import probe_mixed as probe
import run_matrix as matrix


def option(argv, key):
    return argv[argv.index(key) + 1]


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = cfg.validate(cfg.read(cfg.KIT / "matrix.json"))

    def tearDown(self):
        self.temporary.cleanup()

    def snapshots(self):
        result = {}
        for index, worker in enumerate(self.config["workers"]):
            plan = cfg.worker_configuration(self.config, worker, self.root / worker["name"], "boot-" + worker["name"])[
                "plan"
            ]
            result[worker["name"]] = {
                "plan": plan,
                "capacities": [100000 + 1000 * index],
                "layout": {
                    "ranks": [
                        {
                            "rank": rank,
                            "hash_seed": "42",
                            "hash_block_size": 128,
                            "speculative_tokens": 5,
                            "hash_lookahead_tokens": 0,
                            "tail_drop_groups": [],
                            "partial_hash_hits": False,
                            "groups": [{"kind": "full_attention", "block_size": 128}],
                        }
                        for rank in range(4)
                    ]
                },
            }
        return result

    def registry(self, arm="both"):
        scheme = "grpc" if arm == "both" else "http"
        return {
            "workers": [
                {"url": f"{cfg.url(w, scheme)}@{r}", "worker_type": "regular", "is_healthy": True}
                for w in self.config["workers"]
                for r in range(4)
            ]
        }

    def test_worker_model_configuration_matches_the_single_worker_mixed_lane(self):
        commands = []
        for worker in self.config["workers"]:
            result = cfg.worker_configuration(self.config, worker, self.root / worker["name"], "new-boot")
            argv = result["argv"]
            commands.append(argv)
            for key, value in (
                ("--tensor-parallel-size", "4"),
                ("--data-parallel-size", "4"),
                ("--max-model-len", "150000"),
                ("--max-num-seqs", "32"),
                ("--max-num-batched-tokens", "8192"),
                ("--gpu-memory-utilization", "0.9"),
            ):
                self.assertEqual(option(argv, key), value)
            self.assertNotIn("--kv-transfer-config", argv)
            self.assertIn("--enable-prefix-caching", argv)
            self.assertIn("--no-swa-bounded-replay", argv)
            event = json.loads(option(argv, "--kv-events-config"))
            self.assertIn(worker["ip"], event["endpoint"])
            self.assertNotIn("127.0.0.1", event["endpoint"])
            self.assertEqual(result["environment"]["ASCEND_RT_VISIBLE_DEVICES"], ",".join(map(str, range(16))))
        # Both nodes use the same model CLI apart from each host's event IP.
        left, right = commands
        event_index = left.index("--kv-events-config") + 1
        self.assertEqual(left[:event_index], right[:event_index])
        self.assertEqual(left[event_index + 1 :], right[event_index + 1 :])

    def test_both_namespaces_local_ranks_and_events_by_worker(self):
        result = cfg.router_configuration("both", "/router", self.config, self.root / "run", self.snapshots())
        argv = result["argv"]
        self.assertEqual(option(argv, "--intra-node-data-parallel-size"), "4")
        self.assertEqual(result["total_dp_targets"], 8)
        self.assertEqual(len(result["worker_urls"]), 2)
        self.assertFalse(
            any(flag in argv for flag in ("--prefill", "--decode", "--vllm-pd-disaggregation", "--kv-connector"))
        )
        layout = cfg.read(self.root / "run/router-layout.json")
        self.assertEqual(set(layout), {cfg.url(w, "grpc") for w in self.config["workers"]})
        for worker in self.config["workers"]:
            self.assertEqual([r["rank"] for r in layout[cfg.url(worker, "grpc")]["ranks"]], [0, 1, 2, 3])
        expectations = cfg.read(self.root / "run/kv-event-expectations.json")
        endpoints = [p for source in expectations.values() for p in source["publishers"]]
        self.assertEqual(len(set(endpoints)), 8)
        self.assertEqual(argv.count("--kv-event-topic"), 2)
        self.assertEqual(result["program"]["token_capacity_per_dp_rank"], 100000)
        self.assertEqual(len(result["program"]["metrics_base_urls"]), 2)
        self.assertNotIn("pd", result["program"])

    def test_stale_wrong_rank_or_missing_capacity_never_builds_both(self):
        for mutate in (
            lambda s: s["worker113"]["plan"].update(ip="10.145.22.112"),
            lambda s: s["worker113"]["layout"]["ranks"].pop(),
            lambda s: s["worker113"].update(capacities=[]),
            lambda s: s["worker113"]["layout"]["ranks"][0].update(hash_seed="43"),
        ):
            snapshots = self.snapshots()
            mutate(snapshots)
            with self.assertRaises(ValueError):
                cfg.router_configuration("both", "/router", self.config, self.root / "run", snapshots)

    def test_baseline_has_two_http_bases_and_no_personal_or_pd_options(self):
        result = cfg.router_configuration("consistent_hash", "/router", self.config, self.root / "run")
        self.assertEqual(result["worker_urls"], ["http://10.145.22.112:8900", "http://10.145.22.113:8900"])
        argv = result["argv"]
        self.assertEqual(option(argv, "--policy"), "consistent_hash")
        self.assertEqual(option(argv, "--intra-node-data-parallel-size"), "4")
        self.assertNotIn("--enable-program-scheduling", argv)
        self.assertNotIn("--kv-hybrid-layout", argv)
        self.assertNotIn("--vllm-pd-disaggregation", argv)

    def test_remote_shell_preserves_arguments_without_disabling_host_key_checks(self):
        owner = matrix.Node(self.config["workers"][1], self.config)
        argv = ["python3", "/home/a path/tool.py", "literal-$(touch NOT_CREATED)"]
        command = owner.command(argv, stdin=True)
        self.assertEqual(shlex.split(command[-1]), ["docker", "exec", "-i", "router-blog-fix2", *argv])
        self.assertNotIn("StrictHostKeyChecking=no", command)

    def test_dry_run_has_eight_distinct_cold_worker_plans_without_processes(self):
        with (
            mock.patch.object(matrix.subprocess, "run", side_effect=AssertionError("must not execute")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(matrix.main(["--dry-run", "--output-root", str(self.root / "matrix")]), 0)
        directory = Path((self.root / "matrix/latest-matrix.txt").read_text().strip())
        plan = cfg.read(directory / "plan.json")
        self.assertEqual(
            [(r["arm"], r["concurrency"]) for r in plan["experiments"]],
            [(arm, c) for arm in ("both", "consistent_hash") for c in (8, 32, 64, 128)],
        )
        topics, paths = set(), set()
        for row in plan["experiments"]:
            run = Path(row["directory"])
            for worker in self.config["workers"]:
                launch = cfg.read(run / f"{worker['name']}-launch.json")
                topics.add(launch["plan"]["topic"])
                paths.add(launch["environment"]["V41_LAYOUT_AUDIT"])
        self.assertEqual(len(topics), 16)
        self.assertEqual(len(paths), 16)

    def test_bad_topology_is_rejected_before_loading_models(self):
        for mutate in (
            lambda c: c["workers"][1].update(ip=c["workers"][0]["ip"]),
            lambda c: c["workers"][1].update(devices=[0]),
            lambda c: c["workers"][0].update(event_base=8900),
        ):
            config = copy.deepcopy(self.config)
            mutate(config)
            with self.assertRaises(ValueError):
                cfg.validate(config)

    def test_inherited_proxy_and_roce_forcing_do_not_leak_into_mixed_workers(self):
        with mock.patch.dict(
            os.environ, {"HTTP_PROXY": "http://proxy", "HCCL_INTRA_ROCE_ENABLE": "1", "MC_FORCE_TCP": "1"}
        ):
            environment = cfg.clean_environment({"HCCL_OP_EXPANSION_MODE": "AIV"})
        self.assertNotIn("HTTP_PROXY", environment)
        self.assertNotIn("HCCL_INTRA_ROCE_ENABLE", environment)
        self.assertNotIn("MC_FORCE_TCP", environment)
        self.assertEqual(environment["HCCL_OP_EXPANSION_MODE"], "AIV")

    def test_registry_refuses_four_targets_duplicate_ranks_and_unhealthy_worker(self):
        self.assertTrue(checks.registry_check(self.config, "both", self.registry())["verified"])
        for change in (
            lambda r: r["workers"].pop(),
            lambda r: r["workers"][0].update(url=r["workers"][1]["url"]),
            lambda r: r["workers"][0].update(is_healthy=False),
        ):
            registry = self.registry()
            change(registry)
            with self.assertRaises(ValueError):
                checks.registry_check(self.config, "both", registry)

    def test_one_worker_traffic_and_fake_both_metrics_never_pass(self):
        before = {"worker_counts": {"worker112": 0, "worker113": 0}}
        after = {
            "worker_counts": {"worker112": 32, "worker113": 0},
            "features": {"program_observed": True, "kv_hit_observed": True},
        }
        with self.assertRaisesRegex(RuntimeError, "BOTH workers"):
            matrix.accept_observation(before, after, "both")
        after["worker_counts"]["worker113"] = 2
        after["features"]["kv_hit_observed"] = False
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            matrix.accept_observation(before, after, "both")
        with self.assertRaisesRegex(ValueError, "reset"):
            checks.coverage({"a": 4, "b": 4}, {"a": 1, "b": 5})

    def test_metric_acceptance_requires_actual_program_transition_and_placement_hit(self):
        self.assertFalse(
            checks.both_features('vllm_router_agent_aware_transitions_total{target="x"} 1')["kv_hit_observed"]
        )
        metrics = (
            'vllm_router_agent_aware_transitions_total{target="x",reason="dispatch"} 3\n'
            'vllm_router_kv_placement_lookups_total{result="hit"} 2\n'
        )
        self.assertTrue(checks.both_features(metrics)["program_observed"])
        self.assertTrue(checks.both_features(metrics)["kv_hit_observed"])
        self.assertEqual(checks.success_count("# HELP vllm:request_success_total requests\n"), 0)
        self.assertEqual(checks.success_count('vllm:request_success_total{finished_reason="stop"} 2\n'), 2)

    def test_sse_done_alone_or_truncated_reasoning_is_not_a_success(self):
        for raw in (
            b"data: [DONE]\n",
            b'data: {"id":"x","choices":[{"delta":{"reasoning":"5"},"finish_reason":"length"}]}\ndata: [DONE]\n',
        ):
            with self.assertRaises(RuntimeError):
                probe.parse_sse(raw)
        raw = b'data: {"id":"x","choices":[{"delta":{"content":"5"},"finish_reason":"stop"}]}\ndata: [DONE]\n'
        self.assertEqual(probe.parse_sse(raw)["content"], "5")

    def test_worker_launch_failure_cleans_both_owned_jobs(self):
        events = []

        class FakeNode:
            def __init__(self, worker):
                self.worker, self.name = worker, worker["name"]

            def call(self, action, *args, **kw):
                events.append((self.name, action))
                if action == "plan-worker":
                    return cfg.worker_configuration(self_config, self.worker, kw["data"]["run"], self.name)
                if self.name == "worker113" and action == "start":
                    raise RuntimeError("injected launch failure")
                return {"available": []}

            def archive(self, source, target):
                Path(target).write_bytes(b"raw archive fixture")

        self_config = self.config
        nodes = {w["name"]: FakeNode(w) for w in self.config["workers"]}
        run = self.root / "both/01-both-c8"
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "injected"):
            matrix.one(
                argparse.Namespace(), self.config, nodes, {"arm": "both", "concurrency": 8, "directory": str(run)}
            )
        self.assertEqual([name for name, action in events if action == "stop"], ["worker113", "worker112"])
        self.assertEqual(cfg.read(run / "status.json")["status"], "failed")

    def export_fixture(self):
        experiments = []
        for arm in cfg.ARMS:
            cfg.save(
                self.root / arm / "versions.json",
                {
                    "router_profile": arm,
                    "router_version": "vllm-router 0.1.17" if arm == "both" else "vllm-router 0.1.15",
                    "workers": {
                        "worker112": {
                            "vllm": "0.32.0",
                            "client": {"agentx-harness": "1.0.14", "transformers": "5.19.0"},
                        }
                    },
                },
            )
            for concurrency in (8, 32, 64, 128):
                relative = f"{arm}/01-{arm}-c{concurrency}"
                run = self.root / relative
                experiments.append(
                    {
                        "arm": arm,
                        "concurrency": concurrency,
                        "directory": "/old/container/" + relative,
                        "relative_directory": relative,
                    }
                )
                cfg.save(run / "status.json", {"status": "completed"})
                cfg.router_configuration(arm, "/router", self.config, run, self.snapshots())
                cfg.save(run / "client-command.json", cfg.client_command(self.config, run, concurrency, 3600))
                for worker in self.config["workers"]:
                    cfg.save(
                        run / f"{worker['name']}-launch.json",
                        cfg.worker_configuration(self.config, worker, run, "test-boot"),
                    )
                cfg.save(run / "worker-coverage.json", {"deltas": {"worker112": 4, "worker113": 5}})
                cfg.save(
                    run / "artifacts/profile_export_aiperf.json",
                    {
                        "schema_version": "1.4",
                        "aiperf_version": "1.0.14",
                        "request_count": {"unit": "requests", "avg": 9},
                        "time_to_first_token": {
                            "unit": "ms",
                            "avg": concurrency + 0.5,
                            "p99": concurrency * 2,
                            "count": 9,
                        },
                    },
                )
        cfg.save(self.root / "plan.json", {"experiments": experiments})

    def test_export_portable_nested_matrix_preserves_eight_columns_and_metadata(self):
        self.export_fixture()
        output = self.root / "comparison.csv"
        experiments, _ = exporter.export_matrix(self.root, output)
        self.assertEqual(len(experiments), 8)
        self.assertFalse(any(e.issues for e in experiments))
        with output.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(len(rows[0]), 10)
        indexed = {row[0]: row for row in rows}
        self.assertEqual(
            indexed["time_to_first_token.avg"][1:],
            ["ms", "8.5", "32.5", "64.5", "128.5"] * 1 + ["8.5", "32.5", "64.5", "128.5"],
        )
        self.assertEqual(indexed["total_dp_targets"][2:], ["8"] * 8)
        self.assertEqual(indexed["prefill_progress"][2:], ["true"] * 8)
        self.assertEqual(indexed["agentx_version"][2:], ["1.0.14"] * 8)
        self.assertEqual(indexed["l0_cache"][2:], ["true"] * 4 + ["false"] * 4)
        artifact = self.root / "both/01-both-c8/artifacts/profile_export_aiperf.json"
        artifact.unlink()
        experiments, _ = exporter.export_matrix(self.root, output)
        self.assertEqual(experiments[0].metadata["artifact_status"], "missing")
        self.assertTrue(experiments[0].issues)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            exporter.export_matrix(self.root, self.root / "both/01-both-c8/worker112-launch.json")

    def test_excel_uses_one_sheet_per_concurrency_and_two_scenario_columns(self):
        try:
            import openpyxl
        except ImportError:
            self.skipTest("Optional openpyxl is not installed in this test Python")
        self.export_fixture()
        output = self.root / "comparison.xlsx"
        exporter.export_matrix(self.root, output)
        workbook = openpyxl.load_workbook(output, read_only=True)
        try:
            self.assertEqual(workbook.sheetnames, ["C8", "C32", "C64", "C128"])
            for sheet in workbook:
                self.assertEqual(next(sheet.values), ("metric", "unit", "Program+KV", "Consistent Hash"))
        finally:
            workbook.close()


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc and POSIX signals")
class LinuxOwnershipTests(unittest.TestCase):
    def test_continue_on_error_starts_next_group_but_cleanup_failure_halts(self):
        for cleanup_failure in (False, True):
            with self.subTest(cleanup_failure=cleanup_failure), tempfile.TemporaryDirectory() as temp:
                attempts = []

                def fake_one(args, config, nodes, experiment, attempts=attempts, cleanup_failure=cleanup_failure):
                    attempts.append(experiment["concurrency"])
                    path = Path(experiment["directory"])
                    state = dict(experiment, status="completed")
                    if len(attempts) == 1:
                        state.update(
                            status="failed", cleanup_errors=["owned process remains"] if cleanup_failure else []
                        )
                        cfg.save(path / "status.json", state)
                        raise RuntimeError("injected failure")
                    cfg.save(path / "status.json", state)

                receipts = {"both": {"version": "vllm-router 0.1.17", "sha256": "fixture"}}
                with (
                    mock.patch.object(matrix, "preflight", return_value=({}, receipts)),
                    mock.patch.object(matrix, "one", side_effect=fake_one),
                    mock.patch.object(matrix.time, "sleep"),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    code = matrix.main(
                        [
                            "--arms",
                            "both",
                            "--concurrencies",
                            "8",
                            "32",
                            "--duration",
                            "1",
                            "--client-timeout",
                            "2",
                            "--continue-on-error",
                            "--output-root",
                            temp,
                        ]
                    )
                self.assertEqual(code, 1)
                self.assertEqual(attempts, [8] if cleanup_failure else [8, 32])
                root = Path((Path(temp) / "latest-matrix.txt").read_text().strip())
                self.assertEqual(cfg.read(root / "matrix-summary.json")["failed"], 1)
                self.assertEqual((root / "matrix.exitcode").read_text().strip(), "1")

    def test_resource_lock_refuses_second_worker_without_stopping_first(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = {
                "argv": [sys.executable, "-c", "import time;time.sleep(120)"],
                "resource_lock": str(root / "npu.lock"),
            }
            first, second = root / "first", root / "second"
            try:
                node.start(first, spec)
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline and cfg.read(first / "state.json")["status"] == "starting":
                    time.sleep(0.1)
                initial = cfg.read(first / "state.json")
                self.assertEqual(initial["status"], "running")
                node.start(second, spec)
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline and cfg.read(second / "state.json")["status"] != "exited":
                    time.sleep(0.1)
                rejected = cfg.read(second / "state.json")
                self.assertEqual(rejected["status"], "exited")
                self.assertNotEqual(rejected["exitcode"], 0)
                self.assertTrue(node.same_process(initial["child"]))
                node.stop(second)
                self.assertTrue(node.same_process(initial["child"]))
            finally:
                node.stop(first)
                node.stop(second)

    def test_busy_port_is_not_stopped(self):
        with socket.socket() as handle:
            handle.bind(("127.0.0.1", 0))
            handle.listen()
            port = handle.getsockname()[1]
            with self.assertRaises(RuntimeError):
                node.check_ports([port])
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                pass

    def test_stale_pid_identity_does_not_match(self):
        info = node.proc_info(os.getpid())
        self.assertTrue(node.same_process(info))
        self.assertFalse(node.same_process(dict(info, start="not-the-current-start-time")))
        self.assertFalse(node.same_process(dict(info, boot_id="different-boot")))

    def test_supervisor_stops_descendants_but_leaves_foreign_process_running(self):
        with tempfile.TemporaryDirectory() as temp:
            foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            try:
                job = Path(temp) / "job"
                result = node.start(
                    job,
                    {
                        "argv": [
                            sys.executable,
                            "-c",
                            "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)']);time.sleep(120)",
                        ]
                    },
                )
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    result = cfg.read(job / "state.json")
                    if len(result.get("members", [])) >= 2:
                        break
                    time.sleep(0.1)
                self.assertGreaterEqual(len(result["members"]), 2)
                node.stop(job)
                self.assertTrue(all(not node.same_process(member) for member in result["members"]))
                self.assertIsNone(foreign.poll())
            finally:
                foreign.send_signal(signal.SIGTERM)
                foreign.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
