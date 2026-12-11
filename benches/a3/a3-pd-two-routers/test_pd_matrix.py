"""Offline failure, ownership, version and asymmetric DP regression checks."""

import argparse
import contextlib
import csv
import io
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import build_routers as builds
import node_control as node
import pd_config as cfg
import run_pd_matrix as matrix


def option(argv, key):
    return argv[argv.index(key) + 1]


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = cfg.read(cfg.KIT / "matrix.json")

    def tearDown(self):
        self.temporary.cleanup()

    def worker_fixture(self):
        prefill, decode = self.root / "p", self.root / "d"
        (prefill / "worker-layout").mkdir(parents=True)
        decode.mkdir()
        cfg.save(prefill / "plan.json", {"role": "prefill", "dp": 4, "ip": "10.145.22.112", "topic": "current-p-boot"})
        cfg.save(decode / "plan.json", {"role": "decode", "dp": 16, "ip": "10.145.22.113"})
        for rank in range(4):
            cfg.save(
                prefill / "worker-layout" / f"geometry-{rank}.json",
                {
                    "rank": rank,
                    "hash_seed": "42",
                    "hash_block_size": 128,
                    "method": "dspark",
                    "speculative_tokens": 5,
                    "disable_lookahead_block_hashes": True,
                    "groups": [
                        {
                            "block_size": 128,
                            "prefix_replay_tokens": 0,
                            "specs": {"representative": {"type": "FullAttentionSpec", "mro": ["FullAttentionSpec"]}},
                        }
                    ],
                },
            )
            cfg.save(
                prefill / "worker-layout" / f"lookups-{rank}.json",
                {"lookups": [{"group_ids": [0], "drop_eagle_block": True}], "partial_hash_hits": False},
            )
            event = {"endpoint": "tcp://10.145.22.112:23500", "replay_endpoint": "tcp://10.145.22.112:23600"}
            cfg.save(
                prefill / f"rank-{rank:02d}-command.json", {"argv": ["vllm", "--kv-events-config", json.dumps(event)]}
            )
        cfg.save(
            decode / "remote-capacities.json", {f"rank-{rank:02d}.log": [f"{100000 + rank:,}"] for rank in range(16)}
        )
        return prefill, decode

    def test_both_pins_each_global_dp_rank_to_its_real_publisher(self):
        prefill, decode = self.worker_fixture()
        out = self.root / "run"
        result = cfg.router_configuration("both", "/bin/router", self.config, out, prefill, decode)
        argv = result["argv"]
        urls = result["worker_urls"]
        self.assertEqual(len(urls["prefill"]), 4)
        self.assertEqual(len(urls["decode"]), 16)
        self.assertEqual(urls["decode"][15], "grpc://10.145.22.113:17115@15")
        self.assertEqual(option(argv, "--intra-node-data-parallel-size"), "16")
        self.assertTrue(all("@" in url for stage in urls.values() for url in stage))
        self.assertEqual(option(argv, "--kv-connector"), "nixl")
        layout = cfg.read(out / "router-layout.json")
        expectations = cfg.read(out / "kv-event-expectations.json")
        for rank in range(4):
            url = urls["prefill"][rank]
            base = url.rsplit("@", 1)[0]
            self.assertEqual(layout[base]["ranks"][0]["rank"], rank)
            self.assertEqual(expectations[base]["endpoint"], f"tcp://10.145.22.112:{23500 + rank}")
            self.assertEqual(expectations[base]["replay_endpoint"], f"tcp://10.145.22.112:{23600 + rank}")
            self.assertEqual(expectations[base]["topic"], "current-p-boot")
        self.assertNotIn("--pd-kv-events", argv)
        self.assertEqual(result["program"]["token_capacity_per_dp_rank"], 100000)
        self.assertIn("--enable-program-scheduling", argv)
        self.assertNotIn("--pd-prefill-bypass", argv)
        self.assertEqual(result["environment"]["VLLM_ROUTER_PD_WSPT_PREFILL_TOKENS"], "0")

    def test_missing_rank_capacity_or_wrong_plan_refuses_both(self):
        prefill, decode = self.worker_fixture()
        path = decode / "remote-capacities.json"
        values = cfg.read(path)
        values.pop("rank-15.log")
        cfg.save(path, values)
        with self.assertRaisesRegex(ValueError, "Missing Decode capacity"):
            cfg.router_configuration("both", "/bin/router", self.config, self.root / "run", prefill, decode)
        cfg.save(prefill / "plan.json", {"role": "prefill", "dp": 4, "ip": "10.145.22.113"})
        with self.assertRaisesRegex(ValueError, "Wrong or stale"):
            cfg.router_configuration("both", "/bin/router", self.config, self.root / "run", prefill, decode)

    def test_baseline_stays_http_and_does_not_inherit_personal_features(self):
        result = cfg.router_configuration("consistent_hash", "/bin/router", self.config, self.root / "run")
        argv = result["argv"]
        self.assertEqual(argv.count("--prefill"), 4)
        self.assertEqual(argv.count("--decode"), 16)
        self.assertEqual(option(argv, "--prefill-policy"), "consistent_hash")
        self.assertEqual(option(argv, "--decode-policy"), "consistent_hash")
        self.assertEqual(option(argv, "--intra-node-data-parallel-size"), "1")
        self.assertFalse(any("grpc://" in token or "@15" in token for token in argv))
        self.assertNotIn("--enable-program-scheduling", argv)
        with mock.patch.dict(os.environ, {"HTTP_PROXY": "http://proxy", "VLLM_ROUTER_TOKENIZER": "old"}):
            environment = cfg.clean_environment(result["environment"])
        self.assertNotIn("HTTP_PROXY", environment)
        self.assertNotIn("VLLM_ROUTER_TOKENIZER", environment)

    def test_ssh_preserves_spaces_and_shell_metacharacters_in_paths(self):
        owner = matrix.Node("decode", self.config)
        args = ["python3", "/home/a path/kit.py", "literal-$(touch NOT_CREATED)"]
        command = owner.command(args, stdin=True)
        remote = shlex.split(command[-1])
        self.assertEqual(remote, ["docker", "exec", "-i", "router-blog-fix2", *args])
        self.assertIn("root@10.145.22.113", command)
        self.assertNotIn("StrictHostKeyChecking=no", command)

    def test_dry_run_writes_eight_runs_without_subprocesses(self):
        with (
            mock.patch.object(matrix.subprocess, "run", side_effect=AssertionError("must not execute")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = matrix.main(["--dry-run", "--output-root", str(self.root / "matrix")])
        self.assertEqual(code, 0)
        directory = Path((self.root / "matrix/latest-matrix.txt").read_text().strip())
        plan = cfg.read(directory / "plan.json")
        self.assertEqual(
            [(row["arm"], row["concurrency"]) for row in plan["experiments"]],
            [(arm, c) for arm in ("both", "consistent_hash") for c in (8, 32, 64, 128)],
        )
        for row in plan["experiments"]:
            command = cfg.read(Path(row["directory"]) / "client-command.json")
            self.assertEqual(option(command, "--concurrency"), str(row["concurrency"]))
            self.assertEqual(option(command, "--max-context-length"), "150000")

    def test_router_receipt_rejects_stale_same_version_personal_binary(self):
        binary = self.root / "router"
        binary.write_bytes(b"immutable binary")
        cfg.save(
            str(binary) + ".json",
            {
                "profile": "both",
                "source_repository": builds.PROFILES["both"][0],
                "source_commit": "d6d2811e386acc51dca5d5999b32aee568f6282f",
                "source_dirty": False,
                "sha256": builds.sha256(binary),
            },
        )
        with (
            mock.patch.object(builds, "version", return_value="vllm-router 0.1.17"),
            self.assertRaisesRegex(ValueError, "pinned"),
        ):
            builds.verify(binary, "both")

    def test_worker_start_failure_stops_both_jobs_and_preserves_failed_status(self):
        events = []

        class FakeNode:
            def __init__(self, role):
                self.role = role

            def call(self, action, *args, **kwargs):
                events.append((self.role, action))
                return {"status": "running"}

            def archive(self, source, destination):
                Path(destination).write_bytes(b"raw log archive fixture")

        nodes = {role: FakeNode(role) for role in ("prefill", "decode")}
        run = self.root / "both/01-both-c8"
        experiment = {"arm": "both", "concurrency": 8, "directory": str(run)}
        args = argparse.Namespace(worker_ready_timeout=5)
        with (
            mock.patch.object(matrix, "wait_workers", side_effect=RuntimeError("rank failed")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "rank failed"):
                matrix.one(args, self.config, nodes, {}, experiment)
        self.assertEqual(
            events,
            [
                ("prefill", "check-ports"),
                ("prefill", "start"),
                ("decode", "start"),
                ("decode", "stop"),
                ("prefill", "stop"),
            ],
        )
        self.assertEqual(cfg.read(run / "status.json")["status"], "failed")

    def test_inspector_rejects_silent_transfer_failure_even_with_success_logs(self):
        root = self.root / "workers"
        run = root / "decode-current"
        run.mkdir(parents=True)
        (root / "latest-decode.txt").write_text(str(run))
        cfg.save(run / "plan.json", {"http_urls": [], "grpc_urls": []})
        (run / "rank-00.log").write_text(
            "KV cache transfer for request good took 2.0 ms\nMooncake transfer failed for request bad ret=-1\n"
        )
        result = node.inspect_role(root, "decode")
        self.assertFalse(result["ready"])
        self.assertEqual(result["transfer_success_count"], 1)
        self.assertEqual(result["error_count"], 1)

    def test_both_acceptance_requires_observed_verified_kv_work(self):
        prefix = 'vllm_router_prefix_routing_decisions_total{policy="program",stage="prefill_locality",outcome="'
        self.assertFalse(matrix.verified_prefill_work(prefix + 'bounded_affinity"} 5'))
        self.assertFalse(matrix.verified_prefill_work(prefix + 'verified_work"} 0'))
        self.assertTrue(matrix.verified_prefill_work(prefix + 'verified_work"} 2'))

    def test_export_preserves_each_arms_distinct_binary_and_commit(self):
        experiments = []
        for arm, commit in (("both", builds.PERSONAL_SHA), ("consistent_hash", builds.BASELINE_SHA)):
            directory = self.root / arm / f"01-{arm}-c8"
            cfg.save(directory / "status.json", {"status": "completed"})
            cfg.save(
                directory / "artifacts/profile_export_aiperf.json",
                {
                    "schema_version": "1.4",
                    "aiperf_version": "1.0.14",
                    "request_count": {"unit": "requests", "avg": 10},
                    "time_to_first_token": {"unit": "ms", "avg": 123, "p99": 999},
                },
            )
            cfg.save(
                directory.parent / "versions.json",
                {"router_version": arm, "router_sha256": "binary-" + arm, "binary_receipt": {"source_commit": commit}},
            )
            experiments.append(
                {
                    "arm": arm,
                    "concurrency": 8,
                    "directory": "/original/container/" + directory.name,
                    "relative_directory": f"{arm}/{directory.name}",
                }
            )
        cfg.save(self.root / "plan.json", {"experiments": experiments})
        output = self.root / "comparison.csv"
        subprocess.run(
            [sys.executable, str(cfg.KIT / "export_agentx_matrix.py"), str(self.root), "--output", str(output)],
            check=True,
            capture_output=True,
            text=True,
        )
        with output.open(encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        # Metadata and metrics remain rows; each scenario is a separate column.
        flattened = "\n".join(",".join(row) for row in rows)
        self.assertIn(builds.PERSONAL_SHA, flattened)
        self.assertIn(builds.BASELINE_SHA, flattened)
        self.assertIn("binary-both", flattened)
        self.assertIn("binary-consistent_hash", flattened)


@unittest.skipUnless(sys.platform == "linux", "Linux /proc ownership check")
class ProcessTests(unittest.TestCase):
    def test_readiness_rejects_listener_owned_by_another_service(self):
        with tempfile.TemporaryDirectory() as temp, socket.socket() as unrelated:
            unrelated.bind(("127.0.0.1", 0))
            unrelated.listen()
            directory, port_file = Path(temp) / "job", Path(temp) / "port"
            source = (
                "import socket,sys,time,pathlib;s=socket.socket();s.bind(('127.0.0.1',0));s.listen();"
                "pathlib.Path(sys.argv[1]).write_text(str(s.getsockname()[1]));time.sleep(300)"
            )
            try:
                node.start(directory, {"argv": [sys.executable, "-c", source, str(port_file)]})
                deadline = time.monotonic() + 10
                while not port_file.exists():
                    if time.monotonic() > deadline:
                        self.fail("listener not started")
                    time.sleep(0.1)
                port = int(port_file.read_text())
                self.assertTrue(node.owned_listeners(directory, [port])["owned"])
                self.assertFalse(node.owned_listeners(directory, [unrelated.getsockname()[1]])["owned"])
                node.stop(directory)
                with socket.create_connection(unrelated.getsockname(), timeout=1):
                    pass
            finally:
                if (directory / "state.json").exists():
                    node.stop(directory)

    def test_stop_cleans_descendant_new_session_and_keeps_unrelated_process(self):
        with tempfile.TemporaryDirectory(prefix="pd-owner-") as temp:
            root = Path(temp)
            child_pid = root / "child.pid"
            program = (
                "import subprocess,sys,time,pathlib; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(300)'],start_new_session=True);"
                "pathlib.Path(sys.argv[1]).write_text(str(p.pid));time.sleep(300)"
            )
            unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(300)"], start_new_session=True)
            job = root / "job"
            try:
                node.start(job, {"argv": [sys.executable, "-c", program, str(child_pid)]})
                deadline = time.monotonic() + 10
                while not child_pid.exists():
                    if time.monotonic() > deadline:
                        self.fail("grandchild not created")
                    time.sleep(0.1)
                pid = int(child_pid.read_text())
                identity = node.proc_info(pid)
                deadline = time.monotonic() + 10
                while pid not in [row["pid"] for row in cfg.read(job / "state.json").get("members", [])]:
                    if time.monotonic() > deadline:
                        self.fail("grandchild not observed")
                    time.sleep(0.1)
                node.stop(job)
                self.assertFalse(node.same_process(identity))
                self.assertIsNone(unrelated.poll())
            finally:
                if (job / "state.json").exists():
                    node.stop(job)
                unrelated.terminate()
                unrelated.wait(timeout=10)

    def test_stale_pid_identity_is_never_signalled(self):
        with tempfile.TemporaryDirectory() as temp:
            process = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(300)"], start_new_session=True)
            try:
                identity = node.proc_info(process.pid)
                identity["start"] = "invalid-start-time"
                directory = Path(temp)
                cfg.save(directory / "state.json", {"status": "exited", "supervisor": identity, "members": [identity]})
                node.stop(directory)
                self.assertIsNone(process.poll())
            finally:
                process.terminate()
                process.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
