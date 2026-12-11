#!/usr/bin/env python3
"""Probe regular routing to both colocated workers; no cross-node KV transfer."""

import argparse
import json
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from checks import both_features, coverage, fetch, registry_check, worker_counts
from mixed_config import KIT, read, save, validate


def parse_sse(raw):
    chunks, done = [], False
    for line in raw.decode().splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
        elif payload:
            item = json.loads(payload)
            if item.get("error"):
                raise RuntimeError(str(item["error"]))
            chunks.append(item)
    ids = {item["id"] for item in chunks if item.get("id")}
    choices = [choice for item in chunks for choice in item.get("choices", [])]
    text = "".join(choice.get("delta", {}).get("content", "") or "" for choice in choices)
    reasons = [choice["finish_reason"] for choice in choices if choice.get("finish_reason")]
    result = {
        "request_id": next(iter(ids)) if len(ids) == 1 else None,
        "done": done,
        "content": text,
        "finish_reasons": reasons,
    }
    if not done or len(ids) != 1 or not reasons or reasons[-1] != "stop" or text.strip().rstrip(".。") != "5":
        raise RuntimeError(f"Probe did not complete with the correct answer: {result}")
    return result


def request_once(session, path, timeout):
    # Only smoke requests disable thinking. The formal AgentX command/workload
    # is unchanged. A shared long prefix produces observable local KV reuse.
    request = {
        "model": "dsv41",
        "messages": [
            {
                "role": "user",
                "content": "Background information for a routing verification.\n" * 128
                + "\nCalculate 2 plus 3. Reply with only the number, with no explanation.",
            }
        ],
        "max_tokens": 128,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
        "vllm_xargs": {
            "agentic_context": {
                "session_id": session,
                "program_id": session,
                "root_program_id": session,
                "task_id": session,
                "agent_id": "lead",
                "agent_role": "lead",
            }
        },
    }
    message = urllib.request.Request(
        "http://127.0.0.1:18490/v1/chat/completions",
        data=json.dumps(request).encode(),
        headers={"Content-Type": "application/json", "x-session-id": session},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    raw = bytearray()
    try:
        with opener.open(message, timeout=timeout) as response:
            for line in response:
                raw.extend(line)
    finally:
        path.write_bytes(raw)
    result = parse_sse(raw)
    save(path.with_suffix(".json"), dict(result, session=session))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=KIT / "matrix.json")
    parser.add_argument("--arm", choices=("both", "consistent_hash"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    config = validate(read(args.config))
    directory = args.run_dir / "probe"
    directory.mkdir(parents=True, exist_ok=False)
    registry_check(config, args.arm, json.loads(fetch("http://127.0.0.1:18490/workers")))
    before = worker_counts(config)
    deadline = time.monotonic() + args.timeout
    sessions = ["mixed-probe-" + uuid.uuid4().hex for _ in range(8)]
    results, accepted = [], False
    failure = None
    try:
        # Concurrent requests let Program admission see in-flight work. Repeat
        # each identity to test real prefix reuse. Do not change Router policy
        # or inject a target rank to force a misleading coverage result.
        for wave in range(4):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Mixed probe exceeded its total budget")
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [
                    pool.submit(request_once, session, directory / f"wave-{wave}-session-{i}.sse", remaining)
                    for i, session in enumerate(sessions)
                ]
                for future in futures:
                    results.append(future.result())
            current = coverage(before, worker_counts(config))
            metrics = fetch("http://127.0.0.1:28510/metrics")
            (directory / f"wave-{wave}-router.prom").write_text(metrics)
            features = both_features(metrics) if args.arm == "both" else None
            save(directory / f"wave-{wave}-observation.json", {"coverage": current, "features": features})
            if current["both_workers_used"] and (
                features is None or (features["program_observed"] and features["kv_hit_observed"])
            ):
                accepted = True
                break
            if wave == 2:
                sessions = ["mixed-probe-extra-" + uuid.uuid4().hex for _ in range(8)]
            time.sleep(min(3, max(0, deadline - time.monotonic())))
        if not accepted:
            raise RuntimeError(
                "Probe needs successful requests on BOTH workers and, for both, Program transitions plus KV placement hits"
            )
    except BaseException as error:
        failure = error
    finally:
        save(
            args.run_dir / "probe.json",
            {
                "passed": accepted,
                "requests": results,
                "cross_node_kv_transfer": False,
                "error": None if failure is None else f"{type(failure).__name__}: {failure}",
            },
        )
    if failure:
        raise failure
    print(json.dumps({"probe_passed": True, "successful_requests": len(results)}), flush=True)


if __name__ == "__main__":
    main()
