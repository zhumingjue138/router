#!/usr/bin/env python3
"""One long fresh-prefix request; final acceptance also needs Decode transfer logs."""

import argparse
import json
import urllib.request
import uuid
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    identity = "pd-probe-" + uuid.uuid4().hex
    request = {
        "model": "dsv41",
        "messages": [
            {
                "role": "user",
                "content": identity
                + "\n"
                + "This is background context for the KV transfer test.\n" * 128
                + "\nCalculate 2 plus 3. Reply with only the number.",
            }
        ],
        "max_tokens": 512,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "vllm_xargs": {
            "agentic_context": {
                "session_id": identity,
                "program_id": identity,
                "root_program_id": identity,
                "task_id": identity,
                "agent_id": "lead",
                "agent_role": "lead",
            }
        },
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    message = urllib.request.Request(
        "http://127.0.0.1:18490/v1/chat/completions",
        data=json.dumps(request).encode(),
        headers={"Content-Type": "application/json", "x-session-id": identity},
    )
    raw = bytearray()
    with opener.open(message, timeout=args.timeout) as response:
        for line in response:
            raw.extend(line)
    args.output.with_suffix(".sse").write_bytes(raw)
    chunks = []
    finished = False
    for line in raw.decode().splitlines():
        if not line.startswith("data:"):
            continue
        text = line[5:].strip()
        if text == "[DONE]":
            finished = True
        elif text:
            item = json.loads(text)
            if item.get("error"):
                raise RuntimeError(str(item["error"]))
            chunks.append(item)
    ids = {chunk["id"] for chunk in chunks if chunk.get("id")}
    content = "".join(
        choice.get("delta", {}).get("content", "") or "" for chunk in chunks for choice in chunk.get("choices", [])
    )
    reasons = [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason")
    ]
    result = {
        "session": identity,
        "request_id": next(iter(ids)) if len(ids) == 1 else None,
        "finished": finished,
        "content": content,
        "finish_reasons": reasons,
        "kv_transfer_verified": False,
        "note": "Controller must match this request ID to a successful Decode KV transfer log",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not finished or len(ids) != 1 or not reasons or reasons[-1] != "stop" or content.strip().strip(".。") != "5":
        raise RuntimeError(f"Probe did not return a completed correct answer: {result}")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
