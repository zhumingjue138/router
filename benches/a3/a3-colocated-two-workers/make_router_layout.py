"""Construct the Router's manual layout from each engine's observed KV geometry."""

import json
from pathlib import Path


class IncompleteLayout(ValueError):
    """Some rank observations have not been written yet."""


def read(path):
    return json.loads(path.read_text())


def group_layout(group):
    layouts = []
    for spec in group["specs"].values():
        kinds = {
            "SlidingWindowMLASpec": "sliding_window_mla",
            "MLAAttentionSpec": "mla_attention",
            "CircularBufferSpec": "scratch",
            "FullAttentionSpec": "full_attention",
        }
        lineage = spec.get("mro", [spec["type"]])
        kind = next((kinds[name] for name in lineage if name in kinds), None)
        if kind is None:
            raise ValueError(f"Unsupported KV spec {spec['type']}; observed lineage={lineage}")
        result = {"kind": kind, "block_size": group["block_size"]}
        if kind == "sliding_window_mla":
            result.update(sliding_window=spec["sliding_window"], prefix_replay_tokens=group["prefix_replay_tokens"])
        if kind in ("mla_attention", "scratch"):
            result["tokens_per_state"] = spec["tokens_per_state"]
        if kind == "mla_attention" and spec.get("cache_role"):
            result["cache_role"] = spec["cache_role"]
        layouts.append(result)
    first = layouts[0]
    if any(layout != first for layout in layouts):
        raise ValueError(f"heterogeneous layer geometry needs inspection: {layouts}")
    return first


def verified_ranks(directory, dp_size):
    ranks = {}
    for file in directory.glob("geometry-*.json"):
        native = read(file)
        lookup_file = file.with_name(file.name.replace("geometry-", "lookups-"))
        if not lookup_file.exists():
            continue
        lookup = read(lookup_file)
        groups = [group_layout(group) for group in native["groups"]]
        tail = sorted({i for row in lookup["lookups"] if row["drop_eagle_block"] for i in row["group_ids"]})
        rank = native["rank"]
        observed = {
            "rank": rank,
            "hash_seed": native["hash_seed"],
            "hash_block_size": native["hash_block_size"],
            "speculative_tokens": native["speculative_tokens"],
            "hash_lookahead_tokens": 0,
            "tail_drop_groups": tail,
            "partial_hash_hits": lookup["partial_hash_hits"],
            "groups": groups,
        }
        if native["method"] != "dspark" or native["speculative_tokens"] < 1:
            raise ValueError(f"expected the active DSpark configuration: {native}")
        if native["hash_seed"] is None:
            raise ValueError("Set PYTHONHASHSEED before starting the worker")
        if native.get("disable_lookahead_block_hashes") is False:
            raise ValueError("This vLLM 0.32 helper expects zero hash lookahead")
        if rank in ranks and ranks[rank] != observed:
            raise ValueError(f"two incompatible layouts for rank {rank}")
        ranks[rank] = observed
    if set(ranks) != set(range(dp_size)):
        raise IncompleteLayout(
            f"expected DP ranks 0..{dp_size - 1} in {directory}, found {sorted(ranks)}; "
            f"geometry files={len(list(directory.glob('geometry-*.json')))}, "
            f"lookup files={len(list(directory.glob('lookups-*.json')))}, "
            f"startup hooks={len(list(directory.glob('hook-*.json')))}"
        )
    return {"ranks": [ranks[i] for i in range(dp_size)]}


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_directory", type=Path)
    parser.add_argument("--worker-url", required=True)
    parser.add_argument("--dp-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    layout = {args.worker_url: verified_ranks(args.audit_directory, args.dp_size)}
    args.output.write_text(json.dumps(layout, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
