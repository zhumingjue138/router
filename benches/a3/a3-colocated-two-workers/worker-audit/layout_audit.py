"""Observe the final scheduler/coordinator after EngineCore initialization.

Ascend replaces the upstream block-size resolver and hybrid coordinator. Read
the resulting objects, after those replacements have run, instead of wrapping
the upstream resolver or verify_and_split_kv_cache_groups method.
"""

import functools
import json
import os
import sys
import traceback
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path

ENGINE_MODULE = "vllm.v1.engine.core"
KINDS = {
    "SlidingWindowMLASpec": "sliding_window_mla",
    "MLAAttentionSpec": "mla_attention",
    "CircularBufferSpec": "scratch",
    "FullAttentionSpec": "full_attention",
}


def write(directory, name, value):
    destination = directory / name
    temporary = destination.with_suffix(".part")
    temporary.write_text(json.dumps(value, sort_keys=True, default=str) + "\n")
    os.replace(temporary, destination)


def describe(spec):
    lineage = [cls.__name__ for cls in type(spec).__mro__]
    kind = next((KINDS[name] for name in lineage if name in KINDS), None)
    item = {"type": type(spec).__name__, "mro": lineage, "logical_kind": kind}
    for name in (
        "block_size",
        "sliding_window",
        "bounded_replay",
        "prefix_cacheable",
        "prefix_replay_tokens",
        "cache_role",
        "tokens_per_state",
        "mamba_cache_mode",
    ):
        value = getattr(spec, name, None)
        if value is not None:
            item[name] = str(value) if name == "tokens_per_state" else getattr(value, "value", value)
    return item


def capture(engine):
    directory = Path(os.environ["V41_LAYOUT_AUDIT"])
    config = engine.vllm_config
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    coordinator = manager.coordinator
    cache = manager.kv_cache_config
    groups = []
    for group in cache.kv_cache_groups:
        spec = group.kv_cache_spec
        layers = getattr(spec, "kv_cache_specs", {"representative": spec})
        groups.append(
            {
                "block_size": spec.block_size,
                "prefix_cacheable": getattr(spec, "prefix_cacheable", True),
                "prefix_replay_tokens": getattr(spec, "prefix_replay_tokens", 0),
                "is_eagle_group": group.is_eagle_group,
                "specs": {name: describe(layer) for name, layer in layers.items()},
            }
        )
    if not groups:
        raise ValueError("The initialized scheduler has no KV cache groups")
    attention_groups = getattr(coordinator, "attention_groups", None)
    if attention_groups is None:
        raise ValueError(f"Unsupported coordinator without attention_groups: {type(coordinator).__name__}")
    # Ascend can suppress the EAGLE drop on standalone instances. Observe its
    # final flag, initialized after verify_and_split_kv_cache_groups returns.
    skip_drop = getattr(coordinator, "skips_eagle_block_drop", False)
    lookups = []
    for row in attention_groups:
        _, ids, manager_cls, declared_drop = row
        lookups.append(
            {
                "group_ids": list(ids),
                "manager": manager_cls.__name__,
                "declared_use_eagle": bool(declared_drop),
                "drop_eagle_block": bool(declared_drop and not skip_drop),
            }
        )
    speculative = config.speculative_config
    geometry = {
        "groups": groups,
        "scheduler_block_size": scheduler.block_size,
        "hash_block_size": scheduler.hash_block_size,
        "speculative_tokens": speculative.num_speculative_tokens if speculative else 0,
        "method": speculative.method if speculative else None,
        "drop_eagle": speculative.use_eagle_block_drop() if speculative else False,
        "hash_seed": os.environ.get("PYTHONHASHSEED"),
        "disable_lookahead_block_hashes": getattr(speculative, "disable_lookahead_block_hashes", None),
        "rank": config.parallel_config.data_parallel_rank,
        "scheduler_class": f"{type(scheduler).__module__}.{type(scheduler).__name__}",
        "coordinator_class": f"{type(coordinator).__module__}.{type(coordinator).__name__}",
        "capture_point": "EngineCore.__init__:after_native_init",
    }
    lookup = {
        "partial_hash_hits": coordinator.enable_partial_hash_hits,
        "skips_eagle_block_drop": bool(skip_drop),
        "lookups": lookups,
    }
    write(directory, f"lookups-{os.getpid()}.json", lookup)
    write(directory, f"geometry-{os.getpid()}.json", geometry)
    print(
        f"[A3_LAYOUT_AUDIT] captured DP rank {geometry['rank']} from {geometry['coordinator_class']}",
        file=sys.stderr,
        flush=True,
    )


def patch_engine_module(module):
    native = module.EngineCore.__init__
    if getattr(native, "_a3_layout_audit", False):
        return

    @functools.wraps(native)
    def initialize(engine, *args, **kwargs):
        result = native(engine, *args, **kwargs)
        try:
            capture(engine)
        except Exception as error:
            # Observation failures must not replace the engine's own outcome.
            # The controller diagnoses this file after the health check passes.
            details = {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
            directory = Path(os.environ["V41_LAYOUT_AUDIT"])
            try:
                write(directory, f"error-engine-{os.getpid()}.json", details)
            except OSError:
                pass
            print(f"[A3_LAYOUT_AUDIT] capture failed: {details['error']}", file=sys.stderr, flush=True)
        return result

    initialize._a3_layout_audit = True
    module.EngineCore.__init__ = initialize


class Loader(SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        patch_engine_module(module)


class Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != ENGINE_MODULE:
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec is not None and spec.origin:
            spec.loader = Loader(fullname, spec.origin)
        return spec


def install():
    destination = os.environ.get("V41_LAYOUT_AUDIT")
    if not destination:
        return
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    write(
        directory,
        f"hook-{os.getpid()}.json",
        {
            "pid": os.getpid(),
            "python": sys.executable,
            "argv0": sys.argv[0],
            "observer": "EngineCore.__init__:after_native_init",
        },
    )
    existing = sys.modules.get(ENGINE_MODULE)
    if existing is not None:
        patch_engine_module(existing)
    sys.meta_path.insert(0, Finder())
