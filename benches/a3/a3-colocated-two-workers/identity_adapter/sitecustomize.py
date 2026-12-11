"""Attach the Router's Program identity to the official AgentX chat payload.

Only client worker processes use this optional integration. The original
formatter builds the complete payload before the identity is attached.
"""

import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path

MODULE = "aiperf.endpoints.openai_chat"
TIMING = "aiperf.timing.strategies.agentic_replay"


def attach_identity(info, payload):
    stream = info.x_correlation_id
    if not stream:  # transport readiness checks have no AgentX identity
        return payload
    root = info.root_correlation_id or stream
    parent = info.parent_correlation_id
    role = "lead" if root == stream else "subagent"
    context = {
        "session_id": root,
        "task_id": root,
        "agent_id": "lead" if role == "lead" else stream,
        "program_id": stream,
        "root_program_id": root,
        "agent_role": role,
        "blocks_parent": False,
    }
    if role == "subagent":
        context["parent_program_id"] = parent or root
    xargs = payload.setdefault("vllm_xargs", {})
    if "agentic_context" in xargs:
        raise ValueError("AgentX already supplied a Router identity")
    xargs["agentic_context"] = context
    return payload


def record_initial_cohort(strategy, trajectories):
    # The official scheduler has already picked its lanes and next turns. Observe
    # its selection once, before profiling, including lanes with no five-turn tail.
    cohort = []
    for lane, trajectory in enumerate(trajectories):
        snapshot = trajectory.snapshot
        root = next((state for state in snapshot.states if state.agent_depth == 0), None) if snapshot else None
        row = {"lane": lane, "conversation": trajectory.conversation_id}
        if root is not None:
            turns = strategy.conversation_source.get_metadata(root.conversation_id).turns
            upcoming = turns[root.next_turn_index : root.next_turn_index + 5]
            row.update(
                instance=root.x_correlation_id,
                start=root.next_turn_index,
                remaining=len(turns) - root.next_turn_index,
                planned=[
                    {"trace": t.source_trace_id, "outer": t.source_outer_idx, "kind": t.source_kind} for t in upcoming
                ],
            )
            row["future_main"] = [
                [t.source_trace_id, t.source_outer_idx, t.source_kind] for t in turns[root.next_turn_index :]
            ]
        cohort.append(row)
    directory = Path(os.environ["AGENTX_RUN_DIR"])
    destination = directory / "initial-cohort.json"
    tmp = destination.with_suffix(".part")
    tmp.write_text(json.dumps(cohort, indent=2))
    os.replace(tmp, destination)


class ChatLoader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        if module.__name__ == TIMING:
            original_handoff = module.AgenticReplayStrategy._build_handoff_trajectories

            def handoff(strategy, *args, **kwargs):
                result = original_handoff(strategy, *args, **kwargs)
                record_initial_cohort(strategy, result)
                return result

            module.AgenticReplayStrategy._build_handoff_trajectories = handoff
            return
        original = module.ChatEndpoint.format_payload

        def format_payload(endpoint, request_info):
            return attach_identity(request_info, original(endpoint, request_info))

        module.ChatEndpoint.format_payload = format_payload


class ChatFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in (MODULE, TIMING):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not spec.origin:
            raise ImportError(f"cannot locate {fullname}")
        spec.loader = ChatLoader(fullname, spec.origin)
        return spec


sys.meta_path.insert(0, ChatFinder())
