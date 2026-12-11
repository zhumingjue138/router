# L4 x 4: Program TTL only

These cases exercise **Program admission and a single request-scoped TTL**.
They use `consistent_hash` as the native request policy and Program binding
strategy. They do not enable `kv_aware`, KV-aware session-affinity TTL,
workflow prediction, warm-remote reuse, local append, or automatic P/D TTL.
Worker prefix caching stays enabled: returning to one worker can reuse its
own prefix cache without KV-aware placement.

The Router feature contract is documented in
[Program scheduling](../../../../../docs/program_scheduling/program-scheduling.md).

| Case | GPU layout | Router transport | Replay |
| --- | --- | --- | --- |
| `pd_merge_program_ttl` | Four complete TP1 workers, one L4 each | HTTP | Eight TraceLab sessions / 28 requests, C8 |
| `pd_disagg_program_ttl` | Two TP1 Prefill and two TP1 Decode workers, one L4 each | HTTP P/D, NIXL GPU KV transfer | Same pinned sessions / requests / C8 |

The target Router revision supports Program P/D over HTTP; gRPC Program P/D
is rejected by its configuration validator. These cases use Python HTTP workers
from the same CI image, matching the native HTTP P/D handoff. This does not backport a different Router
implementation or replace the existing gRPC KV-aware scenarios.

## Configuration and late-bound model

The manifests are `cases/pd_merge_program_ttl.json` and
`cases/pd_disagg_program_ttl.json`. Their model is intentionally `null`.
Select the model explicitly with `MODEL`; missing input fails before model
startup. Do not silently substitute the model from another case.

The selected small model must support the pinned trace and configured 32K
context, fit on one 24GB L4 alongside its 12GiB KV allocation, and work with
the CI image's vLLM / NIXL versions. The model is pending, so these requirements
and actual GPU execution still need confirmation.

The initial fixed TTL is **2 seconds**, configured in
`router_params.request_ttl_seconds`. This is a repeatable mechanism control,
not a tuned optimum or a test of the automatic Progress-TTL estimator. The
replay entry adds `kv_retention_ttl_seconds` to the existing canonical
`agentic_context` without changing Program IDs, task IDs, prompts, sampling
or request ordering. For P/D, `pd.explicit_ttl=true` enables that hint without
requiring the warm-remote feedback overlay. `max_acting_ttl_seconds` must cover
the chosen TTL.

`token_capacity_per_dp_rank: "auto"` is resolved before Router CLI generation:
use 95% of the smallest startup KV-token capacity across the four merged
workers, or only the two Decode workers for P/D. No A3 token capacity or
model-specific bytes-per-token formula is copied into this case. Missing
capacity fails before Router startup. Actual capacity, worker observations
and metrics URLs are saved in `program-scheduling-resolved.json`.

JSON selects the workload and settings, but JSON alone was not enough: the
launcher also has to enable Program scheduling, attach the TTL hint while
preserving identity, resolve capacity, and validate actual TTL activity.

## Run and inspect

Use the normal Router CI image and dependencies. From the repository root:

```bash
export MODEL="<chosen-small-model-or-local-path>"
python -m pytest -sv tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py \
  -k 'pd_merge and program_ttl and c8'
python -m pytest -sv tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py \
  -k 'pd_disagg and program_ttl and c8'
```

The existing launcher cold-starts workers and Router for each cell and cleans
up its own processes. Both cases use the same checked-in SHA256-pinned
TraceLab slice. Pinned cases ignore URL overrides and validate local input. Existing
replay coverage, request success accounting, session JCT, TTFT and TPOT
completeness checks remain in force.

`router_policy_checks` additionally requires nonzero Program transitions and
positive `request_hint` TTL count / sum with the configured mean. A missing
metric, zero TTL or fitted-only TTL cannot pass. KV placement lookup activity
fails the TTL-only check. These are feature-activity checks, not a claim that
TTL physically pins engine KV blocks.

`calibration.json` retains `scenario`, `router_policy`,
`program_scheduling_enabled`, `request_ttl_seconds`, and mechanism checks.
Native policy remains `consistent_hash`; the unique scenario and explicit
feature fields distinguish these results from native consistent-hash runs.
Results go to `tests/python/e2e/results/perf/router_policy/`; raw commands,
logs, replay records, resolved capacity and snapshots stay in
`tests/python/e2e/run/perf/router_policy/c*-*/`.

## CI rollout and performance gates

Two dedicated nightly steps use `mirror_hardwares: l4_4` and select one TTL-only
cell each. Set build-level **`PROGRAM_TTL_MODEL`** to enable them; it is passed
as `MODEL`. Without a nonempty model they are not scheduled. Existing mixed
and disaggregated jobs exclude `program_ttl`, so these manifests do not silently
enlarge those jobs.

The model is pending and all new numerical baselines are `null`. Initial runs
validate completeness and TTL activation and collect JCT / latency / TTFT;
**they do not yet enforce a numerical performance regression threshold**.
After selecting the model, take repeated cold-start measurements on the named
L4 lane and fill `baseline_metrics` with measured values and agreed tolerances.
Changing the model, trace, topology or TTL requires a new baseline.

CPU regression checks and CI-equivalent collection:

```bash
python -m pytest -q tests/python/unit/test_router_policy_program_ttl.py \
  tests/python/unit/test_router_policy_log_summary.py \
  tests/python/unit/test_router_policy_trace.py
python -m pytest --collect-only -q \
  tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py \
  -k 'pd_merge and program_ttl and c8'
python -m pytest --collect-only -q \
  tests/python/e2e/perf/router_policy/test_router_policy_scenarios.py \
  -k 'pd_disagg and program_ttl and c8'
```

Collection verifies selection, not model execution or measured performance.

## Validation record (2026-12-11)

- The CPU command above, including
  `tests/python/unit/test_router_policy_agentx.py`, passed 222 tests. After the
  final metrics-mapping and label checks, the focused
  `test_router_policy_program_ttl.py` suite passed all 25 tests.
- The two TTL CI selectors each collected one case. The existing selectors
  with `and not program_ttl` still collected three merged and two P/D cases.
- Ruff lint / format, the test-mark hook, `git diff --check`, generated replay
  entry syntax, and
  `python tools/pre_commit/check_buildkite.py .buildkite/test-nightly.yml`
  passed.
- L4 execution, model compatibility and numerical performance gates were not
  run: the model and measured baseline are still pending.
