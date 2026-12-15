#!/usr/bin/env python3
"""List or select one Router test from a trusted PR conversation comment."""

from __future__ import annotations

import argparse
import copy
import html
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from upload_pipeline import BUILDKITE_DIR, _Dumper, expand_steps, load_presets

TIERS = ("ready", "merge", "nightly")
NVIDIA_IF = 'build.env("ROCM_ONLY") != "1"'
NIGHTLY_CPU_IF = (
    "build.branch == pipeline.default_branch || "
    '!(build.pull_request.labels includes "ready")'
)


def _dependencies(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise ValueError("only named step dependencies support comment selection")


def _normalized(condition: str) -> str:
    return re.sub(r"\s+", "", condition)


def _candidates(steps, tier, parents=()):
    for source in steps:
        if not isinstance(source, dict):
            continue
        if isinstance(source.get("steps"), list):
            yield from _candidates(source["steps"], tier, (*parents, source))
            continue
        if not (
            source.get("command")
            or source.get("commands")
            or source.get("plugins")
            or source.get("mirror_hardwares")
        ):
            continue
        step = copy.deepcopy(source)
        dependencies = []
        conditions = []
        reason = ""
        inherited_env = {}
        for entry in (*parents, source):
            inherited_env.update(entry.get("env", {}))
            try:
                dependencies.extend(_dependencies(entry.get("depends_on")))
            except ValueError as exc:
                reason = str(exc)
            condition = entry.get("if")
            if condition:
                if (
                    tier == "nightly"
                    and entry in parents
                    and _normalized(condition) == _normalized(NIGHTLY_CPU_IF)
                ):
                    continue
                if _normalized(condition) != _normalized(NVIDIA_IF):
                    reason = "has a condition that is not supported for individual runs"
                conditions.append(condition)
            if entry.get("skip"):
                reason = "is explicitly skipped"
        if "matrix" in step or step.get("parallelism", 1) != 1:
            reason = "expands to multiple jobs"
        if set(dependencies) - {f"upload-{tier}-pipeline", "build", "image-build"}:
            reason = "depends on other test steps"
        step["depends_on"] = list(dict.fromkeys(dependencies))
        if inherited_env:
            step["env"] = inherited_env
        if conditions:
            step["if"] = " && ".join(
                f"({condition.strip()})" for condition in conditions
            )
        selector = step.get("key") or step.get("label")
        if isinstance(selector, str) and selector:
            yield {"tier": tier, "selector": selector, "step": step, "reason": reason}


def catalog(directory: Path = BUILDKITE_DIR) -> list[dict[str, Any]]:
    jobs = []
    for tier in TIERS:
        path = directory / f"test-{tier}.yml"
        if not path.is_file():
            continue
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        for candidate in _candidates(document["steps"], tier):
            candidate["env"] = document.get("env", {})
            jobs.append(candidate)
    return jobs


def select_job(selector: str, jobs: list[dict[str, Any]]) -> dict[str, Any]:
    tier, separator, name = selector.partition("/")
    if not separator or tier not in TIERS:
        tier, name = "", selector
    matches = [
        job
        for job in jobs
        if (not tier or job["tier"] == tier)
        and name in (job["step"].get("key"), job["step"].get("label"))
    ]
    if not matches:
        raise ValueError("unknown job; comment /ci to see the current list")
    if len(matches) != 1:
        raise ValueError(
            "ambiguous job; prefix its key or exact label with ready/, merge/, or nightly/"
        )
    job = matches[0]
    if job["reason"]:
        raise ValueError(f"this job {job['reason']}")
    return job


def render_job(job: dict[str, Any], directory: Path = BUILDKITE_DIR) -> str:
    bootstrap = yaml.safe_load(
        (directory / "bootstrap-upload-steps.yml").read_text(encoding="utf-8")
    )
    by_key = {
        step.get("key"): step for step in bootstrap["steps"] if isinstance(step, dict)
    }
    uploader = f"upload-{job['tier']}-pipeline"
    step = copy.deepcopy(job["step"])
    dependencies = []
    for dependency in step.pop("depends_on", []):
        if dependency == uploader:
            dependencies.extend(_dependencies(by_key[uploader].get("depends_on")))
        else:
            dependencies.append(dependency)
    dependencies = list(dict.fromkeys(dependencies))
    if set(dependencies) - {"build", "image-build"}:
        raise ValueError("the tier uploader requires unsupported prerequisites")
    if "image-build" in dependencies and "build" not in dependencies:
        dependencies.insert(0, "build")
    prerequisites = []
    for key in ("build", "image-build"):
        if key in dependencies:
            prerequisite = copy.deepcopy(by_key[key])
            if key == "image-build":
                # The explicit selection replaces the ready/nightly label gate.
                prerequisite["if"] = NVIDIA_IF
            prerequisites.append(prerequisite)
    step["depends_on"] = dependencies
    document = {
        "env": {**bootstrap.get("env", {}), **job["env"]},
        "steps": [*prerequisites, step],
    }
    document["steps"] = expand_steps(document["steps"], load_presets())
    return yaml.dump(document, Dumper=_Dumper, sort_keys=False, allow_unicode=True)


def _inline(value: str) -> str:
    fence = "`" * (max((len(run) for run in re.findall(r"`+", value)), default=0) + 1)
    return f"{fence} {value.replace(chr(10), ' ')} {fence}"


def list_reply(jobs: list[dict[str, Any]], commit: str) -> str:
    lines = [
        f"Router CI jobs for {_inline(commit[:12])}.",
        "",
        "Copy one command into a new PR comment.",
    ]
    for tier in TIERS:
        lines.extend(("", f"**{tier}**", ""))
        for job in jobs:
            if job["tier"] != tier:
                continue
            label = html.escape(job["step"].get("label", job["selector"]))
            if job["reason"]:
                lines.append(f"- {label}: unavailable individually ({job['reason']}).")
            else:
                selector = f"{tier}/{job['selector']}"
                lines.append(f"- {_inline('/ci ' + selector)} — {label}")
    lines.extend(
        (
            "",
            "Only repository users with write access can request runs. Test prerequisites are included.",
        )
    )
    return "\n".join(lines)


def github_request(method: str, path: str, token: str, body=None):
    request = urllib.request.Request(
        "https://api.github.com" + path,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def authorize_comment(payload: dict[str, Any], env: dict[str, str]):
    """Also usable from a trusted, agent-managed pre-checkout hook."""
    if payload.get("action") != "created":
        return None
    body = payload.get("comment", {}).get("body", "").strip()
    match = re.fullmatch(r"/ci(?:[ \t]+([^\r\n]+))?", body)
    if not match:
        return None
    repository = payload["repository"]["full_name"]
    author = payload["comment"]["user"]["login"]
    number = payload["issue"]["number"]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository, flags=re.ASCII):
        raise ValueError("invalid repository")
    build_repository = re.fullmatch(
        r"(?:git@github\.com:|https://github\.com/)([\w.-]+/[\w.-]+?)(?:\.git)?",
        env.get("BUILDKITE_REPO", ""),
        flags=re.ASCII,
    )
    if not build_repository or build_repository[1].lower() != repository.lower():
        raise ValueError("comment repository does not match this pipeline")
    if not re.fullmatch(r"[\w-]+", author, flags=re.ASCII):
        raise ValueError("invalid comment author")
    if "pull_request" not in payload["issue"] or str(number) != env.get(
        "BUILDKITE_PULL_REQUEST"
    ):
        raise ValueError("comment must belong to this build's pull request")
    token = env.get("CI_COMMENT_GITHUB_TOKEN", "")
    if not token:
        raise ValueError("CI_COMMENT_GITHUB_TOKEN is required on the bootstrap agent")
    permission = github_request(
        "GET", f"/repos/{repository}/collaborators/{author}/permission", token
    )
    if permission.get("permission") not in {"write", "admin"}:
        raise ValueError("comment author does not have repository write access")
    pull_request = github_request("GET", f"/repos/{repository}/pulls/{number}", token)
    commit = env.get("BUILDKITE_COMMIT", "")
    if (
        not re.fullmatch(r"[0-9a-f]{40}", commit)
        or pull_request["head"]["sha"] != commit
    ):
        raise ValueError(
            "PR head changed; post a new /ci comment for the latest commit"
        )
    return repository, number, commit, token, match[1]


def handle_comment(payload: dict[str, Any], env: dict[str, str]) -> str:
    """Consume one created comment; untrusted comments cannot upload a pipeline."""
    authorized = authorize_comment(payload, env)
    if authorized is None:
        return "ignored"
    repository, number, commit, token, selector = authorized
    reply_path = f"/repos/{repository}/issues/{number}/comments"
    jobs = catalog()
    if selector is None or selector == "list":
        github_request("POST", reply_path, token, {"body": list_reply(jobs, commit)})
        return "listed"
    try:
        job = select_job(selector, jobs)
        if job["step"].get("if") and env.get("ROCM_ONLY") == "1":
            raise ValueError("this NVIDIA job is unavailable when ROCM_ONLY=1")
        content = render_job(job)
    except ValueError as exc:
        github_request("POST", reply_path, token, {"body": f"Router CI: {exc}."})
        raise
    subprocess.run(
        ["buildkite-agent", "pipeline", "upload"], input=content, text=True, check=True
    )
    github_request(
        "POST",
        reply_path,
        token,
        {
            "body": f"Router CI scheduled {_inline(selector)} for {_inline(commit[:12])}."
        },
    )
    return "scheduled"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--authorize-only", action="store_true")
    modes.add_argument("--preview", nargs="?", const="", metavar="JOB")
    args = parser.parse_args(argv)
    if args.preview is not None:
        jobs = catalog()
        if args.preview:
            print(render_job(select_job(args.preview, jobs)), end="")
        else:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip()
            print(list_reply(jobs, commit))
        return
    webhook = subprocess.check_output(
        ["buildkite-agent", "meta-data", "get", "buildkite:webhook"],
        text=True,
        encoding="utf-8",
    )
    if args.authorize_only:
        authorized = authorize_comment(json.loads(webhook), dict(os.environ))
        result = "authorized" if authorized is not None else "ignored"
    else:
        result = handle_comment(json.loads(webhook), dict(os.environ))
    print(f"Router comment CI: {result}")


if __name__ == "__main__":
    main()
