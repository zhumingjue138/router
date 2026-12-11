#!/usr/bin/env python3
"""Build immutable Router snapshots for the two-colocated-worker experiment."""

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

PERSONAL_SHA = "52b3662db41b68275e174bc66e7291fe8da76e28"
BASELINE_SHA = "1fbcde7443d75b36befb61bc081f64c2a1f13a4b"
PROFILES = {
    "both": ("https://github.com/LiangTengwen/router.git", PERSONAL_SHA, "0.1.17"),
    "consistent_hash": ("https://github.com/vllm-project/router.git", "v0.1.15", "0.1.15"),
}
BUILD = ["cargo", "build", "--release", "--locked", "--bin", "vllm-router", "--message-format=json-render-diagnostics"]


def output(argv, **kw):
    return subprocess.check_output(argv, text=True, **kw).strip()


def git(source, *args):
    return output(["git", "-C", str(source), *args])


def sha256(path):
    with Path(path).open("rb") as handle:
        return (
            hashlib.file_digest(handle, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(handle.read()).hexdigest()
        )


def version(binary, expected):
    raw = output([str(binary), "--version"], stderr=subprocess.STDOUT)
    if not re.search(r"^vllm-router\s+" + re.escape(expected) + r"\s*$", raw, re.M):
        raise ValueError(f"Expected vllm-router {expected}, got {raw}")
    return raw


def cargo_binary(messages, source):
    binaries = set()
    for line in messages.splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        target = item.get("target", {})
        if (
            item.get("reason") == "compiler-artifact"
            and target.get("name") == "vllm-router"
            and "bin" in target.get("kind", [])
            and item.get("executable")
        ):
            path = Path(item["executable"])
            binaries.add((path if path.is_absolute() else source / path).resolve())
    if len(binaries) != 1:
        raise ValueError(f"Cargo reported {len(binaries)} Router executables; inspect build.jsonl")
    return binaries.pop()


def build(arm, source, output_dir):
    repository, ref, expected_version = PROFILES[arm]
    source, output_dir = source.resolve(), output_dir.resolve()
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", repository, str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "fetch", "origin", ref], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", ref], check=True)
    if Path(git(source, "rev-parse", "--show-toplevel")).resolve() != source:
        raise ValueError(f"Not an independent checkout: {source}")
    if git(source, "remote", "get-url", "origin").removesuffix(".git") != repository.removesuffix(".git"):
        raise ValueError(f"Unexpected repository in {source}")
    if git(source, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Tracked files changed in {source}; use a new source directory")
    commit = git(source, "rev-parse", "HEAD")
    wanted = ref if arm == "both" else git(source, "rev-parse", f"refs/tags/{ref}^{{commit}}")
    if arm == "consistent_hash" and wanted != BASELINE_SHA:
        raise ValueError(f"Official tag moved: expected {BASELINE_SHA}, got {wanted}")
    if commit != wanted:
        raise ValueError(f"{source} is at {commit}, expected {wanted}; use a fresh --source-dir")
    destination = output_dir / f"vllm-router-{arm}-{commit[:12]}"
    receipt_path = Path(str(destination) + ".json")
    output_dir.mkdir(parents=True, exist_ok=True)
    if destination.exists() or receipt_path.exists():
        if destination.is_file() and receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("source_commit") == commit and receipt.get("sha256") == sha256(destination):
                version(destination, expected_version)
                (output_dir / f"{arm}-binary.txt").write_text(str(destination) + "\n")
                print(f"Reusing verified snapshot: {destination}", flush=True)
                return
        raise FileExistsError(f"Refusing to overwrite {destination}")
    print(f"Building {arm}: {repository}@{commit}", flush=True)
    with (output_dir / f"{arm}-build.jsonl").open("w") as log:
        subprocess.run(BUILD, cwd=source, stdout=log, check=True)
    binary = cargo_binary((output_dir / f"{arm}-build.jsonl").read_text(), source)
    if git(source, "status", "--porcelain", "--untracked-files=no") or git(source, "rev-parse", "HEAD") != commit:
        raise ValueError("Build changed tracked sources or HEAD; refusing to label the binary")
    raw = version(binary, expected_version)
    shutil.copy2(binary, destination)
    receipt = {
        "profile": arm,
        "source_repository": repository,
        "source_commit": commit,
        "source_tag": "v0.1.15" if arm == "consistent_hash" else None,
        "source_branch": "refactor-pd" if arm == "both" else None,
        "version": f"vllm-router {expected_version}",
        "version_raw": raw,
        "original_binary": str(binary),
        "binary": str(destination),
        "sha256": sha256(destination),
        "build_command": BUILD,
        "source_directory": str(source),
        "source_dirty": False,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    (output_dir / f"{arm}-binary.txt").write_text(str(destination) + "\n")
    print(f"Snapshot: {destination}\nReceipt: {receipt_path}", flush=True)


def verify(binary, arm):
    binary = Path(binary).resolve()
    receipt = json.loads(Path(str(binary) + ".json").read_text())
    repository, ref, expected = PROFILES[arm]
    if receipt.get("profile") != arm or receipt.get("source_repository") != repository:
        raise ValueError("Router receipt profile/repository mismatch")
    if arm == "both" and receipt.get("source_commit") != PERSONAL_SHA:
        raise ValueError("both requires this package's pinned refactor-pd commit; rebuild with build_routers.py")
    if arm == "consistent_hash" and receipt.get("source_tag") != ref:
        raise ValueError("Baseline receipt is not the official v0.1.15 tag")
    if arm == "consistent_hash" and receipt.get("source_commit") != BASELINE_SHA:
        raise ValueError("Baseline receipt does not match the pinned official tag commit")
    if receipt.get("source_dirty") is not False or receipt.get("sha256") != sha256(binary):
        raise ValueError("Router binary changed or source was dirty")
    version(binary, expected)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=PROFILES)
    parser.add_argument("--blog-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    source = args.source_dir or args.blog_root / (
        "router-pd-refactor-52b3662/router" if args.arm == "both" else "router-0-1-15/router"
    )
    build(args.arm, source, args.output_dir or args.blog_root / "router-colocated-bins")


if __name__ == "__main__":
    main()
