# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run frozen, answer-stripped science banks through current Taskforge.

The old handoff is an immutable dataset format, not an executable Taskforge
installation. Conversion checks every original file hash, binds author hydration
into the new proposal identity, and keeps scientific/release clearance separate
from Taskforge's own terminal decision. Workflow binding stays in experiments.
"""

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from fray.types import ResourceConfig
from pydantic import TypeAdapter
from rigging.filesystem.factory import open_url
from rigging.filesystem.s3_compat import configure_coreweave_s3
from taskcompendium.models import TaskResource
from taskcompendium.runtime.resources import inline_resource
from taskforge.config import WorkspaceHydration
from taskforge.driver import one
from taskforge.model.proposal import Environment, SourceKind, SourceRef, parse, render
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset, ShardInfo

RESOURCES = TypeAdapter(tuple[TaskResource, ...])


@dataclass(frozen=True, slots=True)
class BankInput:
    bank: str
    candidate_id: str
    proposal: str
    workspace: str
    workspace_sha256: str


INPUTS = TypeAdapter(tuple[BankInput, ...])


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def write_new(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)


def convert_bank(
    bank: Path, label: str, destination: Path, published_root: str, exclusions: dict
) -> tuple[BankInput, ...]:
    """Convert one frozen legacy-format bank without importing its old runtime."""
    if not label or PurePosixPath(label).name != label or label in (".", ".."):
        raise ValueError("Bank label must be a single path component")
    raw_manifest = (bank / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    rows = []
    for entry in manifest["proposals"]:
        cid = entry["candidate_id"]
        if len(cid) != 64 or any(c not in "0123456789abcdef" for c in cid) or entry["directory"] != cid:
            raise ValueError("Invalid frozen candidate identity")
        directory = bank / cid
        local_manifest = json.loads((directory / "manifest.json").read_bytes())
        payloads = {}
        for name, expected in local_manifest["files"].items():
            if PurePosixPath(name).name != name or name in (".", "..") or (directory / name).is_symlink():
                raise ValueError("Unsafe frozen artifact name")
            raw = (directory / name).read_bytes()
            if sha256(raw) != expected:
                raise ValueError("Frozen build input hash changed: " + name)
            payloads[name] = raw
        old = json.loads(payloads["proposal.json"])
        if set(payloads) != {"proposal.json", *old["header"]["resources"]}:
            raise ValueError("Unhashed or undeclared build inputs")
        spec = json.loads(payloads["candidate.json"])
        provenance = json.loads(payloads["provenance.json"])
        if "expected_json" in spec:
            raise ValueError("Generator answer hypothesis reached the author handoff")
        snapshot = provenance["source_snapshot"]
        if (
            sha256(payloads[snapshot]) != provenance["source_sha256"]
            or old["header"]["source"]["hash"] != "sha256:" + provenance["source_sha256"]
        ):
            raise ValueError("Frozen original source differs from provenance")
        packet = sorted(({k: r[k] for k in ("path", "content")} for r in spec["resources"]), key=lambda r: r["path"])
        packet_hash = sha256(json.dumps(packet, sort_keys=True, ensure_ascii=False).encode())
        if cid in exclusions["excluded_candidate_ids"] or packet_hash in exclusions["excluded_resource_bundle_sha256"]:
            raise ValueError("Excluded public packet reached the bank")
        # Explicit conversion of this dataset's old format, not a fallback for
        # multiple Taskforge installations. Keep the original proposal untouched.
        machine = old["header"].pop("solver_machine")
        if old["header"]["verification"] != "code":
            raise ValueError("The frozen science-bank format requires code verification")
        old["header"]["composite"] = []
        native = parse(json.dumps(old))
        if local_manifest["proposal_digest"] != entry["proposal_digest"]:
            raise ValueError("Frozen proposal manifests disagree")
        binding = {
            "bank": label,
            "bank_manifest_sha256": sha256(raw_manifest),
            "candidate_id": cid,
            "legacy_proposal_digest": entry["proposal_digest"],
            "legacy_solver_machine": machine,
            "original_source": old["header"]["source"],
            "original_files": local_manifest["files"],
            "clearance": "private unverified; Taskforge acceptance is not scientific or rights clearance",
        }
        files = tuple(
            inline_resource("workspace/" + name, raw)
            for name, raw in sorted(payloads.items())
            if name != "proposal.json"
        )
        files += (inline_resource("workspace/bank-binding.json", canonical(binding)),)
        workspace = RESOURCES.dump_json(files, indent=2)
        digest = sha256(workspace)
        header = replace(
            native.header,
            environment=Environment.CONTAINER,
            source=SourceRef(SourceKind.CAPABILITY, f"science-bank:{label}:{cid}", "sha256:" + digest),
        )
        proposal = render(replace(native, header=header))
        parse(proposal)
        base = destination / label
        write_new(base / f"{cid}.proposal.json", proposal.encode())
        write_new(base / f"{cid}.workspace.json", workspace)
        rows.append(
            BankInput(
                label,
                cid,
                f"{published_root}/{label}/{cid}.proposal.json",
                f"{published_root}/{label}/{cid}.workspace.json",
                digest,
            )
        )
    write_new(destination / label / "original-bank-manifest.json", raw_manifest)
    return tuple(rows)


def prepare_source(
    proposal_path: Path, source_directory: Path, label: str, destination: Path, published_root: str
) -> BankInput:
    """Bind a curated local source packet and proposal to a replay-safe author workspace.

    This only packages operator-reviewed inputs. It does not fetch sources, run
    notebooks, generate proposals, or certify that attachments are answer-free.
    """
    if not label or PurePosixPath(label).name != label or label in (".", ".."):
        raise ValueError("Source label must be a single path component")
    original = proposal_path.read_bytes()
    native = parse(original.decode())
    if native.header.environment is not Environment.CONTAINER or native.header.null_reason is not None:
        raise ValueError("Source packets require a non-null container proposal")
    if not source_directory.is_dir() or source_directory.is_symlink():
        raise ValueError("Source directory must be a regular curated directory")
    payloads = {}
    for path in sorted(source_directory.rglob("*")):
        relative = path.relative_to(source_directory)
        if path.is_symlink() or any(part.startswith(".") for part in relative.parts):
            raise ValueError("Curate the packet first: no symlinks or hidden paths: " + str(relative))
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Source packets require regular files: " + str(relative))
        payloads["source/" + relative.as_posix()] = path.read_bytes()
    if not payloads or set(native.header.resources) - payloads.keys():
        raise ValueError("Attach source files and declare resources as source/<relative-path>")
    binding = {
        "original_source": json.loads(original)["header"]["source"],
        "proposal_sha256": sha256(original),
        "files": {name: sha256(raw) for name, raw in payloads.items()},
        "clearance": "operator-curated inputs; independent scientific and release review required",
    }
    cid = sha256(canonical(binding))
    files = tuple(inline_resource("workspace/" + name, raw) for name, raw in payloads.items())
    files += (inline_resource("workspace/source-binding.json", canonical(binding)),)
    workspace = RESOURCES.dump_json(files, indent=2)
    digest = sha256(workspace)
    header = replace(
        native.header,
        id=label + "-" + cid,
        source=SourceRef(native.header.source.kind, native.header.source.ref, "sha256:" + digest),
    )
    base = destination / label
    write_new(base / f"{cid}.proposal.json", render(replace(native, header=header)).encode())
    write_new(base / f"{cid}.workspace.json", workspace)
    write_new(base / f"{cid}.original-proposal.json", original)
    return BankInput(
        label,
        cid,
        f"{published_root}/{label}/{cid}.proposal.json",
        f"{published_root}/{label}/{cid}.workspace.json",
        digest,
    )


def convert_archive(
    archive: Path, expected_sha256: str, label: str, destination: Path, published_root: str, exclusions: dict
) -> tuple[BankInput, ...]:
    """Verify the published whole-bank digest before opening its build manifests."""
    if sha256(archive.read_bytes()) != expected_sha256:
        raise ValueError("Frozen bank archive hash mismatch")
    with tempfile.TemporaryDirectory(prefix="science-bank-") as temporary:
        with tarfile.open(archive, "r:gz") as bundle:
            members = bundle.getmembers()
            if any(not (m.isfile() or m.isdir()) for m in members):
                raise ValueError("Bank archives may contain only regular files and directories")
            bundle.extractall(temporary, filter="data")
        return convert_bank(Path(temporary) / "taskforge-handoff", label, destination, published_root, exclusions)


def hydration(row: BankInput) -> WorkspaceHydration:
    """Verify the immutable author files and their binding to the actual input."""
    with open_url(row.workspace, "rb") as stream:
        raw = stream.read()
    if sha256(raw) != row.workspace_sha256:
        raise ValueError("Author workspace hash mismatch")
    with open_url(row.proposal, "rt") as stream:
        native = parse(stream.read())
    if native.header.source.hash != "sha256:" + row.workspace_sha256:
        raise ValueError("Proposal and author workspace identities differ")
    files = RESOURCES.validate_json(raw)
    if len({f.path for f in files}) != len(files) or any(not f.path.startswith("workspace/") for f in files):
        raise ValueError("Author workspace files must be unique and inside workspace/")
    return WorkspaceHydration(files)


def run_shard(rows: Iterable[dict], _info: ShardInfo) -> Iterator[dict]:
    """Run each full lifecycle in a clean subprocess; retain every failure row."""
    for row in rows:
        command = [sys.executable, "-u", "-m", "experiments.taskforge.science_banks", "one", "--row", json.dumps(row)]
        result = subprocess.run(command, check=False)
        # Native Taskforge publishes held/bug evidence; a failing item must not
        # silently disappear or abandon unrelated rows in the shard.
        yield {
            "bank": row["input"]["bank"],
            "candidate_id": row["input"]["candidate_id"],
            "process_exit": result.returncode,
            "output": row["output"],
            "science_cleared": False,
        }


def run_pipeline(rows: list[dict], output: str, name: str, workers: int) -> None:
    """Bind the old single-outer-map design to current Zephyr and Taskforge."""
    if not rows or workers < 1:
        raise ValueError("Nonempty input rows and positive workers required")
    shards = min(workers, len(rows))
    graph = Dataset.from_list(rows).reshard(shards).map_shard(run_shard).write_jsonl(output + "/{shard}.jsonl")
    with ZephyrContext(
        name=name,
        max_workers=shards,
        heartbeat_timeout=900,
        resources=ResourceConfig(cpu=1, ram="4g", disk="16g", regions=None, preemptible=True),
        coordinator_resources=ResourceConfig(cpu=0.1, ram="2g", disk="8g", regions=None, preemptible=True),
    ) as context:
        context.execute(graph, name=name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--bank", action="append", nargs=3, metavar=("LABEL", "ARCHIVE", "SHA256"), required=True)
    prepare.add_argument("--destination", type=Path, required=True)
    prepare.add_argument("--published-root", required=True)
    prepare.add_argument("--exclusions", type=Path, required=True)
    source = commands.add_parser("prepare-source", help="Package a curated source directory without model calls")
    source.add_argument("--proposal", type=Path, required=True)
    source.add_argument("--source-directory", type=Path, required=True)
    source.add_argument("--label", required=True)
    source.add_argument("--destination", type=Path, required=True)
    source.add_argument("--published-root", required=True)
    source.add_argument("--output", required=True, help="Native result root, separate from the input packet")
    source.add_argument("--policy", required=True, help="Frozen native policy overlay path or URI")
    single = commands.add_parser("one")
    single.add_argument("--row", required=True)
    single.add_argument("--resume-held", action="store_true", help="Explicitly recover this input's native held log")
    run = commands.add_parser("run")
    run.add_argument("--rows", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--name", required=True)
    run.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare-source":
        item = prepare_source(
            args.proposal, args.source_directory, args.label, args.destination, args.published_root.rstrip("/")
        )
        write_new(args.destination / "inputs.json", INPUTS.dump_json((item,), indent=2))
        row = {"input": json.loads(TypeAdapter(BankInput).dump_json(item)), "output": args.output, "policy": args.policy}
        write_new(args.destination / "rows.json", canonical([row]))
        print(json.dumps({"proposals": 1, "rows": str(args.destination / "rows.json"), "science_cleared": 0}))
        return
    if args.command == "prepare":
        rows = []
        exclusions = json.loads(args.exclusions.read_bytes())
        for label, archive, digest in args.bank:
            rows.extend(
                convert_archive(
                    Path(archive), digest, label, args.destination, args.published_root.rstrip("/"), exclusions
                )
            )
        write_new(args.destination / "inputs.json", INPUTS.dump_json(tuple(rows), indent=2))
        print(json.dumps({"proposals": len(rows), "science_cleared": 0}))
        return
    configure_coreweave_s3()
    if args.command == "one":
        row = json.loads(args.row)
        item = TypeAdapter(BankInput).validate_python(row["input"])
        workspace = hydration(item)
        native = argparse.Namespace(
            inputs=item.proposal,
            output=row["output"],
            policy=row["policy"],
            arm="S",
            work_dir="science-forge-work",
            resume_held=args.resume_held,
        )
        asyncio.run(one(native, workspace=workspace))
        return
    with open_url(args.rows, "rt") as stream:
        rows = json.load(stream)
    run_pipeline(rows, args.output, args.name, args.workers)


if __name__ == "__main__":
    main()
