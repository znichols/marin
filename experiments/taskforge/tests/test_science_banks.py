# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from fray.local_backend import LocalClient
from taskforge.driver import check_seed
from taskforge.model.proposal import (
    REQUIRED_HEADINGS,
    BuildItem,
    Environment,
    Grounding,
    ProposalHeader,
    ResearchNeed,
    SourceKind,
    SourceRef,
    TaskProposal,
    Verification,
    parse,
    render,
)
from taskforge.model.workpiece import WORKPIECE, Workpiece
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.taskforge.science_banks import (
    INPUTS,
    canonical,
    convert_archive,
    hydration,
    prepare_source,
    run_shard,
    sha256,
    write_new,
)

EXCLUSIONS = {"excluded_candidate_ids": [], "excluded_resource_bundle_sha256": []}


@pytest.fixture
def archive(tmp_path: Path) -> tuple[Path, str]:
    bank = tmp_path / "taskforge-handoff"
    cid = "a" * 64
    directory = bank / cid
    raw = b"x\n1\n2\n"
    header = ProposalHeader(
        id="science-" + cid,
        source=SourceRef(SourceKind.CAPABILITY, "source:1", "sha256:" + sha256(raw)),
        environment=Environment.SHELLSIM,
        verification=Verification.CODE,
        composite=(),
        grounding=Grounding.UNVERIFIED,
        research_need=ResearchNeed.NOT_NEEDED,
        research_reason="All inputs are attached",
        research=(),
        build=(BuildItem("reference", "Compute it"),),
        resources=("candidate.json", "source.csv", "provenance.json"),
        null_reason=None,
    )
    proposal = json.loads(render(TaskProposal(header, "\n".join("## " + h + "\nFixture." for h in REQUIRED_HEADINGS))))
    proposal["header"]["solver_machine"] = "packages"
    proposal["header"].pop("composite")
    payloads = {
        "source.csv": raw,
        "proposal.json": canonical(proposal),
        "candidate.json": canonical({"resources": [{"path": "workspace/data/a.csv", "content": "x\n1\n2\n"}]}),
        "provenance.json": canonical({"source_snapshot": "source.csv", "source_sha256": sha256(raw)}),
    }
    for name, data in payloads.items():
        write_new(directory / name, data)
    write_new(
        directory / "manifest.json",
        canonical({"files": {k: sha256(v) for k, v in payloads.items()}, "proposal_digest": "legacy"}),
    )
    write_new(
        bank / "manifest.json",
        canonical({"proposals": [{"candidate_id": cid, "directory": cid, "proposal_digest": "legacy"}]}),
    )
    target = tmp_path / "bank.tar.gz"
    with tarfile.open(target, "w:gz") as bundle:
        bundle.add(bank, arcname="taskforge-handoff")
    return target, sha256(target.read_bytes())


def test_bank_hydrates_and_binds_replay_identity(archive: tuple[Path, str], tmp_path: Path) -> None:
    target = tmp_path / "converted"
    rows = convert_archive(*archive, "8k", target, str(target), EXCLUSIONS)
    (row,) = rows
    native = parse(Path(row.proposal).read_text())
    workspace = hydration(row)
    files = {r.path: base64.b64decode(r.source.content_base64) for r in workspace.static}
    assert files["workspace/source.csv"] == b"x\n1\n2\n"
    assert "expected_json" not in json.loads(files["workspace/candidate.json"])
    assert native.header.environment is Environment.CONTAINER
    assert native.header.grounding is Grounding.UNVERIFIED
    published = tmp_path / "workpiece.json"
    published.write_bytes(WORKPIECE.dump_json(Workpiece(native.header.id, native)))
    check_seed(published, Workpiece(native.header.id, native))
    # A changed author payload cannot resume the first payload's event stream,
    # even if the caller deliberately regenerates its workspace hash.
    document = json.loads(Path(row.proposal).read_bytes())
    document["header"]["source"]["hash"] = "sha256:changed-workspace"
    revised = parse(json.dumps(document))
    with pytest.raises(ValueError, match="another version"):
        check_seed(published, Workpiece(revised.header.id, revised))


def test_changed_workspace_fails_before_authoring(archive: tuple[Path, str], tmp_path: Path) -> None:
    target = tmp_path / "converted"
    (row,) = convert_archive(*archive, "32k", target, str(target), EXCLUSIONS)
    Path(row.workspace).write_bytes(b"[]")
    with pytest.raises(ValueError, match="workspace hash"):
        hydration(row)


def test_archive_pin_rejects_replaced_bank(archive: tuple[Path, str], tmp_path: Path) -> None:
    path, digest = archive
    path.write_bytes(b"replacement")
    target = tmp_path / "converted"
    with pytest.raises(ValueError, match="archive hash"):
        convert_archive(path, digest, "8k", target, str(target), EXCLUSIONS)
    assert not target.exists()


def test_source_packet_cli_hydrates_without_private_artifacts(tmp_path: Path) -> None:
    root = Path(__file__).parents[3]
    examples = root / "experiments/taskforge/examples"
    source = tmp_path / "source"
    shutil.copytree(examples / "source_packet", source)
    target = tmp_path / "prepared"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.taskforge.science_banks",
            "prepare-source",
            "--proposal",
            str(examples / "notebook.proposal.json"),
            "--source-directory",
            str(source),
            "--label",
            "notebook-demo",
            "--destination",
            str(target),
            "--published-root",
            str(target),
            "--output",
            str(tmp_path / "results"),
            "--policy",
            str(examples / "local-policy.json"),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    (row,) = INPUTS.validate_json((target / "inputs.json").read_bytes())
    workspace = hydration(row)
    files = {r.path: base64.b64decode(r.source.content_base64) for r in workspace.static}
    assert files["workspace/source/measurements.csv"] == (source / "measurements.csv").read_bytes()
    notebook = json.loads(files["workspace/source/workflow.ipynb"])
    assert all(not cell.get("outputs") for cell in notebook["cells"])
    runs = json.loads((target / "rows.json").read_bytes())
    assert runs[0]["input"]["candidate_id"] == row.candidate_id
    assert runs[0]["output"] == str(tmp_path / "results")
    # A source edit creates a separate output/replay identity, even with the same proposal.
    (source / "measurements.csv").write_text("sample,condition,time_hours,signal_units\nA1,control,0,99\n")
    changed = prepare_source(
        examples / "notebook.proposal.json", source, "notebook-demo", tmp_path / "changed", str(tmp_path / "changed")
    )
    assert changed.candidate_id != row.candidate_id
    assert changed.workspace_sha256 != row.workspace_sha256


def test_source_packet_cannot_attach_an_outside_symlink(tmp_path: Path) -> None:
    examples = Path(__file__).parents[1] / "examples"
    source = tmp_path / "source"
    shutil.copytree(examples / "source_packet", source)
    private = tmp_path / "private.txt"
    private.write_text("do not attach this outside file")
    (source / "outside.txt").symlink_to(private)
    target = tmp_path / "prepared"
    with pytest.raises(ValueError, match="symlinks"):
        prepare_source(examples / "notebook.proposal.json", source, "notebook-demo", target, str(target))
    assert not target.exists()


def test_real_zephyr_shard_invocation_before_any_lifecycle(tmp_path: Path) -> None:
    # A genuinely empty source is optimized away. A nonempty source filtered
    # inside the shard forces Zephyr to invoke the real mapper with ShardInfo,
    # but never starts a lifecycle subprocess or requires model credentials.
    graph = Dataset.from_list([{"run": False}]).filter(lambda row: row["run"]).map_shard(run_shard)
    client = LocalClient()
    try:
        with ZephyrContext(
            client=client,
            max_workers=1,
            chunk_storage_prefix=str(tmp_path / "chunks"),
            name="science-bank-empty-shard",
        ) as context:
            assert context.execute(graph).results == []
    finally:
        client.shutdown()
