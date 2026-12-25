"""Approve and select a verified local knowledge index for the next server start."""

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

from agent_banking.chunking.publication_io import atomic_json, content_hash, file_hash, publication_lock


def index_snapshot(index):
    """Compute a content hash across inventory, metadata, and SQLite collection files of an index."""
    index = Path(index).resolve()
    inventory = index / "knowledge_inventory.json"
    meta = index / "meta.json"
    collections = sorted(index.glob("collection/*/storage.sqlite"))
    if not inventory.is_file() or not meta.is_file() or not collections:
        raise ValueError("A release requires a verified local Qdrant index and its inventory")
    file_paths = [inventory, meta, *collections]
    for database in collections:
        wal = database.with_name(database.name + "-wal")
        if wal.is_file() and wal.stat().st_size:
            file_paths.append(wal)
    return content_hash({path.relative_to(index).as_posix(): file_hash(path) for path in file_paths})


def _load(path):
    """Load and parse a UTF-8 JSON file from path."""
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _selection(path):
    """Read and validate the release selection state file, defaulting to empty state."""
    if not path.exists():
        return {"active": None, "previous": None, "events": []}
    state = _load(path)
    if not isinstance(state, dict) or not isinstance(state.get("events"), list):
        raise ValueError("Invalid knowledge release selection")
    return state


def _entry_path(entry):
    """Validate a release entry's index snapshot hash and return its directory path."""
    if not isinstance(entry, dict):
        raise ValueError("There is no selected knowledge release")
    index = Path(entry["index"])
    if index_snapshot(index) != entry["snapshot"]:
        raise ValueError("The approved knowledge index has changed")
    return index


def active_release_path(path):
    """Return the verified path of the currently active knowledge release index."""
    return _entry_path(_selection(Path(path)).get("active"))


def _entry(index, report_path):
    """Validate a passing release gate report and full-coverage inventory and build a release entry."""
    index = Path(index).resolve()
    report_path = Path(report_path).resolve()
    report = _load(report_path)
    snapshot = index_snapshot(index)
    gate = report.get("release_gate") or {}
    if (report.get("index_snapshot") != snapshot or report.get("index_path") != str(index)
            or gate.get("passed") is not True):
        raise ValueError("A passing release gate report for this exact index is required")
    inventory = _load(index / "knowledge_inventory.json")
    if (inventory.get("complete_source_coverage") is not True or not inventory.get("documents")
            or inventory.get("unavailable_image_documents")
            or report.get("corpus_chunks") != inventory.get("chunks")):
        raise ValueError("The release index must cover the full corpus and required images")
    return {"index": str(index), "snapshot": snapshot, "report_sha256": file_hash(report_path)}


def change_release(path, action, *, index=None, report=None, reviewer, note=""):
    """Approve a new index or roll back to the previous release under the publication lock."""
    path = Path(path).resolve()
    if not reviewer.strip():
        raise ValueError("A reviewer is required")
    if action not in {"approve", "rollback"}:
        raise ValueError("Invalid release action")
    with publication_lock(path.parent):
        state = _selection(path)
        active = state.get("active")
        if action == "approve":
            entry = _entry(index, report)
            if active and entry["index"] == active["index"]:
                if entry["snapshot"] != active["snapshot"]:
                    raise ValueError("Stage an updated index in a new directory")
                return state
        else:
            entry = state.get("previous")
            _entry_path(entry)
        events = list(state["events"])
        events.append({
            "action": action, "reviewer": reviewer.strip(), "note": note.strip(),
            "index": entry["index"], "snapshot": entry["snapshot"], "at": datetime.now(UTC).isoformat(),
        })
        updated = {"active": entry, "previous": active, "events": events}
        atomic_json(path, updated)
        return updated


def main():
    """CLI entrypoint to approve, roll back, or inspect the selected knowledge release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    approval = commands.add_parser("approve")
    approval.add_argument("--index", type=Path, required=True)
    approval.add_argument("--report", type=Path, required=True)
    rollback = commands.add_parser("rollback")
    commands.add_parser("status")
    for command in (approval, rollback):
        command.add_argument("--reviewer", required=True)
        command.add_argument("--note", default="")
    args = parser.parse_args()
    try:
        if args.action == "status":
            state = _selection(args.file)
        else:
            state = change_release(
                args.file, args.action, index=getattr(args, "index", None), report=getattr(args, "report", None),
                reviewer=args.reviewer, note=args.note,
            )
        print(json.dumps(state, ensure_ascii=False, indent=2))
    except (KeyError, ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
