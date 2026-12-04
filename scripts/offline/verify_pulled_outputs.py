"""Verify a laptop mirror of production outputs against the server's own digests.

Every pulled file that a production record lists is re-hashed and compared with the
SHA-256 that record holds:

* ``stage_completion.json``, ``stage_manifest.json``, ``prepare_manifest.json`` and
  ``model_manifest.json``: ``outputs`` maps a name to ``{"path", "sha256"}`` with a
  server path, mapped under the mirror's ``outputs/``;
* ``study1_analysis_manifest.json`` and ``*.figure.json``: ``outputs_sha256`` (Study-1
  figures) or ``output_sha256`` (publication figures) maps a path relative to the
  manifest's directory to its SHA-256.

A listed file that was not pulled (arrays, shards, logs) is counted, not an error; a
pulled file whose digest differs, or a mirror in which nothing could be verified
(e.g. a wrong remote outputs root), is an error (exit 1).  Read-only.  Not imported or
executed by production code.

Usage:
    python scripts/offline/verify_pulled_outputs.py ~/e3sse-production-mirror
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PATH_RECORDS = ("stage_completion.json", "stage_manifest.json", "prepare_manifest.json",
                "model_manifest.json")
RELATIVE_RECORDS = ("study1_analysis_manifest.json",)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def listed(record_path: Path, record: dict, remote: str, mirror: Path):
    """(local path, expected SHA-256) for every output the record lists."""

    if record_path.name in PATH_RECORDS:
        for entry in (record.get("outputs") or {}).values():
            if isinstance(entry, dict) and "path" in entry and "sha256" in entry:
                path = str(entry["path"])
                if path.startswith(remote.rstrip("/") + "/"):
                    yield mirror / "outputs" / path[len(remote.rstrip("/")) + 1:], entry["sha256"]
                else:
                    yield None, path  # outside the outputs root: not mirrored
    else:
        digests = record.get("outputs_sha256") or record.get("output_sha256") or {}
        for relative, digest in digests.items():
            yield record_path.parent / relative, digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("--remote-outputs", default=None,
                        help="server outputs root (default: the mirror's REMOTE_OUTPUTS_ROOT)")
    args = parser.parse_args(argv)
    mirror = args.mirror.expanduser().resolve()
    remote = args.remote_outputs or (mirror / "REMOTE_OUTPUTS_ROOT").read_text().strip()
    records = sorted(p for name in (*PATH_RECORDS, *RELATIVE_RECORDS)
                     for p in (mirror / "outputs").rglob(name))
    records += sorted((mirror / "outputs").rglob("*.figure.json"))
    verified, absent, outside, mismatched = 0, 0, 0, []
    for record_path in records:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        for local, expected in listed(record_path, record, remote, mirror):
            if local is None:
                outside += 1
            elif not local.is_file():
                absent += 1
            elif sha256(local) != expected:
                mismatched.append(f"{local} (listed in {record_path})")
            else:
                verified += 1
    print(json.dumps({"mirror": str(mirror), "records": len(records), "verified": verified,
                      "listed_but_not_pulled": absent, "outside_outputs_root": outside,
                      "mismatched": mismatched}, indent=1))
    return 1 if mismatched or not records or not verified else 0


if __name__ == "__main__":
    sys.exit(main())
