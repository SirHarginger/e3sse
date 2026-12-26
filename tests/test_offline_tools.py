"""Laptop-side tools: the mirror verifier checks pulled files against production digests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]


def _verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_pulled_outputs", REPOSITORY / "scripts" / "offline" / "verify_pulled_outputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_mirror_verifier_counts_verified_absent_and_mismatched(tmp_path, capsys):
    remote = "/srv/x/outputs"
    mirror = tmp_path / "mirror"
    stage = mirror / "outputs" / "production" / "run" / "estimate"
    stage.mkdir(parents=True)
    (stage / "table.csv").write_text("a,b\n")
    (stage / "changed.csv").write_text("edited locally\n")
    (stage / "stage_completion.json").write_text(json.dumps({"outputs": {
        "table": {"path": f"{remote}/production/run/estimate/table.csv", "sha256": _sha("a,b\n")},
        "changed": {"path": f"{remote}/production/run/estimate/changed.csv",
                    "sha256": _sha("server\n")},
        "array": {"path": f"{remote}/production/run/estimate/x.npy", "sha256": "0" * 64},
        "elsewhere": {"path": "/home/model/weights.pt", "sha256": "1" * 64}}}))
    analysis = mirror / "outputs" / "study1" / "analysis" / "fp"
    (analysis / "derived").mkdir(parents=True)
    (analysis / "derived" / "summary.csv").write_text("s\n")
    (analysis / "study1_analysis_manifest.json").write_text(json.dumps(
        {"outputs_sha256": {"derived/summary.csv": _sha("s\n")}}))
    (mirror / "REMOTE_OUTPUTS_ROOT").write_text(remote + "\n")

    verifier = _verifier()
    assert verifier.main([str(mirror)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert (report["records"], report["verified"], report["listed_but_not_pulled"],
            report["outside_outputs_root"]) == (2, 2, 1, 1)
    assert len(report["mismatched"]) == 1 and "changed.csv" in report["mismatched"][0]

    (stage / "changed.csv").write_text("server\n")
    assert verifier.main([str(mirror)]) == 0


def test_mirror_verifier_checks_publication_figures_and_refuses_an_empty_verification(
        tmp_path, capsys):
    mirror = tmp_path / "mirror"
    figures = mirror / "outputs" / "production" / "run" / "publication" / "figures"
    figures.mkdir(parents=True)
    (figures / "fig.pdf").write_text("pdf")
    (figures / "fig.figure.json").write_text(json.dumps(
        {"output_sha256": {"fig.pdf": _sha("other")}}))
    (mirror / "REMOTE_OUTPUTS_ROOT").write_text("/srv/x/outputs\n")
    verifier = _verifier()
    assert verifier.main([str(mirror)]) == 1
    assert "fig.pdf" in json.loads(capsys.readouterr().out)["mismatched"][0]

    # A wrong remote root maps nothing: zero verified files is a failure, not a pass.
    stage = mirror / "outputs" / "production" / "run" / "estimate"
    stage.mkdir(parents=True)
    (figures / "fig.figure.json").unlink()
    (stage / "t.csv").write_text("t")
    (stage / "stage_completion.json").write_text(json.dumps({"outputs": {
        "t": {"path": "/srv/x/outputs/production/run/estimate/t.csv", "sha256": _sha("t")}}}))
    assert verifier.main([str(mirror), "--remote-outputs", "/mnt/elsewhere"]) == 1
    assert json.loads(capsys.readouterr().out)["verified"] == 0
    assert verifier.main([str(mirror)]) == 0
