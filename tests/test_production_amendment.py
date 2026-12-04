"""Post-freeze analysis-only amendment: synthetic orchestration in a throwaway Git repo.

A parent run completes the heavy stages and crashes in the estimate reducer at a
"frozen" commit; an amending commit then resumes it with an amendment record.  No
model, no outcome and no real data are involved.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from production_fixtures import adapters, make_layout, stage

from e3sse.production import amendment as am
from e3sse.production import orchestrator
from e3sse.production.orchestrator import (
    BLOCKED_MISSING_EVIDENCE,
    COMPLETED,
    COMPLETION_SCHEMA,
    INFRASTRUCTURE_FAILURE,
    REUSED,
    StageAdapter,
    StageResult,
    StaleStageError,
    dry_run_plan,
    execute,
    load_context,
    output_record,
)

INHERITED = ["runtime_audit", "resource_profile", "preflight", "freeze", "weight_slice_ml_neb"]
REDUCER = "src/e3sse/softening/study1_tables.py"
RECORD = "configs/amendments/synthetic-reducer-fix.json"


class CountingAdapter(StageAdapter):
    """A stage child that writes one result per execution; counts every execution."""

    def __init__(self, calls: list[str], fail: bool = False) -> None:
        self.calls, self.fail = calls, fail

    def run(self, ctx, stage):
        self.calls.append(stage.name)
        target = ctx.stage_dir(stage.name) / f"result-{len(self.calls)}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        code = ("import json, sys; open(sys.argv[1], 'x').write(json.dumps({'ok': 1}));"
                + (" print(\"TypeError: unsupported operand type(s) for -: 'NoneType' and "
                   "'float'\"); sys.exit(1)" if self.fail else ""))
        command = [sys.executable, "-c", code, str(target)]
        ctx.run_command(stage.name, command, ctx.child_environment(None, 1))
        return StageResult(stage.name, COMPLETED, "synthetic", commands=[command],
                           outputs={"result": output_record(target)})


@pytest.fixture
def fake_freeze(monkeypatch):
    def binding(ctx):
        path = ctx.stage_dir("freeze") / orchestrator.FREEZE_BINDING_FILE
        if not path.is_file():
            raise orchestrator.StageBlocked(BLOCKED_MISSING_EVIDENCE, "no materialized freeze")
        return json.loads(path.read_text())

    monkeypatch.setattr(orchestrator, "freeze_binding", binding)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _stages() -> list[dict]:
    return [
        stage("runtime_audit", adapter="counting"),
        stage("resource_profile", adapter="counting"),
        stage("preflight", ["runtime_audit", "resource_profile"], adapter="counting"),
        stage("freeze", ["preflight"], adapter="fake_freeze"),
        stage("weight_slice_ml_neb", ["freeze"], adapter="counting"),
        stage("estimate", ["freeze"], adapter="estimate_like",
              outcome_access=["mplitrj_published_train_dft_forces_energies"]),
        stage("pilot", ["estimate"], adapter="counting"),
    ]


def _record(parent: dict, changed: dict, **overrides) -> dict:
    record = {
        "schema_version": am.AMENDMENT_SCHEMA, "amendment_id": "synthetic-reducer-fix",
        "classification": am.CLASSIFICATION, "parent_run": parent,
        "inherited_stages": INHERITED, "reexecuted_from": ["estimate"],
        "changed_paths": changed, "defect": "synthetic", "change": "synthetic",
        "scientific_disclosure": "synthetic", "disclosure_check": None,
    }
    record.update(overrides)
    return record


class Universe:
    """Parent run at a frozen commit, then an amending commit with its record."""

    def __init__(self, root: Path, *, parent_fails: tuple[str, ...] = ("estimate",)) -> None:
        self.repo = root / "repo"
        self.repo.mkdir(parents=True)
        _git(self.repo, "init", "-q", "-b", "main")
        _git(self.repo, "config", "user.email", "test@example.invalid")
        _git(self.repo, "config", "user.name", "test")
        self.parent_commit = _commit(self.repo, {REDUCER: "frozen reducer\n",
                                                 "tests/test_x.py": "x = 1\n"}, "frozen")
        self.config = make_layout(root / "layout", stages=_stages())
        self.calls: list[str] = []
        self.parent_adapters = adapters(counting=CountingAdapter(self.calls),
                                        estimate_like=CountingAdapter(self.calls, fail=True))
        if "weight_slice_ml_neb" in parent_fails:
            # Same adapter name, failing implementation: the stage graph is unchanged.
            self.parent_adapters["counting"] = _FailFor(self.calls, "weight_slice_ml_neb")
        self.amended_adapters = adapters(counting=CountingAdapter(self.calls),
                                         estimate_like=CountingAdapter(self.calls))
        ctx = self.context(self.parent_adapters)
        self.parent_results = execute(ctx, "all", self.parent_adapters)
        self.parent_run_id, self.run_dir = ctx.run_id, ctx.run_dir
        self.parent = {"run_id": ctx.run_id, "git_commit": self.parent_commit,
                       "git_tree": _git(self.repo, "rev-parse", "HEAD^{tree}")}
        self.parent_calls = list(self.calls)

    def context(self, table, *, amendment: Path | None = None, resume=False):
        return load_context(self.repo, self.config, adapters=table, resume=resume,
                            amendment_path=amendment)

    def blob(self, name: str) -> str:
        return _git(self.repo, "hash-object", name)

    def amend(self, files: dict[str, str] | None = None, **overrides) -> Path:
        files = {REDUCER: "fixed reducer\n", "tests/test_x.py": "x = 2\n",
                 **(files or {})}
        for name, text in files.items():
            (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / name).write_text(text)
        roles = {REDUCER: "analysis_reducer"}
        changed = {name: {"role": roles.get(name, "test"), "git_blob": self.blob(name)}
                   for name in files}
        changed[RECORD] = {"role": "amendment_record", "git_blob": None}
        record = _record(self.parent, changed, **overrides)
        _commit(self.repo, {RECORD: json.dumps(record, indent=2)}, "amend")
        return self.repo / RECORD

    def snapshot(self) -> dict[str, bytes]:
        names = [*(f"{s}/stage_completion.json" for s in INHERITED), "run_identity.json"]
        return {n: (self.run_dir / n).read_bytes() for n in names
                if (self.run_dir / n).is_file()}


class _FailFor(CountingAdapter):
    def __init__(self, calls, failing):
        super().__init__(calls)
        self.failing = failing

    def run(self, ctx, stage):
        self.fail = stage.name == self.failing
        return super().run(ctx, stage)


def _outcomes(results):
    return {r.stage: r.outcome for r in results}


def test_amendment_reuses_frozen_heavy_stages_and_records_a_distinct_execution(
        tmp_path, fake_freeze, monkeypatch):
    # The dry run's preflight checks hash real repository scripts; not under test here.
    monkeypatch.setattr(orchestrator, "collect_preflight", lambda ctx, rehash_datasets: [])
    u = Universe(tmp_path)
    assert _outcomes(u.parent_results)["estimate"] == INFRASTRUCTURE_FAILURE
    before = u.snapshot()
    record = u.amend()

    ctx = u.context(u.amended_adapters, amendment=record, resume=True)
    assert ctx.amendment.parent_run_id == u.parent_run_id
    assert ctx.run_id == ctx.amendment.execution_id != u.parent_run_id
    assert ctx.run_dir == u.run_dir
    assert ctx.scientific_identity["git_commit"] == _git(u.repo, "rev-parse", "HEAD")

    plan = dry_run_plan(ctx, "all", u.amended_adapters)
    provenance = {s["name"]: (s["provenance"], s["state"]) for s in plan["stages"]}
    assert provenance == {**{n: ("inherited_frozen", "complete") for n in INHERITED},
                          "estimate": ("pending_amended", "pending"),
                          "pilot": ("pending_amended", "pending")}
    assert plan["amendment"]["defect_evidence"][0]["stage"] == "estimate"
    assert not u.snapshot().keys() - before.keys() and u.snapshot() == before  # dry run wrote nothing
    assert not ctx.amendment.binding_path(u.run_dir).exists()
    assert not (u.run_dir / am.AMENDMENTS_DIRECTORY).exists()

    results = execute(ctx, "all", u.amended_adapters)
    outcomes = _outcomes(results)
    assert all(outcomes[name] == REUSED for name in INHERITED)
    assert outcomes["estimate"] == outcomes["pilot"] == COMPLETED
    # No heavy (inherited) stage ran again: only estimate and pilot executed.
    assert u.calls[len(u.parent_calls):] == ["estimate", "pilot"]
    assert u.snapshot() == before  # parent identity and original records byte-identical

    estimate = json.loads((u.run_dir / "estimate" / "stage_completion.json").read_text())
    assert estimate["schema_version"] == am.AMENDED_COMPLETION_SCHEMA
    assert "run_id" not in estimate
    assert estimate["parent_run_id"] == u.parent_run_id
    assert estimate["amendment_execution_id"] == ctx.run_id
    tag = estimate["amendment"]
    assert tag["parent_git_commit"] == u.parent_commit
    assert tag["executor_git_commit"] == _git(u.repo, "rev-parse", "HEAD") != u.parent_commit
    assert estimate["dependency_provenance"] == {"freeze": "inherited_frozen"}
    pilot = json.loads((u.run_dir / "pilot" / "stage_completion.json").read_text())
    assert pilot["dependency_provenance"] == {"estimate": "amended"}

    binding = json.loads(ctx.amendment.binding_path(u.run_dir).read_text())
    assert binding["amendment_execution_id"] == ctx.run_id
    assert binding["identity_components_amended"] == ["git_commit", "git_tree"]
    assert binding["executor_scientific_identity"]["git_commit"] != u.parent_commit
    assert set(binding["verified_changed_paths"]) == {REDUCER, "tests/test_x.py", RECORD}
    assert "defect_evidence" not in binding
    evidence = json.loads(ctx.amendment.evidence_path(u.run_dir).read_text())
    (failure,) = evidence["failed_reexecuted_stages_in_parent_invocations"]
    assert failure["stage"] == "estimate"  # blocked_by_dependency (pilot) is not a defect
    assert "TypeError" in (u.run_dir / failure["log"]).read_text()
    invocations = [json.loads(p.read_text()) for p in (u.run_dir / "invocations").glob("*.json")]
    assert sorted(str(i["amendment"] and i["amendment"]["amendment_execution_id"])
                  for i in invocations) == sorted(["None", ctx.run_id])

    # Resume under the same amendment reuses everything, amended stages included.
    again = execute(u.context(u.amended_adapters, amendment=record, resume=True), "all",
                    u.amended_adapters)
    assert set(_outcomes(again).values()) == {REUSED}
    assert u.calls[len(u.parent_calls):] == ["estimate", "pilot"]


def test_frozen_code_path_refuses_amended_records(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = u.amend()
    execute(u.context(u.amended_adapters, amendment=record, resume=True), "all",
            u.amended_adapters)
    # Without the amendment, HEAD has its own (new, empty) run: nothing is inherited.
    assert u.context(u.amended_adapters).run_id not in (u.parent_run_id,)
    # Back at the frozen commit, the parent run must not adopt amended records.
    _git(u.repo, "checkout", "-q", u.parent_commit)
    ctx = u.context(u.parent_adapters, resume=True)
    assert ctx.run_id == u.parent_run_id
    with pytest.raises(StaleStageError, match="written by amendment execution"):
        execute(ctx, "estimate", u.parent_adapters)


def test_undeclared_or_altered_code_is_refused(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = u.amend()
    _commit(u.repo, {"src/e3sse/production/runners/pilot.py": "changed\n"}, "sneak")
    with pytest.raises(am.AmendmentError, match="undeclared .*runners/pilot.py"):
        u.context(u.amended_adapters, amendment=record, resume=True)

    u2 = Universe(tmp_path / "second")
    record = u2.amend()
    _commit(u2.repo, {REDUCER: "reducer edited after review\n"}, "same path, new content")
    with pytest.raises(am.AmendmentError, match="differs from the recorded blob"):
        u2.context(u2.amended_adapters, amendment=record, resume=True)


def test_role_outside_its_paths_is_refused(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    files = {"src/e3sse/softening/study1_analysis.py": "estimator change\n"}
    record = u.amend(files)
    data = json.loads(record.read_text())
    assert data["changed_paths"]["src/e3sse/softening/study1_analysis.py"]["role"] == "test"
    with pytest.raises(am.AmendmentError, match="study1_analysis.py: role 'test' is not permitted"):
        u.context(u.amended_adapters, amendment=record, resume=True)


def test_parent_must_be_an_ancestor_and_tree_must_match(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    _git(u.repo, "checkout", "-q", "-b", "side")
    side = _commit(u.repo, {"tests/test_x.py": "side\n"}, "side")
    _git(u.repo, "checkout", "-q", "main")
    record = u.amend(parent_run={**u.parent, "git_commit": side,
                                 "git_tree": _git(u.repo, "rev-parse", f"{side}^{{tree}}")})
    with pytest.raises(am.AmendmentError, match="not an ancestor of HEAD"):
        u.context(u.amended_adapters, amendment=record, resume=True)

    u2 = Universe(tmp_path / "second")
    record = u2.amend(parent_run={**u2.parent, "git_tree": "0" * 40})
    with pytest.raises(am.AmendmentError, match="not the recorded"):
        u2.context(u2.amended_adapters, amendment=record, resume=True)


def test_non_code_identity_drift_is_refused(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = u.amend()
    registry = u.config.parent / "figure_registry.json"
    os.chmod(registry, 0o644)
    registry.write_text(registry.read_text() + "\n")
    with pytest.raises(am.AmendmentError, match="outside the amended components "
                                                r".*: \['bound_file_sha256'\]"):
        u.context(u.amended_adapters, amendment=record, resume=True)


def test_dirty_worktree_is_refused(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = u.amend()
    (u.repo / "untracked.txt").write_text("x")
    with pytest.raises(am.AmendmentError, match="clean worktree"):
        u.context(u.amended_adapters, amendment=record, resume=True)


def test_inherited_stage_without_original_record_is_refused_not_recomputed(
        tmp_path, fake_freeze):
    u = Universe(tmp_path, parent_fails=("estimate", "weight_slice_ml_neb"))
    assert _outcomes(u.parent_results)["weight_slice_ml_neb"] == INFRASTRUCTURE_FAILURE
    record = u.amend()
    with pytest.raises(am.AmendmentError, match="weight_slice_ml_neb lacks an original"):
        u.context(u.amended_adapters, amendment=record, resume=True)


def test_stage_partition_must_be_closed_and_complete(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = u.amend(inherited_stages=["runtime_audit", "freeze", "weight_slice_ml_neb"])
    with pytest.raises(am.AmendmentError, match="not closed under dependencies"):
        u.context(u.amended_adapters, amendment=record, resume=True)

    u2 = Universe(tmp_path / "second")
    record = u2.amend(inherited_stages=[*INHERITED, "estimate"])
    with pytest.raises(am.AmendmentError, match=r"both inherited and re-executed: \['estimate'\]"):
        u2.context(u2.amended_adapters, amendment=record, resume=True)


def test_frozen_record_of_a_reexecuted_stage_is_refused(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = u.amend(inherited_stages=INHERITED[:4],
                     reexecuted_from=["weight_slice_ml_neb", "estimate"])
    ctx = u.context(u.amended_adapters, amendment=record, resume=True)
    with pytest.raises(StaleStageError, match="completed by the frozen run, but amendment"):
        execute(ctx, "all", u.amended_adapters)


def test_original_completion_schema_is_unchanged_for_plain_runs(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = json.loads((u.run_dir / "freeze" / "stage_completion.json").read_text())
    assert record["schema_version"] == COMPLETION_SCHEMA
    assert record["run_id"] == u.parent_run_id and "amendment" not in record


# ------------------------------------------------------------------ disclosure

F_BLOCK = "primary_f_block_excluded"


def _analysis(tmp_path: Path, rows: list[dict], summary: list[dict], dirty=False,
              f_free=("h1", "h2")) -> Path:
    from e3sse.softening import study1_tables as st

    out = tmp_path / "analysis"
    st.write_csv(out / "derived" / "study1_softening_estimates.csv", rows, st.ESTIMATE_COLUMNS)
    st.write_csv(out / "derived" / "study1_model_summary.csv", summary,
                 ("model", "population", "hops_with_s_li_and_s_host",
                  "median_hop_s_li_minus_s_host"))
    common = {"primary": ["h1", "h2", "h3"], F_BLOCK: list(f_free), "tm_hubbard_u_secondary": []}
    (out / "frozen").mkdir()
    (out / "frozen" / "study1_common_hop_population.json").write_text(json.dumps(
        {"populations": {p: {"hop_ids": ids} for p, ids in common.items()}}))
    names = ("derived/study1_softening_estimates.csv", "derived/study1_model_summary.csv",
             "frozen/study1_common_hop_population.json")
    (out / "study1_analysis_manifest.json").write_text(json.dumps({
        "analysis_fingerprint": "f" * 64, "implementation_git_sha": "a" * 40,
        "implementation_git_dirty": dirty,
        "outputs_sha256": {n: am.file_sha256(out / n) for n in names}}))
    return out


def _rows(model, hop, li_s, li_sxx, host_s=0.9):
    base = {"model": model, "population": "primary", "kind": "target_hop",
            "estimator_kind": "primary", "target_hop_id": hop, "status": "estimated",
            "n_informative_components": 3}
    return [{**base, "component_set": "all", "s_hat": 0.8, "denominator_sxx": 3.0},
            {**base, "component_set": "Li", "s_hat": li_s, "denominator_sxx": li_sxx,
             "n_informative_components": 0 if li_s is None else 3},
            {**base, "component_set": "host", "s_hat": host_s, "denominator_sxx": 2.0}]


def _summary(primary=(2, (0.7 - 0.9 + 0.6 - 0.9) / 2), f_block=(1, 0.7 - 0.9)):
    return [{"model": m, "population": p, "hops_with_s_li_and_s_host": n,
             "median_hop_s_li_minus_s_host": median}
            for m in ("a", "b") for p, (n, median) in (("primary", primary), (F_BLOCK, f_block))]


def test_li_host_disclosure_counts_dft_only_omissions_and_fails_closed(tmp_path):
    rows = [r for m in ("a", "b") for r in
            _rows(m, "h1", None, 0.0) + _rows(m, "h2", 0.7, 1.0) + _rows(m, "h3", 0.6, 1.0)]
    report = am.li_host_disclosure(_analysis(tmp_path, rows, _summary()))
    # h1 is f-block-free, so its omission also touches the f-block sensitivity row.
    assert report["omitted_hop_ids_by_population"] == {"primary": ["h1"], F_BLOCK: ["h1"]}
    assert report["omitted_li_host_pairs_per_model_by_population"] == {"primary": 1, F_BLOCK: 1}
    assert report["omitted_li_host_pairs_total"] == 4  # one hop x two models x two rows
    assert report["formed_li_host_pairs"] == {"a/primary": 2, f"a/{F_BLOCK}": 1,
                                              "b/primary": 2, f"b/{F_BLOCK}": 1}
    assert report["omitted_pairs"][0]["undefined_components"] == ["Li"]
    assert report["omitted_pairs"][0]["all_atom_s_hat_defined"] is True
    assert report["imputation"].startswith("none")

    # Model-dependent omission cannot be a DFT-only criterion.
    uneven = [r for r in rows if not (r["model"] == "b" and r["target_hop_id"] == "h1")] + \
        _rows("b", "h1", 0.5, 1.0)
    with pytest.raises(am.AmendmentError, match="differ between models|summary reports"):
        am.li_host_disclosure(_analysis(tmp_path / "u", uneven, _summary()))
    # An undefined scale with a nonzero denominator is not this amendment's criterion.
    odd = [{**r, "denominator_sxx": 1e-9} if r["target_hop_id"] == "h1"
           and r["component_set"] == "Li" else r for r in rows]
    with pytest.raises(am.AmendmentError, match="not an Eq. 17 zero denominator"):
        am.li_host_disclosure(_analysis(tmp_path / "o", odd, _summary()))
    # Every summary row, the f-block row included, must agree with the estimates table.
    with pytest.raises(am.AmendmentError, match=f"a/{F_BLOCK}: summary reports 2"):
        am.li_host_disclosure(_analysis(tmp_path / "f", rows, _summary(f_block=(2, -0.2))))
    with pytest.raises(am.AmendmentError, match="summary median gap"):
        am.li_host_disclosure(_analysis(tmp_path / "m", rows, _summary(primary=(2, 0.1))))
    with pytest.raises(am.AmendmentError, match="dirty worktree"):
        am.li_host_disclosure(_analysis(tmp_path / "d", rows, _summary(), dirty=True))


def test_checked_in_amendment_record_matches_the_checked_in_stage_graph():
    from production_fixtures import REPOSITORY

    from e3sse.production.stage_graph import build_stage_graph

    path = REPOSITORY / "configs" / "amendments" / "study1-li-host-gap-undefined-scale.json"
    record, relative = am.load_record(path, REPOSITORY)
    config = json.loads((REPOSITORY / "configs" / "production_execution.json").read_text())
    graph = build_stage_graph(config["stages"], known_adapters=orchestrator.DEFAULT_ADAPTERS)
    inherited, reexecuted = am.verify_stage_partition(graph, record)
    assert "weight_slice_ml_neb" in inherited and "development_ml_neb" in inherited
    assert {"estimate", "pilot", "transfer", "publication"} <= set(reexecuted)
    assert record["disclosure_check"] in am.DISCLOSURE_CHECKS
    for name, entry in record["changed_paths"].items():
        assert am._role_allows(entry["role"], name, relative), name


def test_binding_is_stable_after_another_parent_invocation(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = u.amend()
    execute(u.context(u.amended_adapters, amendment=record, resume=True), "estimate",
            u.amended_adapters)
    # The frozen code is invoked again on its run (here: refused at estimate) and leaves
    # one more parent invocation; the amendment execution must still resume.
    _git(u.repo, "checkout", "-q", u.parent_commit)
    with pytest.raises(StaleStageError):
        execute(u.context(u.parent_adapters, resume=True), "estimate", u.parent_adapters)
    _git(u.repo, "checkout", "-q", "main")
    results = execute(u.context(u.amended_adapters, amendment=record, resume=True), "all",
                      u.amended_adapters)
    assert _outcomes(results)["estimate"] == REUSED


def test_inherited_output_tampered_after_loading_is_refused(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = u.amend()
    ctx = u.context(u.amended_adapters, amendment=record, resume=True)
    (output,) = (u.run_dir / "weight_slice_ml_neb").glob("result-*.json")
    os.chmod(output, 0o644)
    output.write_text('{"ok": 2}')
    with pytest.raises(StaleStageError, match="changed"):
        execute(ctx, "all", u.amended_adapters)
    assert not ctx.amendment.binding_path(u.run_dir).exists()  # nothing bound


def test_second_amendment_execution_cannot_adopt_the_first(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    first = u.context(u.amended_adapters, amendment=u.amend(), resume=True)
    execute(first, "all", u.amended_adapters)
    second = u.amend({REDUCER: "fixed again\n"})
    ctx = u.context(u.amended_adapters, amendment=second, resume=True)
    assert ctx.run_id != first.run_id and ctx.amendment.parent_run_id == u.parent_run_id
    with pytest.raises(StaleStageError, match="belongs to another amendment execution"):
        execute(ctx, "all", u.amended_adapters)


def test_unknown_disclosure_check_is_refused_at_load(tmp_path, fake_freeze):
    u = Universe(tmp_path)
    record = u.amend(disclosure_check="not_a_check")
    with pytest.raises(am.AmendmentError, match="disclosure_check must be null or one of"):
        u.context(u.amended_adapters, amendment=record, resume=True)


# ------------------------------------------------------------ declared environment


def _environment(u: Universe, live: str | None = None, **overrides) -> dict:
    stored = json.loads((u.run_dir / "run_identity.json").read_text())
    names = ["e3sse==0.1.0", "numpy==9.9.9"]
    block = {"parent_sha256": stored["scientific_identity"]["project_environment_sha256"],
             "executor_sha256": am.environment_sha256("3.99.0", names),
             "executor_python": "3.99.0", "executor_distributions": names,
             "reason": "synthetic rebuild",
             "invariance_reference": {"analysis_fingerprint_prefix": "a" * 16,
                                      "environment_changed_at_utc": "2026-11-30T09:36:23Z"}}
    block.update(overrides)
    return block


def _live_environment(monkeypatch, value: str) -> None:
    monkeypatch.setattr(orchestrator, "project_environment_sha256", lambda: value)


def test_declared_project_environment_change_is_bound_and_others_still_fail_closed(
        tmp_path, fake_freeze, monkeypatch):
    u = Universe(tmp_path)
    before = u.snapshot()
    block = _environment(u)
    _live_environment(monkeypatch, block["executor_sha256"])
    # Undeclared: the environment is a non-code component and is refused.
    with pytest.raises(am.AmendmentError, match=r": \['project_environment_sha256'\]"):
        u.context(u.amended_adapters, amendment=u.amend(), resume=True)

    record = u.amend(project_environment=block)
    ctx = u.context(u.amended_adapters, amendment=record, resume=True)
    results = execute(ctx, "all", u.amended_adapters)
    assert all(_outcomes(results)[name] == REUSED for name in INHERITED)
    assert u.calls[len(u.parent_calls):] == ["estimate", "pilot"]
    assert u.snapshot() == before
    binding = json.loads(ctx.amendment.binding_path(u.run_dir).read_text())
    assert binding["identity_components_amended"] == [
        "git_commit", "git_tree", "project_environment_sha256"]
    assert "project_environment_sha256" not in binding["identity_components_equal_to_parent"]
    assert binding["amendment_record"]["project_environment"] == block
    assert binding["executor_scientific_identity"]["project_environment_sha256"] == \
        block["executor_sha256"]

    # Declared environment, but another non-code component drifts: still refused.
    registry = u.config.parent / "figure_registry.json"
    os.chmod(registry, 0o644)
    registry.write_text(registry.read_text() + "\n")
    with pytest.raises(am.AmendmentError, match=r": \['bound_file_sha256'\]"):
        u.context(u.amended_adapters, amendment=record, resume=True)


def test_declared_environment_must_match_parent_live_and_its_own_list(
        tmp_path, fake_freeze, monkeypatch):
    u = Universe(tmp_path)
    block = _environment(u)
    _live_environment(monkeypatch, block["executor_sha256"])
    record = u.amend(project_environment={**block, "parent_sha256": "0" * 64})
    with pytest.raises(am.AmendmentError, match="is not the parent run's"):
        u.context(u.amended_adapters, amendment=record, resume=True)

    _live_environment(monkeypatch, "f" * 64)
    record = u.amend(project_environment=block)
    with pytest.raises(am.AmendmentError, match="is not the declared executor environment"):
        u.context(u.amended_adapters, amendment=record, resume=True)

    _live_environment(monkeypatch, block["executor_sha256"])
    lying = {**block, "executor_distributions": ["e3sse==0.1.0", "numpy==1.0.0"]}
    with pytest.raises(am.AmendmentError, match="do not hash to executor_sha256"):
        u.context(u.amended_adapters, amendment=u.amend(project_environment=lying),
                  resume=True)
    with pytest.raises(am.AmendmentError, match="invariance_reference needs"):
        u.context(u.amended_adapters, resume=True, amendment=u.amend(
            project_environment={**block, "invariance_reference": {}}))


def _units(root: Path, results: dict[str, dict], *, inputs="inputs", mtime=None) -> Path:
    from e3sse.production.run_identity import canonical_sha256

    units = root / "units"
    (units / "shards").mkdir(parents=True, exist_ok=True)
    for shard_id, result in results.items():
        # The real layout: shards/<first two hex characters of the content hash>/<id>.json
        path = units / "shards" / shard_id.rsplit("-", 1)[1][:2] / f"{shard_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"result": result, "result_sha256": canonical_sha256(result)}))
        if mtime is not None:
            os.utime(path, (mtime, mtime))
    (units / "run_identity.json").write_text(json.dumps(
        {"scientific_identity": {"analysis_inputs_sha256": inputs}}))
    return root


UNITS = {"study1.estimate-0a1f": {"s_hat": 0.8, "ci": [0.7, 0.9]},
         "study1.estimate-b2c3": {"s_hat": None, "status": "estimated"}}


def _invariance_block(prefix="b" * 16, changed="2026-11-30T09:36:23Z") -> dict:
    return {"parent_sha256": "1" * 64, "executor_sha256": "2" * 64,
            "invariance_reference": {"analysis_fingerprint_prefix": prefix,
                                     "environment_changed_at_utc": changed}}


def test_environment_invariance_requires_identical_units_from_the_parent_window(tmp_path):
    from datetime import datetime

    changed = datetime.fromisoformat("2026-11-30T09:36:23+00:00").timestamp()
    started = changed - 86400
    block = _invariance_block()

    def case(name, parent=UNITS, amended=UNITS, *, mtime=changed - 60, inputs="inputs"):
        root = tmp_path / name / "analysis"
        _units(root / ("b" * 16), parent, mtime=mtime)
        return _units(root / ("c" * 16), amended, inputs=inputs)

    def check(analysis, block=block):
        return am.environment_invariance(analysis, block, parent_started=started)

    found = check(case("ok"))
    assert (found["units_compared"], found["units_identical"]) == (2, 2)
    assert found["parent_environment_analysis"] == "b" * 16
    assert found["parent_environment_window_utc"] == ["2026-11-29T09:36:23Z",
                                                      "2026-11-30T09:36:23Z"]
    with pytest.raises(am.AmendmentError, match="1 of 2 statistics units differ"):
        check(case("diff", amended={**UNITS, "study1.estimate-0a1f": {
            "s_hat": 0.8000000001, "ci": [0.7, 0.9]}}))
    with pytest.raises(am.AmendmentError, match="unit sets differ"):
        check(case("set", amended={"study1.estimate-0a1f": UNITS["study1.estimate-0a1f"]}))
    with pytest.raises(am.AmendmentError, match="written after the declared environment change"):
        check(case("late", mtime=changed + 60))
    with pytest.raises(am.AmendmentError, match="before the parent run bound its environment"):
        check(case("early", mtime=started - 60))
    with pytest.raises(am.AmendmentError, match="different analysis inputs"):
        check(case("inputs", inputs="other"))
    with pytest.raises(am.AmendmentError, match="no statistics units"):
        check(case("empty", parent={}, amended={}))
    for side in ("b", "c"):  # a tampered checkpoint on either side
        tampered = case(f"tamper-{side}")
        shard = next((tampered.parent / (side * 16) / "units" / "shards").rglob("*.json"))
        data = json.loads(shard.read_text())
        data["result"]["s_hat"] = 0.9
        shard.write_text(json.dumps(data))
        if side == "b":
            os.utime(shard, (changed - 60, changed - 60))
        with pytest.raises(am.AmendmentError, match="does not hash to its result_sha256"):
            check(tampered)
    broken = case("broken")
    next((broken / "units" / "shards").rglob("*.json")).write_text("{not json")
    with pytest.raises(am.AmendmentError, match="cannot be verified: JSONDecodeError"):
        check(broken)
    with pytest.raises(am.AmendmentError, match="missing or is the analysis being checked"):
        check(case("self"), _invariance_block(prefix="c" * 16))
    with pytest.raises(am.AmendmentError, match="missing or is the analysis being checked"):
        check(case("absent"), _invariance_block(prefix="d" * 16))


def test_invalid_environment_change_time_and_undeclared_difference_are_refused_at_load(
        tmp_path, fake_freeze, monkeypatch):
    u = Universe(tmp_path)
    block = _environment(u)
    _live_environment(monkeypatch, block["executor_sha256"])
    bad = {**block, "invariance_reference": {"analysis_fingerprint_prefix": "a" * 16,
                                             "environment_changed_at_utc": "2026-02-30T00:00:00Z"}}
    with pytest.raises(am.AmendmentError, match="is not a valid time"):
        u.context(u.amended_adapters, amendment=u.amend(project_environment=bad), resume=True)
    # A declared change while the live environment still equals the parent's is refused.
    _live_environment(monkeypatch, block["parent_sha256"])
    with pytest.raises(am.AmendmentError, match="is not the declared executor environment"):
        u.context(u.amended_adapters, amendment=u.amend(project_environment=block), resume=True)


def test_estimate_disclosure_publishes_environment_invariance_or_blocks(
        tmp_path, fake_freeze, monkeypatch):
    u = Universe(tmp_path)
    block = _environment(u, invariance_reference={
        "analysis_fingerprint_prefix": "b" * 16,
        "environment_changed_at_utc": "2099-01-01T00:00:00Z"})
    _live_environment(monkeypatch, block["executor_sha256"])
    ctx = u.context(u.amended_adapters, amendment=u.amend(project_environment=block),
                    resume=True)
    execute(ctx, "estimate", u.amended_adapters)  # binds the amendment
    stage = ctx.graph.stages["estimate"]
    root = tmp_path / "outputs" / "analysis"
    _units(root / ("b" * 16), UNITS)  # written now: after the parent bound, before 2099
    analysis = _units(root / ("c" * 16), UNITS)
    path = orchestrator.amendment_disclosure(ctx, stage, analysis)
    published = json.loads(path.read_text())
    assert path.name == f"amendment_disclosure-{ctx.run_id}.json"
    assert published["project_environment_invariance"]["units_identical"] == 2
    assert published["amendment_execution_id"] == ctx.run_id
    assert published["parent_run_id"] == u.parent_run_id
    assert "omitted_li_host_pairs_total" not in published  # disclosure_check is null

    other = _units(tmp_path / "other" / "analysis" / ("c" * 16), {
        **UNITS, "study1.estimate-0a1f": {"s_hat": 0.81}})
    _units(other.parent / ("b" * 16), UNITS)
    with pytest.raises(orchestrator.StageBlocked) as blocked:
        orchestrator.amendment_disclosure(ctx, stage, other)
    assert blocked.value.outcome == orchestrator.VALIDATION_FAILURE
    assert "statistics units differ" in str(blocked.value)
