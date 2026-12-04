"""Post-freeze, analysis-only amendment of a frozen production run.

A frozen run (the *parent*) keeps its identity, its ``run_identity.json`` and every
completion record exactly as they were written.  An amendment is a reviewed JSON
record (``configs/amendments/<amendment_id>.json``) that declares:

* the parent run (run ID, frozen Git commit and tree);
* which completed stages are inherited unchanged, and from which stage on the graph
  re-executes under the amended code;
* every path that changed between the frozen commit and the executor commit, with
  its role and its Git blob (content) hash.

An amendment changes code.  The one non-code component it may also change is the
project environment (``project_environment_sha256``), and only when the record
declares it: the parent hash (equal to the stored one), the executor hash (equal to the
live one) and the executor's full ``name==version`` list, which must hash to the
executor value.  The estimate stage then verifies that every Study-1 statistics unit it
uses is identical to the units the parent environment computed, and fails otherwise.

The amended execution has its own identity (``amendment_execution_id``), derived from
the parent run ID, the canonical SHA-256 of the record, the executor Git commit and
tree, and the executor's full live scientific identity.  It never claims to be the
frozen code.  It uses the parent run directory only to resolve the declared inherited
artifacts; every completion record it writes uses ``AMENDED_COMPLETION_SCHEMA`` and
names both the parent run and the amendment execution.  Code written before this
module refuses that schema, so the frozen code can never mistake an amended record
for a frozen one.

Everything fails closed: a dirty worktree, a parent commit that is not an ancestor of
HEAD, a changed-path set or content that differs from the record, a role outside its
allowed paths, any differing non-code scientific identity component (the project
environment only when declared and matching both hashes), an inherited set
that is not closed under dependencies or that touches a re-executed stage, and an
inherited stage without its original completion record.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from e3sse.production.run_identity import canonical_sha256, file_sha256, run_id

AMENDMENT_SCHEMA = "e3sse.production.analysis-amendment"
AMENDMENT_BINDING_SCHEMA = "e3sse.production.amendment-binding"
AMENDMENT_EXECUTION_SCHEMA = "e3sse.production.amendment-execution-identity"
AMENDED_COMPLETION_SCHEMA = "e3sse.production.amended-stage-completion"
CLASSIFICATION = "post_freeze_implementation_amendment_analysis_only"
EXECUTION_ID_LENGTH = 20
AMENDMENTS_DIRECTORY = "amendments"

# The only scientific identity components an amendment may change.
CODE_IDENTITY_COMPONENTS = ("git_commit", "git_tree")
# Changeable only through a declared ``project_environment`` block.
ENVIRONMENT_COMPONENT = "project_environment_sha256"
ENVIRONMENT_FIELDS = ("parent_sha256", "executor_sha256", "executor_python",
                      "executor_distributions", "reason", "invariance_reference")
# Roles and the paths each may name.  Reducer code is the Study-1 table reducer only:
# estimators, inference, leakage contracts and partitions never qualify.
REDUCER_PATHS = frozenset({"src/e3sse/softening/study1_tables.py"})
ORCHESTRATION_PROVENANCE_PATHS = frozenset({
    "src/e3sse/production/amendment.py",
    "src/e3sse/production/orchestrator.py",
    "scripts/run_e3sse_production.py",
})
ROLES = ("analysis_reducer", "orchestration_provenance", "test", "documentation",
         "amendment_record")
REQUIRED_FIELDS = ("schema_version", "amendment_id", "classification", "parent_run",
                   "inherited_stages", "reexecuted_from", "changed_paths", "defect",
                   "change", "scientific_disclosure", "disclosure_check")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FINGERPRINT = re.compile(r"[0-9a-f]{16}")
_UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z")
_ID = re.compile(r"[a-z0-9][a-z0-9-]*")


class AmendmentError(ValueError):
    """The amendment cannot be applied; nothing is reused or written."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AmendmentError(message)


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _git(repository: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repository), *args], capture_output=True,
                          text=True, check=False)


# ===================================================================== record


def load_record(path: Path, repository: Path) -> tuple[dict[str, Any], str]:
    """The amendment record and its repository-relative path (it must be tracked)."""

    path = Path(path).resolve()
    try:
        relative = path.relative_to(Path(repository).resolve()).as_posix()
    except ValueError as exc:
        raise AmendmentError(f"amendment record {path} is outside the repository") from exc
    record = _load_json(path)
    _require(isinstance(record, dict) and record.get("schema_version") == AMENDMENT_SCHEMA,
             f"{relative}: not an {AMENDMENT_SCHEMA} record")
    missing = [key for key in REQUIRED_FIELDS if key not in record]
    _require(not missing, f"{relative}: missing fields {missing}")
    _require(record["classification"] == CLASSIFICATION,
             f"{relative}: classification must be {CLASSIFICATION!r}")
    _require(_ID.fullmatch(str(record["amendment_id"])) is not None,
             f"{relative}: amendment_id must be lower-case words joined by hyphens")
    _require(relative == f"configs/{AMENDMENTS_DIRECTORY}/{record['amendment_id']}.json",
             f"{relative}: the record must live at configs/{AMENDMENTS_DIRECTORY}/"
             f"{record['amendment_id']}.json")
    parent = record["parent_run"]
    _require(isinstance(parent, dict) and {"run_id", "git_commit", "git_tree"} <= set(parent),
             f"{relative}: parent_run needs run_id, git_commit and git_tree")
    _require(_SHA1.fullmatch(str(parent["git_commit"])) is not None
             and _SHA1.fullmatch(str(parent["git_tree"])) is not None,
             f"{relative}: parent git_commit and git_tree must be full 40-hex SHAs")
    for key in ("inherited_stages", "reexecuted_from"):
        _require(isinstance(record[key], list) and record[key]
                 and len(set(record[key])) == len(record[key]),
                 f"{relative}: {key} must be a non-empty list without duplicates")
    _require(isinstance(record["changed_paths"], dict) and record["changed_paths"],
             f"{relative}: changed_paths must be a non-empty object")
    _require(record["disclosure_check"] is None or record["disclosure_check"] in DISCLOSURE_CHECKS,
             f"{relative}: disclosure_check must be null or one of {sorted(DISCLOSURE_CHECKS)}")
    if record.get("project_environment") is not None:
        _check_environment_block(record["project_environment"], relative)
    return record, relative


def _check_environment_block(block: Any, relative: str) -> None:
    """A declared project-environment change is complete and self-consistent."""

    where = f"{relative}: project_environment"
    _require(isinstance(block, dict) and set(ENVIRONMENT_FIELDS) <= set(block),
             f"{where} needs {list(ENVIRONMENT_FIELDS)}")
    for key in ("parent_sha256", "executor_sha256"):
        _require(_SHA256.fullmatch(str(block[key])) is not None, f"{where}.{key} must be 64-hex")
    _require(block["parent_sha256"] != block["executor_sha256"],
             f"{where}: parent and executor hashes are equal; nothing to declare")
    names = block["executor_distributions"]
    _require(isinstance(names, list) and names and names == sorted(set(names))
             and all(isinstance(n, str) and n.count("==") == 1 for n in names),
             f"{where}.executor_distributions must be a sorted, unique list of name==version")
    _require(environment_sha256(block["executor_python"], names) == block["executor_sha256"],
             f"{where}: executor_python and executor_distributions do not hash to "
             "executor_sha256")
    _require(isinstance(block["reason"], str) and block["reason"].strip(),
             f"{where}.reason must say why the parent environment cannot be restored")
    reference = block["invariance_reference"]
    _require(isinstance(reference, dict)
             and _FINGERPRINT.fullmatch(str(reference.get("analysis_fingerprint_prefix"))) is not None
             and _UTC.fullmatch(str(reference.get("environment_changed_at_utc"))) is not None,
             f"{where}.invariance_reference needs analysis_fingerprint_prefix (16-hex) and "
             "environment_changed_at_utc (ISO-8601 UTC)")
    try:
        _utc_seconds(reference["environment_changed_at_utc"])
    except ValueError as exc:
        raise AmendmentError(f"{where}.invariance_reference.environment_changed_at_utc is not a "
                             f"valid time: {exc}") from exc


def environment_sha256(python: str, distributions: list[str]) -> str:
    """``run_identity.project_environment_sha256`` of a stated environment."""

    return canonical_sha256({"python": python, "distributions": sorted(set(distributions))})


def _role_allows(role: str, path: str, record_path: str) -> bool:
    if role == "analysis_reducer":
        return path in REDUCER_PATHS
    if role == "orchestration_provenance":
        return path in ORCHESTRATION_PROVENANCE_PATHS
    if role == "test":
        return path.startswith("tests/")
    if role == "documentation":
        return path.startswith("docs/") and path.endswith(".md")
    if role == "amendment_record":
        return path == record_path
    return False


def verify_code_change(repository: Path, record: Mapping[str, Any], record_path: str,
                       git: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Clean tree, ancestry, exact changed-path set, roles and content hashes."""

    parent = record["parent_run"]
    _require(not git["dirty"], "an amendment executes only from a clean worktree; dirty: "
             f"{git.get('dirty_paths', [])}")
    tree = _git(repository, "rev-parse", f"{parent['git_commit']}^{{tree}}")
    _require(tree.returncode == 0, f"parent commit {parent['git_commit']} is not in this clone")
    _require(tree.stdout.strip() == parent["git_tree"],
             f"parent commit {parent['git_commit']} has tree {tree.stdout.strip()}, "
             f"not the recorded {parent['git_tree']}")
    _require(git["commit"] != parent["git_commit"],
             "HEAD is the frozen commit itself; resume the parent run without an amendment")
    ancestry = _git(repository, "merge-base", "--is-ancestor", parent["git_commit"], git["commit"])
    _require(ancestry.returncode == 0,
             f"parent commit {parent['git_commit']} is not an ancestor of HEAD {git['commit']}")
    diff = _git(repository, "diff", "--name-only", "-z", "--no-renames", parent["git_commit"],
                git["commit"])
    _require(diff.returncode == 0, f"git diff failed: {diff.stderr.strip()}")
    changed = {name for name in diff.stdout.split("\0") if name}
    declared = record["changed_paths"]
    _require(changed == set(declared),
             f"changed paths differ from the amendment record: undeclared "
             f"{sorted(changed - set(declared))}, declared but unchanged "
             f"{sorted(set(declared) - changed)}")
    verified = {}
    for path, entry in sorted(declared.items()):
        role = entry.get("role") if isinstance(entry, dict) else None
        _require(role in ROLES and _role_allows(role, path, record_path),
                 f"{path}: role {role!r} is not permitted for this path")
        blob = _git(repository, "rev-parse", f"{git['commit']}:{path}")
        _require(blob.returncode == 0, f"{path} is deleted at HEAD; deletions are not amendments")
        actual = blob.stdout.strip()
        if role == "amendment_record":
            # A file cannot pin its own blob; the record SHA-256 enters the execution ID.
            _require(entry.get("git_blob") is None,
                     f"{path}: the amendment record's own git_blob must be null")
        else:
            _require(entry.get("git_blob") == actual,
                     f"{path}: content at HEAD (blob {actual}) differs from the recorded "
                     f"blob {entry.get('git_blob')}")
        verified[path] = {"role": role, "git_blob": actual}
    return verified


# ===================================================================== identity


def verify_parent_identity(stored: Mapping[str, Any], live: Mapping[str, Any],
                           record: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """The stored parent identity is the recorded one; every non-code component equals
    the live one, except a declared project environment whose parent and executor
    hashes match.  Returns (components equal to the parent, components amended)."""

    parent = record["parent_run"]
    identity = stored.get("scientific_identity")
    _require(isinstance(identity, dict) and stored.get("run_id") == parent["run_id"],
             f"parent run_identity.json does not record run {parent['run_id']}")
    _require(run_id(identity) == parent["run_id"],
             "parent run_identity.json does not hash to its run ID")
    _require((identity.get("git_commit"), identity.get("git_tree"))
             == (parent["git_commit"], parent["git_tree"]),
             "parent run was not executed at the recorded commit and tree")
    amended = list(CODE_IDENTITY_COMPONENTS)
    environment = record.get("project_environment")
    if environment is not None:
        _require(identity.get(ENVIRONMENT_COMPONENT) == environment["parent_sha256"],
                 f"declared parent project environment {environment['parent_sha256']} is not "
                 f"the parent run's {identity.get(ENVIRONMENT_COMPONENT)}")
        _require(live.get(ENVIRONMENT_COMPONENT) == environment["executor_sha256"],
                 f"live project environment {live.get(ENVIRONMENT_COMPONENT)} is not the "
                 f"declared executor environment {environment['executor_sha256']}")
        amended.append(ENVIRONMENT_COMPONENT)
    keys = sorted((set(identity) | set(live)) - set(amended))
    differing = [key for key in keys if identity.get(key) != live.get(key)]
    _require(not differing, "live scientific identity differs from the parent run outside "
             f"the amended components {amended}: {differing}; an amendment changes code "
             "only, plus a project environment it declares")
    return keys, amended


def verify_stage_partition(graph: Any, record: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """(inherited, re-executed): disjoint, dependency-closed, covering every stage."""

    stages = graph.stages
    inherited, roots = set(record["inherited_stages"]), set(record["reexecuted_from"])
    unknown = sorted((inherited | roots) - set(stages))
    _require(not unknown, f"amendment names unknown stages {unknown}")
    open_dependencies = sorted({f"{name} -> {dep}" for name in inherited
                                for dep in stages[name].depends_on if dep not in inherited})
    _require(not open_dependencies, "inherited stages are not closed under dependencies: "
             f"{open_dependencies}")
    reexecuted = set(roots)
    changed = True
    while changed:
        changed = False
        for name, stage in stages.items():
            if name not in reexecuted and reexecuted & set(stage.depends_on):
                reexecuted.add(name)
                changed = True
    overlap = sorted(inherited & reexecuted)
    _require(not overlap, f"stages both inherited and re-executed: {overlap}")
    uncovered = sorted(set(stages) - inherited - reexecuted)
    _require(not uncovered, f"stages neither inherited nor re-executed: {uncovered}")
    return sorted(inherited), sorted(reexecuted)


# ===================================================================== evidence


def defect_evidence(run_dir: Path, parent_run_id: str, stages: set[str]) -> list[dict[str, Any]]:
    """Parent invocations in which a re-executed stage failed (evidence, not identity).

    Kept out of the binding: a later invocation of the frozen code or another mount
    path would change it, and it decides nothing.  Snapshotted once per execution.
    """

    evidence = []
    for path in sorted((run_dir / "invocations").glob("*.json")):
        invocation = _load_json(path)
        if invocation.get("run_id") != parent_run_id:
            continue
        for result in invocation.get("results", []):
            if result.get("stage") not in stages or result.get("outcome") in (
                    "completed", "reused", "blocked_by_dependency"):
                continue
            entry = {"invocation": path.relative_to(run_dir).as_posix(),
                     "invocation_sha256": file_sha256(path), "stage": result["stage"],
                     "outcome": result["outcome"], "detail": result.get("detail")}
            match = re.search(r"\(log ([^()]+)\)$", str(result.get("detail", "")))
            log = Path(match.group(1)) if match else None
            if log is not None and log.is_file():
                try:
                    entry["log"] = log.relative_to(run_dir).as_posix()
                except ValueError:
                    entry["log"] = str(log)
                entry["log_sha256"] = file_sha256(log)
            evidence.append(entry)
    return evidence


# ===================================================================== amendment


@dataclass(frozen=True)
class Amendment:
    record: dict[str, Any]
    record_path: str
    parent_run_id: str
    execution_identity: dict[str, Any]
    execution_id: str
    binding: dict[str, Any]
    binding_sha256: str
    inherited: frozenset[str]
    reexecuted: frozenset[str]

    @property
    def amendment_id(self) -> str:
        return self.record["amendment_id"]

    def binding_path(self, run_dir: Path) -> Path:
        return run_dir / AMENDMENTS_DIRECTORY / f"{self.execution_id}.json"

    def evidence_path(self, run_dir: Path) -> Path:
        return run_dir / AMENDMENTS_DIRECTORY / f"{self.execution_id}-defect-evidence.json"

    def tag(self) -> dict[str, Any]:
        """What every amended completion record carries (parent and execution)."""

        identity = self.execution_identity
        return {"parent_run_id": self.parent_run_id,
                "parent_git_commit": self.record["parent_run"]["git_commit"],
                "amendment_id": self.amendment_id,
                "amendment_execution_id": self.execution_id,
                "amendment_record_sha256": identity["amendment_record_sha256"],
                "amendment_binding_sha256": self.binding_sha256,
                "executor_git_commit": identity["executor_git_commit"],
                "executor_git_tree": identity["executor_git_tree"]}

    def provenance(self, stage: str) -> str:
        return "inherited_frozen" if stage in self.inherited else "amended"


def prepare(repository: Path, record_file: Path, *, git: Mapping[str, Any],
            live_identity: Mapping[str, Any], graph: Any, run_root: Path) -> Amendment:
    """Validate everything an amendment needs before anything is read or written."""

    record, record_path = load_record(record_file, repository)
    changed = verify_code_change(repository, record, record_path, git)
    parent_run_id = record["parent_run"]["run_id"]
    run_dir = run_root / parent_run_id
    identity_path = run_dir / "run_identity.json"
    _require(identity_path.is_file(), f"parent run {run_dir} has no run_identity.json")
    compared, amended = verify_parent_identity(_load_json(identity_path), live_identity, record)
    inherited, reexecuted = verify_stage_partition(graph, record)
    originals = {}
    for name in inherited:
        path = run_dir / name / "stage_completion.json"
        _require(path.is_file(), f"inherited stage {name} lacks an original completion record "
                 "in the parent run; it would have to be recomputed, which an amendment refuses")
        originals[name] = file_sha256(path)
    execution_identity = {
        "schema_version": AMENDMENT_EXECUTION_SCHEMA,
        "parent_run_id": parent_run_id,
        "amendment_id": record["amendment_id"],
        "amendment_record_sha256": canonical_sha256(record),
        "executor_git_commit": git["commit"],
        "executor_git_tree": git["tree"],
        "executor_scientific_identity_sha256": canonical_sha256(dict(live_identity)),
    }
    execution_id = canonical_sha256(execution_identity)[:EXECUTION_ID_LENGTH]
    binding = {
        "schema_version": AMENDMENT_BINDING_SCHEMA,
        "classification": CLASSIFICATION,
        "amendment_execution_id": execution_id,
        "execution_identity": execution_identity,
        "executor_scientific_identity": dict(live_identity),
        "parent_run": {**record["parent_run"],
                       "run_identity_sha256": file_sha256(identity_path)},
        "identity_components_equal_to_parent": compared,
        "identity_components_amended": amended,
        "amendment_record_path": record_path,
        "amendment_record": record,
        "verified_changed_paths": changed,
        "inherited_stages": inherited,
        "inherited_completion_sha256": originals,
        "reexecuted_stages": reexecuted,
    }
    return Amendment(record=record, record_path=record_path, parent_run_id=parent_run_id,
                     execution_identity=execution_identity, execution_id=execution_id,
                     binding=binding, binding_sha256=canonical_sha256(binding),
                     inherited=frozenset(inherited), reexecuted=frozenset(reexecuted))


# ===================================================================== disclosure


def li_host_disclosure(analysis_dir: Path) -> dict[str, Any]:
    """Li-host pairs omitted from ``median_hop_s_li_minus_s_host``, from the saved tables.

    Mirrors ``study1_tables.model_summary``: a pair is formed when both the Li and the
    host rows of a primary target hop are ``estimated`` and both scales are defined;
    the f-block sensitivity uses the primary rows of f-block-free hops.  Fails closed
    unless every omission is an Eq. 17 zero denominator (``denominator_sxx == 0``),
    the omitted hops are identical for every model (the criterion uses DFT forces
    only), and every summary row reproduces its pair count and median gap from the
    estimates table.  Nothing is imputed.
    """

    import math
    import statistics

    from e3sse.softening.study1_analysis import F_BLOCK_SENSITIVITY

    manifest = _load_json(analysis_dir / "study1_analysis_manifest.json")
    _require(manifest.get("implementation_git_dirty") is False,
             f"{analysis_dir}: analysis was produced from a dirty worktree")

    def verified(relative: str) -> Path:
        path = analysis_dir / relative
        _require(manifest["outputs_sha256"].get(relative) == file_sha256(path),
                 f"{path} differs from its analysis manifest")
        return path

    tables = {}
    for name in ("study1_softening_estimates", "study1_model_summary"):
        with verified(f"derived/{name}.csv").open(encoding="utf-8", newline="") as handle:
            tables[name] = list(csv.DictReader(handle))
    common = _load_json(verified("frozen/study1_common_hop_population.json"))["populations"]
    # A hop whose Li and host rows are estimated has a supported all-atom estimate
    # (support is counted over all atoms), hence is a common hop; f-block-free common
    # hops are the persisted f-block population.
    f_block_free = set(common[F_BLOCK_SENSITIVITY]["hop_ids"])
    hops: dict[tuple[str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in tables["study1_softening_estimates"]:
        if row["kind"] == "target_hop" and row["estimator_kind"] == "primary":
            hops[row["model"], row["population"], row["target_hop_id"]][row["component_set"]] = row
    gaps: dict[tuple[str, str], list[float]] = defaultdict(list)
    omitted: dict[tuple[str, str], list[str]] = defaultdict(list)
    pairs = []
    for (model, source, hop), sets in sorted(hops.items()):
        li, host = sets.get("Li"), sets.get("host")
        if li is None or host is None or not li["status"] == host["status"] == "estimated":
            continue
        _require(hop in common[source]["hop_ids"],
                 f"{model}/{source}/{hop}: Li and host estimated but not a common hop")
        populations = [source] + ([F_BLOCK_SENSITIVITY] if source == "primary"
                                  and hop in f_block_free else [])
        undefined = [name for name, row in (("Li", li), ("host", host)) if row["s_hat"] == ""]
        if not undefined:
            for population in populations:
                gaps[model, population].append(float(li["s_hat"]) - float(host["s_hat"]))
            continue
        for name in undefined:
            denominator = float(sets[name]["denominator_sxx"])
            _require(denominator == 0.0, f"{model}/{source}/{hop}: {name} s_hat is undefined "
                     f"with denominator_sxx = {denominator}; not an Eq. 17 zero denominator")
        whole = sets.get("all", {})
        for population in populations:
            omitted[model, population].append(hop)
            pairs.append({"model": model, "population": population, "target_hop_id": hop,
                          "undefined_components": undefined,
                          "n_informative_components": {
                              n: int(sets[n]["n_informative_components"]) for n in undefined},
                          "all_atom_status": whole.get("status"),
                          "all_atom_s_hat_defined": bool(whole.get("s_hat"))})
    summary = tables["study1_model_summary"]
    models = sorted({row["model"] for row in summary})
    by_population = {}
    for population in sorted({row["population"] for row in summary}):
        sets = {model: sorted(omitted.get((model, population), [])) for model in models}
        _require(len({tuple(ids) for ids in sets.values()}) <= 1,
                 f"{population}: omitted hops differ between models {sets}; the zero-"
                 "denominator criterion is DFT-only and must be model-independent")
        by_population[population] = sets[models[0]] if models else []
    for row in summary:
        values = gaps.get((row["model"], row["population"]), [])
        _require(int(row["hops_with_s_li_and_s_host"]) == len(values),
                 f"{row['model']}/{row['population']}: summary reports "
                 f"{row['hops_with_s_li_and_s_host']} Li-host pairs, the estimates table "
                 f"forms {len(values)}")
        reported = row["median_hop_s_li_minus_s_host"]
        expected = statistics.median(values) if values else None
        _require((reported == "" and expected is None) or (
            reported != "" and expected is not None
            and math.isclose(float(reported), expected, rel_tol=1e-12, abs_tol=1e-15)),
            f"{row['model']}/{row['population']}: summary median gap {reported!r} differs "
            f"from the estimates table ({expected})")
    return {
        "classification": "post-freeze implementation amendment disclosure: Li-host pairs "
                          "omitted because a component scale is mathematically undefined",
        "criterion": "Eq. 17 denominator_sxx == 0 for the Li (or host) component of a "
                     "primary target hop; DFT forces only, identical for every model; "
                     "not a performance-based exclusion",
        "imputation": "none; the undefined scale stays empty and the pair is omitted",
        "analysis_fingerprint": manifest["analysis_fingerprint"],
        "analysis_manifest_sha256": file_sha256(analysis_dir / "study1_analysis_manifest.json"),
        "analysis_implementation_git_sha": manifest["implementation_git_sha"],
        "omitted_hop_ids_by_population": by_population,
        "omitted_li_host_pairs_per_model_by_population": {
            p: len(ids) for p, ids in by_population.items()},
        "omitted_li_host_pairs_total": len(pairs),
        "formed_li_host_pairs": {f"{m}/{p}": len(v) for (m, p), v in sorted(gaps.items())},
        "omitted_pairs": pairs,
        "models": models,
    }


DISCLOSURE_CHECKS = {"study1_li_host_undefined_scale": li_host_disclosure}


def _utc_seconds(stamp: str) -> float:
    from datetime import datetime

    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def environment_invariance(analysis_dir: Path, block: Mapping[str, Any], *,
                           parent_started: float) -> dict[str, Any]:
    """Every statistics unit the amended estimate uses equals the parent environment's.

    The reference is the analysis directory (a sibling of ``analysis_dir``) whose units
    were all written inside the parent environment's window: no earlier than the
    parent run's ``run_identity.json`` (``parent_started``, when the environment was
    bound; every parent invocation re-verified it) and before the declared environment
    change.  Both unit sets must
    have the same analysis inputs and shard IDs, each checkpoint must hash to its
    recorded ``result_sha256``, and every ``result_sha256`` must be equal.  A unit
    result holds the point estimate, the bootstrap interval and the status, so
    equality means the environment change altered none of them.  Unreadable or
    malformed artifacts fail as an ``AmendmentError``, never as a crash.
    """

    try:
        return _environment_invariance(analysis_dir, block, parent_started)
    except AmendmentError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise AmendmentError(f"environment invariance cannot be verified: "
                             f"{type(exc).__name__}: {exc}") from exc


def _environment_invariance(analysis_dir: Path, block: Mapping[str, Any],
                            parent_started: float) -> dict[str, Any]:
    from datetime import datetime, timezone

    reference = block["invariance_reference"]
    other = analysis_dir.parent / reference["analysis_fingerprint_prefix"]
    _require(other.is_dir() and other.resolve() != analysis_dir.resolve(),
             f"parent-environment reference analysis {other} is missing or is the analysis "
             "being checked")
    changed_at = _utc_seconds(reference["environment_changed_at_utc"])

    def units(root: Path, *, before: bool) -> dict[str, str]:
        found = {}
        for path in sorted((root / "units" / "shards").rglob("*.json")):
            shard = _load_json(path)
            _require(canonical_sha256(shard.get("result")) == shard.get("result_sha256"),
                     f"{path}: checkpoint does not hash to its result_sha256")
            if before:
                written = path.stat().st_mtime
                _require(written < changed_at,
                         f"{path} was written after the declared environment change "
                         f"{reference['environment_changed_at_utc']}")
                _require(written >= parent_started,
                         f"{path} was written before the parent run bound its environment")
            found[path.stem] = shard["result_sha256"]
        _require(found, f"{root}: no statistics units")
        return found

    def inputs(root: Path) -> Any:
        return _load_json(root / "units" / "run_identity.json")["scientific_identity"].get(
            "analysis_inputs_sha256")

    _require(inputs(other) == inputs(analysis_dir) and inputs(other) is not None,
             f"{other.name} and {analysis_dir.name} were computed from different analysis inputs")
    parent, amended = units(other, before=True), units(analysis_dir, before=False)
    _require(set(parent) == set(amended),
             f"unit sets differ: {len(set(parent) - set(amended))} only in {other.name}, "
             f"{len(set(amended) - set(parent))} only in {analysis_dir.name}")
    differing = sorted(unit for unit in parent if parent[unit] != amended[unit])
    _require(not differing, f"{len(differing)} of {len(parent)} statistics units differ from "
             f"the parent environment's, e.g. {differing[:3]}")
    return {
        "statement": "every Study-1 statistics unit (point estimate, bootstrap interval, "
                     "status) used by the amended estimate is identical to the unit computed "
                     "in the parent project environment",
        "parent_environment_analysis": other.name,
        "amended_analysis": analysis_dir.name,
        "parent_environment_window_utc": [
            datetime.fromtimestamp(parent_started, timezone.utc).isoformat().replace(
                "+00:00", "Z"), reference["environment_changed_at_utc"]],
        "units_compared": len(parent),
        "units_identical": len(parent) - len(differing),
        "analysis_inputs_sha256": inputs(analysis_dir),
        "parent_project_environment_sha256": block["parent_sha256"],
        "executor_project_environment_sha256": block["executor_sha256"],
    }
