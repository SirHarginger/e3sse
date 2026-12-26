# Data acquisition

```bash
pip install -e ".[data]"
python scripts/fetch_data.py --dry-run --all
python scripts/fetch_data.py --all
PYTHONPATH=src python scripts/check_g0.py --config configs/local.json --resume
```

| Tier | Item | Size | Protocol role | Checksum |
|---|---|---|---|---|
| 1 | nebDFT2k | 65 MB | Ground-truth barriers, conformal units (Studies 2, 4) | SHA-256 recorded |
| 1 | BVEL13k | 10 MB | Prospective pool (Study 5) | SHA-256 recorded |
| 1 | nebBVSE122k | 191 MB | Rate-limiting hop prefilter (Study 5) | SHA-256 recorded |
| 1 | FPMD README / description / yaml | <1 MB | FPMD archive documentation | md5 verified |
| 2 | MPLiTrj_subsample | 492 MB | Pilot of *s* estimator | SHA-256 recorded |
| 2 | MPLiTrj | 3.8 GB (16 GB unzipped) | Leakage-free *s* (Studies 1–2) | SHA-256 recorded |
| 2 | MPLiTrj_raw | 6.9 GB (kept zipped) | Possible hop provenance | SHA-256 recorded |
| 3 | FPMD screening.aiida | 19.8 GiB | FPMD reference, PBE (Study 3) [6] | md5 verified |
| 3 | FPMD optimade.jsonl.gz | 7.9 GiB | Per-timestep structures | md5 verified |
| 4 | FPMD2026 README + structures + Li7NbO6 provenance | ~0.5 GiB | Follow-up screen documentation [34] | md5 verified |
| 4 | FPMD2026 trajectories.aiida | 15.9 GiB | Follow-up FPMD, PBEsol (optional Study 3 panel) [34] | md5 verified |
| 4 | OBELiX all/train/test CSV + 321 CIFs | <1 MB | Experimental sanity check [65] | md5 verified, commit-pinned |
| 4 | Liverpool Ionics Dataset | <1 MB | Experimental sanity check [64] | **manual download**, SHA-256 recorded |

**Disk:** about 70 GB free before starting (about 25 GB for tiers 1–2, already done, plus about 44 GiB for tiers 3–4).

**Liverpool Ionics Dataset (manual):** open https://pcwww.liv.ac.uk/~msd30/lmds/LiIonDatabase.html,
accept the terms of use, download the CSV into `data/manual/`, then run
`python scripts/fetch_data.py --only LiverpoolIonics`. The script copies it into `data/raw/` and records it in the manifest.

**Layout:** `data/downloads/` (transient zips), `data/raw/` (read-only), `data/manual/` (hand-downloaded
originals), `data/manifest.json` (URL, md5, SHA-256, UTC time, status for every item).

Gate G0 writes canonical JSON, per-dataset resume checkpoints and a full input
manifest (`inputs.json`) below `outputs/g0/<run-id>/`. Each dataset is judged
against its scientific role: every identifier dimension and capability records a
`requirement` (required / optional / not_applicable) and an `availability`
(source_provided / derived / unavailable). Status is `pass`, `partial` (a required
capability is genuinely unresolved) or `fail` (absent or unreadable data).
Energies, forces and stresses are read from ASE `atoms.calc.results`. nebDFT2k
hops are paired exactly as `<edge_id>_init.xyz` / `<edge_id>_relaxed.xyz`.
MPLiTrj splits are derived from the source filename and frame IDs are derived
as `<source-file>:<index>`. `data/downloads/MPLiTrj_raw.zip` is inspected
read-only to test, on a bounded sample, whether flattened frames map back to hops.
`same_hop_exclusion_supported` stays false until a full frame-to-hop provenance
index exists. Large diagnostics keep exact counts with bounded examples. The audit
never invents identifiers or values.

FPMD AiiDA queries run in a separate pinned Python 3.12 environment. The
inventory command opens modern archives through AiiDA's read-only
`core.sqlite_zip` backend; an incompatible legacy archive is migrated only to
a derived copy below configured scratch. Gate G0 validates the inventory
schema, self-digest, Git/code and dependency-lock identity, policy, exact
archive set and full source-archive SHA-256 values before accepting any
structure, trajectory, temperature, diffusion, MSD or provenance capability.
Legacy and 2026-family results remain separate: 2026 extension failures are
reported, while the gate is based on the configured required legacy PBE archive
and their demonstrated scientific capabilities.

**Licences and citations:** LiTraj (Dembitskiy et al., npj Comput. Mater. 2025; structures from Materials
Project, CC BY 4.0); FPMD archives CC BY 4.0 (Kahle et al., EES 2020, doi:10.24435/materialscloud:vg-ya;
Thakur et al., EES 2026, doi:10.24435/materialscloud:xm-46); OBELiX (Therrien et al., Digital Discovery 2026;
MIT-licensed repository; most CIFs carry deliberately added noise); Liverpool Ionics Dataset
(Hargreaves et al., npj Comput. Mater. 2023; use under the terms accepted on download).
