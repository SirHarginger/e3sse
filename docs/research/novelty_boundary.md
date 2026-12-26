# Novelty boundary

What prior work established, and what this work newly tests. No "first" claim is made
until the full-text verification below is complete. Every checkmark in the
manuscript's prior-work table must cite the paper's own text, not its abstract.

## Verification status of sources

| Source | Checked against | Status |
|---|---|---|
| Deng et al., npj Comput. Mater. 11, 9 (2025), doi 10.1038/s41524-024-01500-6 | full text (Ceder-group PDF) | verified for the claims below |
| Jin & Candès, weighted conformal selection, arXiv:2307.09291v2 (Biometrika 113(1) asaf066, 2026) | full text, arXiv v2 (Sections 2–3) | method verified; Biometrika version not yet compared |
| LiTraj, Dembitskiy et al., npj Comput. Mater. 11, 131 (2025) | repository code at commit c3ca5c2 (NEB notebooks, DFT driver) | code verified; paper text not re-read |
| Bheemaguli et al., arXiv:2512.03642 | abstract only | unverified beyond abstract |
| Schultz et al., npj Comput. Mater. (2025), doi 10.1038/s41524-025-01573-x | arXiv abstract and metadata | unverified beyond abstract |
| Wong & Yang, arXiv:2603.10159 (JCTC 2026) | abstract only | unverified beyond abstract |
| OMat24 (Barros-Luque et al. 2026), MatPES (Kaplan et al. 2025), Bai et al. JCIM 2025, Jin & Candès JMLR 2023, Li & Walsh (preprint) | not read in this pass | unverified |
| `E3-SSE_intro_literature-sent to the team.docx` | — | supporting source not locally available during this implementation pass; claims depending on it alone remain unconfirmed |
| Moerman et al., arXiv:2610.14392; Amirian et al. (FP-DeErr), arXiv:2609.05714; CrystalJev, arXiv:2610.06985 | relevant sections, 2026-12-25 | verified for the claims below |
| AuditMatML, arXiv:2612.20220 | read through a page summary, 2026-12-25 | partly verified |
| Warford et al., MLST 7, 035033 (2026) | abstract only | unverified beyond abstract |
| Hennhöfer & Preisach, arXiv:2603.23205; Guo et al., arXiv:2601.10938; Bheemaguli et al., arXiv:2512.03642 | keyword search of the full text, 2026-12-26: no barrier correction, no division by oxidation state | verified for these points |

## Established by prior work (not claimed)

- Systematic softening of uMLIP potential-energy surfaces. The softening scale is the fitted slope of ML vs DFT forces in a material (Deng et al.).
- A scalar energy correction `E_corr = c · MLIP`, fitted from one high-energy structure, and tested on forces of the same material's configurations (Deng et al.). Dividing a barrier by ŝ is this correction applied to barriers.
- uMLIP Li-migration benchmarks and the nebDFT2k/MPLiTrj data (LiTraj). Fine-tuning comparisons. Endpoint-only fine-tuning reintroduces softening (LiTraj; bears directly on the risk of the material-level scale estimated from endpoint frames).
- Mechanical similarity (classical). The barrier decomposition (s−1)ΔE_DFT + Δδ is algebra.
- ρ_F = |sin θ| = sqrt(1 − uncentred R²) of the zero-intercept parity fit (standard statistic).
- Feature-space kNN/KDE applicability domains (Schultz et al.). Latent-space atypicality as a failure signal in uMLIPs (Wong & Yang; Li & Walsh, to verify).
- Risk–coverage curves and AURC (Geifman et al.).
- Dividing nebDFT2k by the presence of Hubbard-U elements, with a 62-80 meV shift for MACE models (Moerman et al.).
- Power limits of conformal discovery under perfect separation, and all-or-nothing lists under shared-number pruning (Hennhöfer & Preisach, arXiv:2603.23205). Forecasting an empty shortlist from a pilot (AuditMatML).
- Conformal selection with FDR control in materials discovery, and failure of classifier weights under shift (CrystalJev; AuditMatML).
- Conformal selection and weighted conformalized selection under covariate shift (Jin & Candès). Conformal selection in drug discovery (Bai et al., to verify).

## Newly tested or contributed by this work (subject to results)

| Claim | Evidence required |
|---|---|
| Measured transfer of a leakage-free scalar correction to unseen Li hops across six frozen models (ρ_SRT on paired hops). "Leakage-free" describes the design, not a contribution | Paired raw vs SRT on identical hops; oracle gap; per-hop leakage audit |
| Pre-outcome diagnostics predict where the scalar correction can be trusted (correct-or-abstain) | ΔAURC vs the random abstention baseline with a cluster-bootstrap CI (P4 / H6), compared descriptively with the \|raw barrier\| baseline |
| Downstream label budget (K → barrier error) with common random numbers | K-curves with Monte Carlo and cluster uncertainty; endpoint frames, so not comparable to Deng's single high-energy structure |
| Reliability-gated, FDR-controlled selection for uMLIP Li-hop screening | Realised FDR ≤ α + 2 MC s.e. (retrospective); approximate FDR control (prospective) |
| Frozen prospective screen with a deployment-faithful ML-NEB predictor | Shortlist manifest frozen before literature lookup |
| Barrier errors follow the d-shell state of the host, not the presence of a transition metal | H1 on held-out hops (supported); exploratory comparison within V and Cr |
| One constant per potential transfers to an independent DFT-NEB data set | H3a-c (CHGNet supported; M3GNet-MP supported but borderline; M3GNet-MatPES inconclusive) |
| Application, not a new method: deterministic pruning empties a materials shortlist under strong shift even for a perfect predictor | Simulation `followup_pruning.json`; tendency noted by Jin & Candès, limits derived by Hennhöfer & Preisach |

## Explicitly not claimed

- No claim that Hubbard U or spin causes the error in mismatched hosts; this needs new DFT.
- No transport rescaling (Research Design contribution C1, transport part): Study 3 is deferred.
- No pre-registration: the active protocol is an internal, version-controlled freeze.
- No new conformal theory, applicability-domain method or MLIP architecture.
