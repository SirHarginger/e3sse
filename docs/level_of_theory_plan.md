# Plan: do spin polarisation and Hubbard U cause the larger errors in mismatched hosts?

Fixed on 2026-12-27, before any barrier with spin polarisation or U was computed. Not publicly preregistered.

## Known when the plan was written
- The published nebDFT2k barriers and the predictions of all six potentials, and so the present error of every hop below.
- A pilot on hop `mp-774631_2_4_0_0_0`: non-spin-polarised energies of images 1 and 4, and one image with spin and U, used only for timing. This hop is excluded.

## Question
The errors of the accurate potentials are larger in mismatched hosts. If the level of theory of the reference is the cause, a DFT barrier on the *same images* must move towards the prediction when spin polarisation and U are added. If the potentials are at fault, it does not.

## Hops
Relaxed images of nebDFT2k, at most 63 atoms, published barrier below 3 eV, pilot hop excluded. One hop per chemical system: the one whose `edge_id` has the smallest SHA-256 hash. No error enters the choice.
- Test group: all 14 mismatched systems that qualify.
- Control group: all 3 matched systems that qualify and contain one of the eight metals (formal d0). U is applied there too, but should change little.

## Calculations
Quantum ESPRESSO, single points on every image, no relaxation. PBE, Gamma point, Gaussian smearing of 0.1 eV (as in the reference calculations), SSSP 1.3.0 efficiency pseudopotentials with their recommended cutoffs, at least 50 Ry.
- `nm`: no spin polarisation, no U (level of the reference).
- `spu`: spin polarisation, ferromagnetic start with 5 Bohr magnetons on each of the eight metals, Materials Project U values (Co 3.32, Cr 3.7, Fe 5.3, Mn 3.9, Mo 4.38, Ni 6.2, V 3.25, W 6.2 eV) on orthogonalised atomic orbitals.
- `sp`: spin polarisation without U. Secondary, run last, to separate the two effects.

Energies are extrapolated to zero smearing. A barrier is the maximum minus the minimum image energy, as in the paper. A calculation that does not converge is repeated once with a smaller mixing parameter; if it fails again, the hop is dropped for that setting and reported.

## Tests
Error means |prediction - DFT barrier| at fixed geometry. The primary potential is SevenNet-OMat; MACE-MP-0 and SevenNet-0 are secondary.
- **Check:** `nm` reproduces the published barrier within 0.05 eV. Hops that fail are reported, and the primary test is repeated without them.
- **Primary:** in the test group the error against `spu` is smaller than against `nm` (paired one-sided Wilcoxon signed-rank test, p <= 0.05). The median paired reduction is given with a 95% bootstrap interval over systems.
- **Secondary:** the shift `spu` - `nm` against the gap prediction - `nm` (Spearman correlation); the median |shift| in the control group; the same tests with `sp`.

## Known weaknesses
- With U, a cell can settle in different electronic states along a path. The total and absolute magnetisation of every image is reported, and the primary test is repeated without hops in which the total magnetisation differs by more than 1 Bohr magneton between images.
- U acts on different projectors in Quantum ESPRESSO and in VASP, so the same U value is not exactly the same correction.
- Geometries come from the non-spin-polarised calculation. The test isolates the electronic effect on a fixed path and does not give relaxed barriers.
- Small cells only; the hops do not represent all mismatched hosts.

## Reporting
The result is reported whatever it is. If the primary test fails, the paper says that the level of theory was not confirmed as the cause.
