# Quantum ESPRESSO PBE/r2SCAN timing inputs

This directory contains **16 independent `pw.x` static inputs**: PBE and r2SCAN
for each of eight fixed binary-oxide geometries. They are intended to estimate
the cost of obtaining energy and force labels with **Quantum ESPRESSO**, not to
reproduce the VASP/MatPES reference energies.

## Sample

All geometries come from the screened benchmark's **acquisition pool**. For each
specified system, stoichiometry and atom count, `prepare_inputs.py` chooses the
structure nearest the median volume per atom after requiring a periodic
minimum-distance/radius ratio of at least 0.8. Selection uses geometry and
provenance only. Exact source and structure IDs are recorded in `cases.json`.

| Case | Composition | Atoms | Purpose |
| --- | --- | ---: | --- |
| `01_mgo_2` | MgO | 2 | Small ionic oxide |
| `02_zno_2` | ZnO | 2 | Small closed-shell oxide with more valence electrons |
| `03_hfo2_3` | HfO2 | 3 | Heavy-element oxide |
| `04_sio2_6` | SiO2 | 6 | Covalent oxide, smaller cell |
| `05_al2o3_10` | Al2O3 | 10 | Intermediate cell |
| `06_tio2_12` | TiO2 | 12 | Transition-metal oxide |
| `07_sio2_18` | SiO2 | 18 | Same chemistry as case 04, larger cell |
| `08_zro2_36` | ZrO2 | 36 | Larger-cell extension |

The first six are a practical starting set; the last two broaden size coverage.
This is a purposeful timing sample, not a random sample of all 15 systems.

## Inputs and pseudopotentials

Both functionals use the same cell, wrapped fractional coordinates, k-point
mesh, scalar-relativistic PBE norm-conserving pseudopotentials, 50 Ry wavefunction
cutoff, 400 Ry density cutoff, smearing, and electronic convergence threshold.
The mesh is computed from reciprocal lattice lengths at 0.22 inverse angstrom,
matching the spacing used in the repository's proxy model. `tprnfor` is enabled;
the atoms and cells are fixed (`calculation = 'scf'`). The PBE and r2SCAN jobs use
separate scratch directories and do not share a starting wavefunction.

Pseudopotentials are pinned in `pseudopotentials.json` to the [PseudoDojo PBE
scalar-relativistic standard table](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard/).
`fetch_pseudos.py` downloads UPF files, checks SHA-256 and validates their
element, norm-conserving type, functional, and valence. The downloaded files are
ignored by Git. PseudoDojo's original metadata is preserved in
`pseudo_dojo_standard.djson`; its largest high-accuracy cutoff hint is 49 Ry.

Use a QE build that supports r2SCAN with norm-conserving ONCV potentials; the
QE 7.6 release documents this combination. A PBE-generated potential under
r2SCAN is an approximation, so **do not compare these absolute energies directly
with the VASP/MatPES labels**. If QE rejects `input_dft = 'R2SCAN'`, check that
the build provides the required exchange-correlation support before timing.

## Run

From the repository root:

```bash
python qe_timings/fetch_pseudos.py
python qe_timings/prepare_inputs.py
cd qe_timings
python run_cases.py --launcher "pw.x" --cores 1 --case 01_mgo_2
```

For a parallel run, use the same launcher and allocated cores for every job,
for example `--launcher "mpirun -np 8 pw.x" --cores 8`. Omit `--case` for all
eight. Add `--repeat 2` or more to measure run-to-run timing variation. The
runner alternates functional order by case/repeat, writes logs under `results/`,
and records wall time and allocated core-hours in `results/timings.csv`.
It refuses to reuse a scratch directory so a previous wavefunction cannot
silently influence a fresh timing. Failed or unconverged runs are recorded and
must be diagnosed before interpreting ratios.

Run first on one small case and check convergence, pseudopotential compatibility,
and whether the cutoffs and k-point meshes are appropriate for the intended
accuracy. Measure on the same hardware and core count. If the eventual labeling
workflow uses PBE to initialize r2SCAN, benchmark that **additional workflow**
separately; these inputs measure independent single points.

## Measured results

[RESULTS.md](RESULTS.md) summarizes the completed CUDA runs for all eight systems.
Compact energies, timings, and run metadata are versioned in
[results/summary.json](results/summary.json) and
[results/timings.csv](results/timings.csv). Full outputs, error logs, scratch
data, and downloaded pseudopotentials are excluded from version control.

## Sources

- [Quantum ESPRESSO `pw.x` input reference](https://www.quantum-espresso.org/Doc/INPUT_PW.html)
- [Quantum ESPRESSO 7.6 release notes](https://github.com/QEF/q-e/releases/tag/qe-7.6)
- [Quantum ESPRESSO pseudopotential guidance](https://www.quantum-espresso.org/pseudopotentials/)
- [PseudoDojo PBE standard table](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard/)
