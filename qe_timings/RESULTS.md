# Quantum ESPRESSO energies and timings

Measured 2026-12-02 on two NVIDIA RTX 5060 Ti GPUs (16 GB each). All 16 fixed-geometry energy and force calculations converged and completed successfully.

| Case | Atoms | Irreducible k-points | PBE energy (eV/cell) | r2SCAN energy (eV/cell) | PBE elapsed (s) | r2SCAN elapsed (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [01_mgo_2](inputs/01_mgo_2/pbe.in) | 2 | 606 | -2063.825607 | -2068.468645 | 31.30 | 87.89 |
| [02_zno_2](inputs/02_zno_2/pbe.in) | 2 | 666 | -6129.140161 | -6148.491013 | 43.49 | 128.90 |
| [03_hfo2_3](inputs/03_hfo2_3/pbe.in) | 3 | 362 | -2438.466879 | -2473.605824 | 28.87 | 70.44 |
| [04_sio2_6](inputs/04_sio2_6/pbe.in) | 6 | 246 | -2032.471438 | -2044.940259 | 58.10 | 142.77 |
| [05_al2o3_10](inputs/05_al2o3_10/pbe.in) | 10 | 20 | -2956.727394 | -2973.035292 | 7.24 | 15.42 |
| [06_tio2_12](inputs/06_tio2_12/pbe.in) | 12 | 172 | -10072.896260 | -10120.765053 | 136.57 | 597.83 |
| [07_sio2_18](inputs/07_sio2_18/pbe.in) | 18 | 36 | -6107.198592 | -6143.627262 | 48.29 | 114.98 |
| [08_zro2_36](inputs/08_zro2_36/pbe.in) | 36 | 24 | -27383.483714 | -27635.499971 | 193.18 | 403.30 |

Total measured runtime: **9.12 min PBE**, **26.03 min r2SCAN** (**35.14 min combined**).

Times are end-to-end wall times, including MPI startup and output, with one fresh-start run per functional and case. Compilation and failed setup attempts are excluded. MgO uses the successful Libxc-enabled runs reported earlier. Energies are per simulation cell, not per atom (1 Ry = 13.605693123 eV).

Quantum ESPRESSO 7.6, NVIDIA HPC SDK 26.3, CUDA 13.1, Libxc 7.1.2; two MPI ranks and two k-point pools, one OpenMP and one BLAS thread per rank. Both functionals use the supplied inputs unchanged apart from unique scratch paths: 50 Ry wavefunction cutoff, 400 Ry density cutoff, `conv_thr = 1e-8 Ry`, and PseudoDojo PBE norm-conserving pseudopotentials.

The r2SCAN calculations also use PBE-generated pseudopotentials. Absolute QE energies use different references from the VASP labels; see the [input notes](README.md#inputs-and-pseudopotentials).

Raw [timings CSV](results/timings.csv) includes the earlier setup attempts. The [successful-run summary](results/summary.json) records energies in Ry and eV, PWSCF CPU and wall times, iteration counts, input hashes, and local log paths. Full calculation logs, scratch data, and pseudopotential files are not versioned.

TiO₂ r2SCAN required 34 iterations versus 15 for PBE, contributing to its longer runtime.

Integrated-charge warnings persisted in the final SCF iteration for: 02_zno_2 pbe: +0.002172 e; 02_zno_2 r2scan: +0.001532 e. Inputs were retained as supplied; SCF convergence does not establish cutoff or k-mesh convergence.
