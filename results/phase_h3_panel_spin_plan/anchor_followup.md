# H3 fixed-geometry anchor checks

## Initial image

All three SCFs completed on 28 November 2026. The logs and XML agree on convergence and contain 105 finite force components per branch. Atom order, cell and coordinates match the frozen A geometry. The neutral fixed-moment and free-moment runs took 7,506 and 7,899 seconds. The negative branch took 3,169 seconds. Raw inputs, XML, logs, timings and per-atom forces are kept in the local archive with SHA-256 checksums.

The free-moment neutral solution converged to 0.96 μB, compared with the constrained 1.00 μB. Its total energy is 0.64 meV lower. The force-component RMSE between them is 0.00057 eV/Å and the largest atomic force-vector difference is 0.00203 eV/Å. These measurements apply to A at the tested grid, cutoff and smearing.

The qualification reference stays at neutral total charge and 1 μB to match the QE-a convention. Formal vacancy bookkeeping allows an electron-filled negative branch. Its convergence at A establishes numerical feasibility for that calculation. The stable physical charge state depends on defect formation energies, the electron chemical potential and finite-size terms. [QE charge convention](https://www.quantum-espresso.org/Doc/INPUT_PW.html) · [Point-defect thermodynamics](https://doi.org/10.1103/RevModPhys.86.253)

## Baseline continuation

The local queue started on 28 November at **19:37:02 (UTC+08:00)**. It evaluates the image closest to half of the Li arc, then endpoint B. A is reused. The three anchors use the same neutral branch, PBE, verified UPFs, 60/480 Ry, a Γ-centered 3×2×3 grid and 0.10 eV Gaussian smearing. The queue uses the same verified QE binary with eight MPI ranks and two k-point pools, one job at a time.

The denser 4×3×4 grid and the separate 75/600 Ry series are staged for all three anchors. Their relative energies should be compared with the baseline relative to both endpoints. The qualification limits are 10 meV for relative energies and 0.020 eV/Å for the full-atom force-component RMSE and the moving-Li force-vector difference. Changes to spin character require review. The interior anchor was selected by arc position before labels and does not determine the saddle point.

## First denser-grid pair

On 29 November at **00:42 (UTC+08:00)**, the checksums of all six staged convergence inputs matched their manifest. Endpoint B has a closed, converged XML record, 35 three-component forces, the frozen geometry and a total magnetization of 1.00 μB. The original midpoint attempts exited during initialization. The 22:50 restart on 28 November continued in a held WSL session, and the queue waits for its successful completion receipt.

The continuation audits the three baseline results before starting the denser-grid A and midpoint jobs in sequence. A successful pair produces the change in the midpoint energy relative to A and both force comparisons. The paired numerical result and the spin diagnostics can then be reviewed before denser-grid B and the separate cutoff series. [Queue](../../src/queue_h3_panel_dense_pair.sh) · [Audit](../../src/audit_h3_panel_anchor_checks.py)

## 29 November denser-grid results and endpoint symmetry

Both 4×3×4 calculations finished. The wall times were 17,165 s at A and 16,832 s at the midpoint, or 2.287× and 2.237× their respective baseline timings. The midpoint minus A relative energy changed by **−10.04917 meV**. The absolute change exceeds the frozen limit by **0.04917 meV**. The full force-component RMSE values were 0.00206 and 0.00408 eV/Å. The migrating-Li force-vector differences were 0.00111 and 0.01336 eV/Å. Both force criteria passed. The combined gate remains failed.

The two frozen endpoints match under the fractional-coordinate transformation `(x, y, z) → (x, y−1/3, 1−z)` with a same-element atom permutation and periodic wrapping. The maximum positional residual is 9.06×10⁻⁹ Å. The reflection preserves the cell metric and the unshifted diagonal k grids. Transforming the independently computed A force vectors and permuting them to B gives a component RMSE of 2.65×10⁻⁵ eV/Å against the independent B calculation on 3×2×3. The force error at B's tracked migrating-Li site is 2.02×10⁻⁵ eV/Å. The mapped site corresponds to A atom 13 for B atom 2 with zero-based indices. The mapping applies to these frozen fixed geometries and scalar collinear settings.

The proposed continuation is a 5×4×4 confirmation at A and the midpoint with the cutoff held at 60/480 Ry. The proposed mesh comes from rounding reciprocal-vector-length-to-spacing ratios up at 0.18 Å⁻¹. Compare the 4×3×4 results to this grid using the existing 10 meV and 0.020 eV/Å criteria. For fixed-geometry numerical confirmation, a B estimate can be mapped from A under the verified symmetry and reported with that provenance. The later cutoff check can then change just the cutoff on the chosen grid. Endpoint relaxation and NEB are separate stages.

## 5×4×4 confirmation started

The local queue began on 29 November at **10:33:46 (UTC+08:00)**. The two input files were derived from the independently verified 4×3×4 inputs by replacing only the grid line. The 4×3×4 comparison has a pinned reference-summary checksum, and the same solver binary and pseudopotentials were verified before launch. The queue runs A and the midpoint in sequence with eight MPI ranks and two k-point pools. QE reports 42 actual k points, up from 26. It will write the relative-energy and force comparison against 4×3×4 after both complete. [Input preparation](../../src/prepare_h3_panel_k544.py) · [Execution](../../src/run_h3_panel_k544.sh)
