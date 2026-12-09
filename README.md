# Temporal Interference in a Layered Head Model: Exact Solution, FEniCSx Verification and Montage Search

Temporal interference (TI) stimulation drives two electrode pairs at slightly different kHz frequencies; where the two
fields overlap, the field amplitude is modulated at the difference frequency, which is what neurons respond to
(Grossman et al. 2017, Cell 169, 1029). How strong is that envelope at a deep target in a realistic layered head, how
much do the electrode montage and the tissue conductivities matter, and can a finite-element model be trusted to
compute it?

**Head.** Four concentric shells: brain to 80 mm, CSF to 82 mm, skull to 87 mm, scalp to 92 mm (illustrative adult
radii). Conductivity set A: brain 0.3746 S/m and skull (cortical bone) 0.0063 S/m from the IT'IS tissue database V4.1
(low-frequency values, change note of the V4.1 release); CSF 1.654 and scalp 0.465 S/m (Wagner et al. 2004, the
SimNIBS defaults). Set B: the SimNIBS defaults throughout (grey matter 0.275, skull 0.01 S/m). 36 round scalp
electrodes (6 deg half-angle, 9.6 mm radius) on the upper head, 1 mA per pair. Target: 36 mm from the centre,
44 mm below the brain surface.

## In short

| Question | Answer |
|---|---|
| Is the finite-element model right? | FEniCSx (P2, CG + AMG, interfaces meshed) vs the exact multi-shell solution: **0.1-1.0 %** error in the brain fields on the three committed meshes (0.28-1.76 million unknowns; the coarsest is at 1.0 %, and a re-mesh with another gmsh version gave up to 1.8 % on the coarsest mesh), and the target envelope within **0.3 %** (0.2177 vs 0.2183 V/m) on the finest. The error does not fall cleanly with the mesh, because the electrode edges are represented by facet-wise indicator functions. |
| Best montage for the deep target | Exhaustive search over all **176,715** two-pair montages (exact solution, 2.4 min): **0.218 V/m** envelope at the target with 1 mA per pair. The median montage gives 0.106 V/m, the 99th percentile 0.196 V/m. |
| Is TI focal at depth with two pairs? | **No.** The strongest montage puts 0.373 V/m in the outer cortex (99th percentile), 1.7 times the target value. Among montages within 80 % of the strongest, the most focal one reaches 0.206 V/m at the target with 0.290 V/m in the cortex (ratio 0.71). Two pairs cannot make a deep envelope maximum in a sphere; multi-electrode TI or more pairs would be needed. |
| How much do conductivities matter? | Switching from set A to set B changes the target envelope by **+45 %** (0.218 to 0.317 V/m) for the same montage, while the best montage stays the same. Uncertain conductivities move the dose far more than they move the optimal montage. |

![envelope maps](figures/envelope_maps.png)

*`scripts/figures.py`, exact solution, set A, 1 mA per pair: envelope amplitude in the brain on the plane y = 0
through the target (+), for the strongest montage and the most focal montage within 80 % of the strongest.*

## Methods

**Exact solution** (`src/tisim/analytic.py`). In each shell the potential is a Legendre series in the angle to the
electrode axis, sum (A r^n + B r^-(n+1)) P_n; continuity of potential and normal current at each interface and the
injected current density of a uniform circular electrode at the scalp fix the coefficients (one small linear
system per n, up to n = 500, radii scaled by the outer radius to avoid overflow). Fields for any electrode pair follow
by superposition; the envelope is the maximum over directions of the amplitude modulation (Grossman et al. 2017).

**Finite elements** (`src/tisim/fem.py`). gmsh OpenCASCADE fragments of concentric spheres, mesh refined towards the
shells, quadratic Lagrange elements, conductivity per tissue, electrode current density as a Neumann flux, pure
Neumann problem solved with the constant null space removed (PETSc CG with BoomerAMG).

**Montage search** (`scripts/run_ti.py`). Lead fields per electrode against a reference, every choice of two
disjoint pairs, envelope at the target, then cortex statistics (4,000 points in the outer 5 mm of brain) for the 300
strongest montages.

## Verification (`pytest tests`, 4 tests, and `results/summary.json`)

| Check | Result |
|---|---|
| Continuity of potential and normal current across every interface (exact solution) | below 1e-3 relative |
| Injected current density at the scalp: inside the cap / far outside | within 5 % of J0 / zero |
| Superposition: E(a->b) + E(b->c) = E(a->c) | 1e-10 |
| Envelope formula: parallel, equal and orthogonal fields, sign of the second field | exact limits |
| FEM vs exact, fields in the brain (400 points), three meshes | 0.08-1.0 % |
| FEM current conservation, best montage, coarsest mesh: injected / extracted current per pair on the meshed scalp (`fem_current_conservation`) | pair 1: 1.009 / 1.018 mA, pair 2: 1.040 / 1.015 mA; net imbalance -0.9 % and +2.5 % of 1 mA, removed by the null-space projection of the right-hand side before the solve |

## Limitations

* Spherical head: no gyri, anisotropy or realistic skull thickness; it isolates the physics and gives an exact
  reference, it is not a patient model.
* Quasi-static, purely resistive tissue; capacitive effects at kHz are neglected.
* Envelope magnitude is used as the exposure metric; whether it predicts neural response is an open research question.
* The electrode model is a uniform current density, not a full electrode-gel-skin contact model.

## Run

    micromamba create -n fx -f environment.yml   # conda-forge: DOLFINx 0.11, gmsh 4.15, Open MPI (versions used)
    micromamba activate fx
    python scripts/run_ti.py      # search (minutes) and FEM verification (about 15 min serial)
    python scripts/run_ti.py --currents   # only the FEM current-conservation check, added to summary.json (< 1 min)
    python scripts/figures.py
    pytest tests
