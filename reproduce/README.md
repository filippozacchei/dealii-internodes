# Reproducing the paper's results

This folder holds the configurations of the paper's tests, the results of
the runs behind every figure, and the scripts that draw the figures.

## Redrawing the figures (minutes, no simulation)

```bash
cd reproduce
pip install -r requirements.txt               # numpy, matplotlib
python accuracy.py plot --tag galileo100      # figures/accuracy/
python scalability.py plot --tag galileo100   # figures/scalability/galileo100/
python radius_study.py                        # figures/radius_study/
```

| Figure | File(s) | Script | Results (`results/`) |
|---|---|---|---|
| Convergence, INTERNODES vs single domain (p = 1, 2) | `P1_convergence`, `P2_convergence` | `accuracy.py` | `accuracy/galileo100/` |
| Lagrange vs RBF, p₁ = p₂ = 1, r_f = 1 | `P1P1_slave_convergence_Lagrange_vs_RBF` | `accuracy.py` | `accuracy/galileo100/` |
| Lagrange vs RBF, p₁ = 2, p₂ = 3, r_f = 1, 2, 5, 10 | `P2P3_convergence_Lagrange_vs_RBF` | `accuracy.py` | `accuracy/galileo100/` |
| CPU time of the RBF interpolation vs radius | `RBF_radius_vs_time_hslave`, `..._gray` | `accuracy.py` | `accuracy/galileo100-phi-*/` |
| GMRES iterations with and without preconditioner | `GMRES_iterations_precond_vs_unprecond` | `accuracy.py` | `accuracy/galileo100/` |
| Hexahedral–tetrahedral couplings | `P1P2_slave_convergence`, `P1P1_P2P2_slave_convergence` | `accuracy.py` | `accuracy/local-gmsh/` |
| Strong scalability, Tests 1–5 | `<test>_scalability`, `<test>_total` | `scalability.py` | `scalability/galileo100/` |
| RBF radius study (not in the paper) | `RBF_radius_study` | `radius_study.py` | `scalability/radius_study/` |

Most results files record the commit of the code that produced it
(`git_version`), a commit of the development history, which is archived and
available on request; `scalability.py` refuses to mix commits within a test.
This release reproduces the committed accuracy results: rerun locally with
the same number of MPI ranks, the errors agree to 10⁻⁹ relative and the
iteration counts are the same, apart from GMRES on the two coarsest P2
meshes, where rounding at the stopping tolerance gives 1 or 2 iterations
depending on the machine.

## Test setup

**Accuracy tests (Geometry-A).** Two cubes of side 2, (−2,0)×(−1,1)²
(master) and (0,2)×(−1,1)² (slave), each one coarse cell refined k times
(h = 2/2^k); exact solution u = e^(x+y+z); GMRES relative tolerance 10⁻⁸.

- Conforming tests: k = 0, …, 6 on both sides.
- Non-conforming tests: master level k = 2, …, 6, slave level k − 1; the x
  axis is the master mesh size h₁ = 1/2, …, 1/32.
- RBF radius r = r_f · h_avg, h_avg the average cell diameter of each
  subdomain.
- GMRES study: p₁ = 2, p₂ = 3, Lagrange.
- CPU-time bars: P2/P3 RBF runs at k = 6, wall time of the RBF
  interpolations and normal-derivative evaluations, with Φ solved by CG, by CG with AMG, and by a one-time
  ScaLAPACK factorization.
- Hexahedral–tetrahedral tests: the tetrahedral side is an unstructured Gmsh
  mesh (`meshes/`, written by `gmsh_meshes.py`), not nested with the
  hexahedral one; `hyb_hexmaster_*` has the hexahedral master (k = 2, …, 6),
  `hyb_tetmaster_*` the tetrahedral master (k = 2, …, 5); r_f = 1 for p = 1,
  r_f = 5 for p = 2. Run on a laptop (4 MPI ranks).

**Scalability tests (Table 1).** 48 to 768 MPI processes on CINECA
Galileo100, 5 repeats per point (median, with the interquartile range as
error bars).

| File | Test | Geometry | p₁ | p₂ | Interpolation | r_f |
|---|---|---|---|---|---|---|
| `test1.prm` | 1 | A (boxes) | 1 | 1 | Lagrange | – |
| `test2.prm` | 2 | A (boxes) | 1 | 1 | RL-RBF | 1 |
| `test3.prm` | 3 | A (boxes) | 2 | 4 | RL-RBF | 1 |
| `test4.prm` | 4 | B (shells) | 1 | 1 | RL-RBF | 1 |
| `test5.prm` | 5 | B (shells) | 2 | 2 | RL-RBF | 50 |

In every test the master is one refinement level finer than the slave.

## Rerunning the simulations

The scripts run `../build/examples/coupled_diffusion/coupled_diffusion`
(build it first, see the top-level README; `--exe` to use another one) with
`mpirun` (`INTERNODES_LAUNCHER="srun -n {np}"` to change it):

```bash
python accuracy.py all --np 4 --max-level 4       # accuracy tests up to k = 4, about an hour
python accuracy.py run --np 48 --max-level 6      # the paper's levels, on a workstation
python accuracy.py run --tag local-gmsh --figures hybrid --max-level 6 --np 4
python scalability.py run --tests 1,2 --cores 1,2,4 --levels-down 4   # pipeline check only
```

Results go to `results/*/local/` (`plot` without `--tag` reads them).
Interrupted runs restart where they stopped. The paper's scalability runs
need an HPC system: see [CLUSTER_SETUP.md](CLUSTER_SETUP.md).
