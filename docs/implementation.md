# User guide

## Parameter file

`examples/coupled_diffusion/coupled_diffusion.prm` is the default parameter
file (Geometry-A, hexahedral meshes, Lagrange interpolation). The main
options:

| To change | Set |
|---|---|
| Mesh resolution | `Subdivisions master/slave` (coarse mesh) and `Global refinement master/slave`; cells per direction = subdivisions × 2^refinement |
| Non-matching meshes | different resolutions on master and slave, and an RBF radius > 0 |
| RBF support radius | `RBF radius` (absolute), or `RBF radius factor` r_f, giving r = r_f · h_avg with h_avg the average cell diameter of each subdomain |
| Polynomial degrees | `Master degree`, `Slave degree` |
| Geometry-B (curved interface) | `Type = hyper_shells`, `Shell refinement master/slave`, RBF radius > 0 |
| Tetrahedral mesh from file | `Mesh file master`, `Mesh file slave` (Gmsh, MSH 2.2) |
| Single-domain reference solve | `Run/Mode = monolithic` |
| Unpreconditioned GMRES | `Solver/Use Schur preconditioner = false` |
| Results as JSON | `Run/Results file = out.json` |
| Solution for ParaView | `Run/Output VTU prefix = <prefix>` |
| Boundary conditions | `Dirichlet ids`, `Neumann ids`, `Interface id` of each subdomain |

Boundary ids: 0/1 = −x/+x, 2/3 = −y/+y, 4/5 = −z/+z for the boxes; 0 = inner,
1 = outer surface for the shells.

The JSON results file holds the configuration, the DoF and cell counts, the
RBF radii, the GMRES iterations, the broken H¹ error and the wall time of
every phase (maximum over the ranks). The scripts in `reproduce/` read it.

## Verified results

Broken H¹ error of the example on Geometry-A with a conforming interface
(Lagrange), for meshes of n × n/2 × n/2 cells per subdomain:

| Cells | P1 | rate | P2 | rate |
|---|---|---|---|---|
| `4,2,2`    | 9.48113 |      | 0.989073  |      |
| `8,4,4`    | 4.27465 | 1.15 | 0.251874  | 1.97 |
| `16,8,8`   | 2.07294 | 1.04 | 0.0632763 | 1.99 |
| `32,16,16` | 1.02826 | 1.01 |           |      |

The single-domain solve on the same meshes gives the same errors. The results
do not depend on the number of MPI ranks.

## Implementation notes

- **Meshes.** Hexahedral meshes are distributed with
  `parallel::distributed::Triangulation` (p4est) and should be passed as a
  coarse mesh, refined after distribution. Tetrahedral meshes use
  `parallel::fullydistributed::Triangulation` and are read from file.
- **Interface transfer.** Lagrange interpolation for geometrically matching
  interfaces (`InterfaceDoFHandler`), RL-RBF interpolation otherwise
  (`InterfaceDoFHandlerRBF`); the interface mass matrix is inverted with
  Jacobi-preconditioned CG.
- **Solvers.** GMRES with right preconditioning and no restart on the
  interface problem (`InternodesSchurComplement`, `SchurPreconditioner`);
  CG with algebraic multigrid (Trilinos ML) for the subdomain solves.
- **New PDE models.** Derive from `SubProblemBase` and override
  `localBilinearForm()`, as `SubProblemDiffusionReaction` does.

## Performance notes

- **The RBF matrix Φ.** For large radii Φ is nearly dense and CG needs
  thousands of iterations per solve. By default Φ is factored once with
  ScaLAPACK when it is at least 1% dense; every later solve is a dense
  mat-vec. The environment variable `INTERNODES_PHI_SOLVER` = `auto`
  (default) | `scalapack` | `none` (CG) | `amg` (CG with AMG) overrides this;
  the paper's CPU-time figure compares `none`, `amg` and `scalapack`.
- **The RBF radius.** With r_f fixed the transfer error saturates under
  refinement; a support comparable to the interface size restores the
  optimal order (`reproduce/results/scalability/radius_study/`).
- **Strong scaling.** Iteration counts do not depend on the number of
  processes; the interface solve reaches a speed-up of 9–10 at 768
  processes on the large tests, and loses efficiency below about 25,000 DoFs
  per process.

All results use the default settings. Other experimental switches are
documented in the source; the results files record the default volume AMG
setting as `"volume_amg": "lifex"`, its former name.
