# dealii-internodes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25633319.svg)](https://doi.org/10.5281/zenodo.25633319)

A parallel [deal.II](https://www.dealii.org/) implementation of the
**INTERNODES** method for coupling PDEs across non-conforming subdomain
interfaces (non-matching meshes, different polynomial degrees, and
geometrically non-conforming interfaces). Interface data are transferred by
Lagrange interpolation or by rescaled localized radial-basis-function
(RL-RBF) interpolation, and the coupled problem is solved by preconditioned
GMRES on a matrix-free Schur complement.

This is the code of the paper

> F. Zacchei, A. Dall'Olio, M. Bucelli, P. C. Africa, P. Gervasio.
> *A Parallel Implementation of the INTERNODES Method for Non-Conforming
> Interface Coupling: Accuracy and Scalability Analysis.* Submitted, 2026.

All the paper's numerical results were produced with this code.

![Overview of the library's components](docs/architecture.png)

## Requirements

- CMake ≥ 3.13, a C++17 compiler and MPI
- deal.II ≥ 9.5 (tested with 9.7.0 and 9.8.0), configured with MPI,
  Trilinos and p4est
- ScaLAPACK (optional; large RBF radii are much faster with it)

With a threaded BLAS, run with one thread per MPI rank
(`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`).

The simplest way to get such a deal.II is
[candi](https://github.com/dealii/candi):

```bash
git clone https://github.com/dealii/candi.git && cd candi
./candi.sh --packages="p4est trilinos scalapack dealii"
```

## Build

```bash
mkdir build && cd build
cmake -DDEAL_II_DIR=/path/to/dealii ..
make -j4
```

## Quick start

`examples/coupled_diffusion` solves the paper's test problem
−Δu + u = f with exact solution u = e^(x+y+z) on (−2,2)×(−1,1)², split at
x = 0 into two subdomains:

```bash
cd build/examples/coupled_diffusion
mpirun -np 2 ./coupled_diffusion coupled_diffusion.prm
```

It runs in about a second and prints

```
GMRES converged in 2 iterations.
Broken H1 error vs. exact solution: 4.27465
```

Everything (geometry, mesh sizes, polynomial degrees, interpolation, RBF
radius, boundary conditions) is set in the parameter file.

## Documentation

- [User guide](docs/implementation.md)
- [API reference](https://filippozacchei.github.io/dealii-internodes/annotated.html): classes of the library
- [Reproducing the paper](reproduce/README.md)

## Reproducing the paper

[reproduce/](reproduce/README.md) contains the configurations of all the
paper's tests, the results of the runs behind each figure (CINECA
Galileo100), and the scripts that redraw the figures from them:

```bash
cd reproduce
pip install -r requirements.txt
python accuracy.py plot --tag galileo100
python scalability.py plot --tag galileo100
```

Rerunning the scalability tests requires an HPC system (48 to 768 MPI
processes, up to about 19 million degrees of freedom).

## Repository layout

```
include/internodes/   library headers
source/               library sources
examples/             coupled_diffusion: the example above
reproduce/            paper configurations, results and figure scripts
docs/                 user guide, Doxygen configuration, architecture figure
```

To use the library for another PDE, derive a class from `SubProblemBase`
(see `SubProblemDiffusionReaction`) and start from
`examples/coupled_diffusion`.

## Citation

If you use this code, please cite:

```bibtex
@unpublished{Zacchei2026INTERNODES,
  author = {Zacchei, Filippo and Dall'Olio, Agnese and Bucelli, Michele and
            Africa, Pasquale Claudio and Gervasio, Paola},
  title  = {A Parallel Implementation of the {INTERNODES} Method for
            Non-Conforming Interface Coupling: Accuracy and Scalability Analysis},
  note   = {Submitted},
  year   = {2026}
}
```

and the archived version of the code used in the paper:

```bibtex
@software{Zacchei2026dealiiinternodes,
  author    = {Zacchei, Filippo and Dall'Olio, Agnese and Bucelli, Michele and
               Africa, Pasquale Claudio and Gervasio, Paola},
  title     = {dealii-internodes},
  version   = {1.0},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25633320}
}
```

Citation metadata is also in [CITATION.cff](https://github.com/filippozacchei/dealii-internodes/blob/main/CITATION.cff).

## Acknowledgements

Parts of this code are derived from, or were developed starting from,
[lifex](https://lifex.gitlab.io/), a finite element library developed at
MOX, Dipartimento di Matematica, Politecnico di Milano. If you use this
code, please also cite:

- P. C. Africa. *lifex: A flexible, high performance library for the
  numerical solution of complex finite element problems.* SoftwareX 20
  (2022) 101252. doi:10.1016/j.softx.2022.101252
- M. Bucelli. *The lifex library version 2.0.* ACM Transactions on
  Mathematical Software 51(4) (2025) 28:1–28:10. doi:10.1145/3748817

## License

Copyright (C) 2026 F. Zacchei, A. Dall'Olio, M. Bucelli, P. C. Africa,
P. Gervasio.

Released under the GNU Lesser General Public License, version 3 or (at your
option) any later version (`LGPL-3.0-or-later`); see [LICENSE](https://github.com/filippozacchei/dealii-internodes/blob/main/LICENSE) and
[COPYING](https://github.com/filippozacchei/dealii-internodes/blob/main/COPYING).
