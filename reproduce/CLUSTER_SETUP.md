# Running on a cluster

How to build deal.II and this code on a SLURM cluster (steps 1–4), submit the
paper's runs (step 5) and bring the results back (step 6). The paper's runs
used CINECA Galileo100; module names, accounts and partitions differ between
sites (`module avail`, `sinfo`). See `reproduce/README.md` for what each run
is.

## 1. Environment

```bash
module load gcc/<version> openmpi/<version> cmake       # or your site's names
# if the login node does not allow long compiles:
salloc --account=<account> --partition=<partition> --time=03:00:00 --ntasks=1 --cpus-per-task=8
```

A generic GCC with OpenMPI or MPICH is preferable to a vendor toolchain.
Build on a filesystem with enough quota (`$WORK`, `$SCRATCH`), not `$HOME`.
candi downloads every package, so it must run on a node with internet
access (usually the login node).

## 2. Build deal.II with candi

```bash
cd $WORK
git clone https://github.com/dealii/candi.git && cd candi
./candi.sh --packages="p4est trilinos scalapack dealii" --prefix=$WORK/dealii-candi -j 8 --yes
```

This takes 1–3 hours. Then check that deal.II has everything this code
needs:

```bash
grep -E "DEAL_II_PACKAGE_VERSION|DEAL_II_WITH_(MPI|TRILINOS|P4EST|SCALAPACK) " \
     $WORK/dealii-candi/deal.II-v*/include/deal.II/base/config.h
```

The version must be ≥ 9.5, and MPI, Trilinos and p4est must be enabled.
ScaLAPACK is optional, but without it large-radius RBF cases fall back to CG
and are orders of magnitude slower. An existing deal.II install on the
cluster that passes the same check can be used instead: skip to step 3 with
its `DEAL_II_DIR`.

## 3. Build dealii-internodes

```bash
cd /path/to/dealii-internodes
mkdir build && cd build
cmake -DDEAL_II_DIR=$WORK/dealii-candi/deal.II-vX.Y.Z -DCMAKE_BUILD_TYPE=Release ..
make -j 8 coupled_diffusion
```

Rebuild after every `git pull`: an out-of-date binary rejects newer `.prm`
options with a "does not match the pattern" error.

## 4. Check the executable under the cluster's launcher

In an interactive allocation on one node, with the same modules loaded:

```bash
srun -n 4 ./build/examples/coupled_diffusion/coupled_diffusion \
     examples/coupled_diffusion/coupled_diffusion.prm
```

It should print `GMRES converged in 2 iterations.` and `Broken H1 error vs.
exact solution: 4.27465` within seconds. The batch scripts of step 5 run the
same command.

## 5. Submitting the paper's runs

On a cluster the scripts do not run the simulations themselves: `prepare`
writes one SLURM batch script per configuration, and `submit_all.sh`
submits them. Run the commands below in `reproduce/`, from a fresh login
shell (`env | grep SLURM` should print nothing). `--modules` is inserted
into every batch script before the run: put there the `module load` lines
of steps 1–3 and `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. Use
`--launcher` if your site starts MPI programs with something other than
`srun`. Results go to `results/<kind>/<tag>/`.

Scalability tests (5 repeats per core count, as in the paper):

```bash
# smoke test, all meshes 3 levels coarser
python3 scalability.py prepare --tests 1,2,3,4,5 --cores 48,96 --levels-down 3 \
     --tag galileo100-smoke --time-limit 00:20:00 --account <account> --partition <partition> --modules "module load <...>"
bash results/scalability/galileo100-smoke/submit_all.sh

# the paper's runs
python3 scalability.py prepare --tests 1,2,3,4,5 --cores 48,96,192,240,288,384,480,768 \
     --repeats 5 --tag galileo100 --time-limit 08:00:00 --account <account> --partition <partition> --modules "module load <...>"
bash results/scalability/galileo100/submit_all.sh
```

Accuracy tests (the hybrid ones are run locally, see `reproduce/README.md`):

```bash
python3 accuracy.py prepare --figures conforming,p1p1,p2p3,gmres --max-level 6 --np 48 \
     --tag galileo100 --time-limit 08:00:00 --account <account> --partition <partition> --modules "module load <...>"
bash results/accuracy/galileo100/submit_all.sh
```

The CPU-time figure depends on the machine, so its jobs should all run on
identical nodes.

## 6. Getting results back

Commit the results on the cluster and plot on a laptop (only `plot` needs
numpy and matplotlib):

```bash
# on the cluster
git add reproduce/results && git commit -m "Galileo100 results" && git push

# on the laptop, in reproduce/
git pull
python scalability.py plot --tag galileo100
python accuracy.py plot --tag galileo100
```

Untagged runs go to `results/*/local/`, which git ignores.
