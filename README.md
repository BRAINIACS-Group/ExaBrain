# ExaBrain

ExaBrain is a parallel finite element solver for the nonlinear poro-viscoelastic
response of brain tissue at finite strains, based on
[deal.II](https://www.dealii.org). It covers material tests on tissue specimens
as well as full human brain simulations on MRI-based meshes with region-specific
material parameters.

ExaBrain builds on the deal.II code gallery program
[Nonlinear_PoroViscoelasticity](https://github.com/dealii/code-gallery/tree/master/Nonlinear_PoroViscoelasticity)
by Ester Comellas and Jean-Paul Pelteret and was developed further within the
EuroHPC Centre of Excellence [dealii-X](https://github.com/dealii-X).

## Features

- Coupled displacement/pore pressure formulation with Ogden-type viscoelasticity
  and deformation-dependent permeability; tangent by automatic differentiation
- Distributed meshes, hybrid MPI/OpenMP parallelization
- FGMRES with a MUMPS block-low-rank (BLR) preconditioner that is reused
  adaptively over Newton iterations and time steps (`BLRNewt`), direct solvers as
  alternative
- Material parameters per anatomical region
- Load cases for rheometer tests, indentation, full brain indentation and
  surgical retraction

## Requirements

| Library | Version used | Notes |
|---|---|---|
| deal.II | 9.8.0-pre (revision `95600ced65`) | with MPI, p4est, Trilinos (with Sacado) and MUMPS |
| Trilinos | 13.4.1 | Epetra, Sacado |
| MUMPS | 5.9.1 | built **with OpenMP**; single and double precision |
| METIS / ParMETIS | 5.1.0 / 4.0.3 | fill-reducing ordering |
| p4est | 2.8.7 | |
| MPI, compiler | OpenMPI 5.0.8, GCC 11.5 | |
| jemalloc (optional) | 5.3 | recommended for hybrid runs |

These are the versions used for the benchmarks on the NHR@FAU system "Fritz".
Other versions may work but have not been tested systematically. The tree
parallelism of MUMPS (`ICNTL(48) = 1`) is switched on in the code. MUMPS without
OpenMP stops with `INFOG(1) = -58`.

## Build

```bash
git clone --branch dealii-X_FAU_final https://github.com/BRAINIACS-Group/ExaBrain.git
cd ExaBrain
mkdir build && cd build
cmake -DDEAL_II_DIR=/path/to/dealii -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-fopenmp" ..
make
```

The code is compiled with `-march=native`, so build it on the same type of CPU it
will run on.

## Run

```bash
export OMP_NUM_THREADS=<threads>
mpirun -np <ranks> ./nonlinear-poro-viscoelasticity <threads> <parameter file>
```

The first argument is the number of threads per MPI rank, the second one the
parameter file.

**Quick start.** Copy `parameter_files/parameters_small_Q2P1.prm`, set
`output directory` (subsection `Output parameters`) and run the commands below. The
output folder must exist, otherwise the program aborts; `End time` must not be
smaller than `End load time`. The example has only 1742 degrees of freedom.

```bash
mkdir -p results          # or your output directory
export OMP_NUM_THREADS=2
mpirun -np 2 ./nonlinear-poro-viscoelasticity 2 my_parameters.prm
```

**On a cluster**, use one MPI rank per group of cores and bind the threads. On
Fritz (72 cores per node) we use 8 ranks with 9 threads per node:

```bash
export OMP_NUM_THREADS=9 OPENBLAS_NUM_THREADS=9
export OMP_MAX_ACTIVE_LEVELS=1 OMP_PROC_BIND=close OMP_PLACES=cores
mpirun -np <ranks> --map-by ppr:8:node:PE=9 --bind-to core \
  ./nonlinear-poro-viscoelasticity 9 my_parameters.prm
```

## Parameter file

All settings are read from a deal.II parameter file. The files in
`parameter_files/` are commented. They describe the relaxation test used as
benchmark in dealii-X: a quarter of a cylindrical specimen with `Global
refinement` 1 (`small`) to 4 (`Xlarge`), for Q2/P1 and Q3/P2 elements.

### Linear solver (subsection `Nonlinear solver`)

| Parameter | Default | Meaning |
|---|---|---|
| `Linear solver` | `MumpsDirect` | `MumpsDirect`, `AmesosMumpsDirect`, `SuperLUdist`, `BLRGmres` or `BLRNewt`; `BLRNewt` is recommended for large problems |
| `Preconditioner update interval` | 3 | maximum age of the factorization in time steps |
| `Preconditioner refresh iterations` | 15 | refactorize in the next time step if FGMRES needed more iterations |
| `Linear relative tolerance` | 1e-6 | FGMRES tolerance relative to the nonlinear residual |
| `Linear relative tolerance tight` | 1e-8 | used after Newton stagnation or FGMRES failure |
| `Newton stagnation ratio` | 0.25 | residual contraction above which the tight tolerance is used |
| `MUMPS memory relaxation` | 20 | `ICNTL(14)` in %; increase it if MUMPS stops with `INFOG(1) = -9` |

### Full brain simulations

| `Geometry type` | Load case |
|---|---|
| `full_brain_indenter` | indentation of the brain surface, optional `Indenter direction` |
| `full_brain_retraction_spatula` | two spatulas in an incision, moved apart in z-direction |
| `full_brain_retraction_channel` | radial widening of a cylindrical channel |

The mesh is read from `Mesh file` (subsection
`geometry@[type=hydro_graz]`) as a hexahedral mesh in
UCD format (`.inp`), in mm. The brain meshes are not part of this repository.
Boundary IDs of the mesh:

| ID | Surface |
|---|---|
| 0 | free brain surface (drained) |
| 1 | indenter contact surface |
| 11, 12 | spatula surfaces, moved in +z and -z direction |
| 30, 31 | channel wall and channel tip |
| 40 | ventricle wall (drained) |
| 200 | bottom of the brain (fixed) |

`Load value` is the prescribed displacement in mm (per spatula for the
retraction); it is applied linearly until `End load time`.

Up to 12 regions are defined in the subsections `Region 1`, `Region 2`, ... of
`Material properties`. `labels` lists the material IDs of the mesh, parameters that are not
given are taken from the global values:

```
subsection Material properties
  # ... global parameters ...
  subsection Region 1
    set name   = CX
    set labels = 3, 42, 1000-2999
    set mu1    = -250
  end
end
```

## Output

Written to `output directory`:

- `solution.pvd`, `solution_*.pvtu`: fields for ParaView (displacement, pore
  pressure, stresses, stretches, seepage velocity, dissipation, ...)
- `bcs.pvd`, `bcs.*.pvtu`: boundary conditions for ParaView
- `data-for-gnuplot.sol`: time series, e.g. reaction forces
- `console-output.sol`: log

## Tests

A short regression test (a compression test with 1742 degrees of freedom and four
time steps) compares the computed time series with stored reference values, once
with the direct solver and once with `BLRNewt`. In the build directory:

```bash
ctest --output-on-failure
```

The test needs `bash` and `awk` and starts two MPI processes.

## Authors

- Alexander Greiner (main developer), FAU Erlangen-Nürnberg
- with contributions by Jan Hinrichsen and Marco Feder

Original code gallery program: Ester Comellas and Jean-Paul Pelteret.

## Citing

If you use ExaBrain, please cite

- E. Comellas, S. Budday, J.-P. Pelteret, G. A. Holzapfel, P. Steinmann:
  *Modeling the porous and viscous responses of human brain tissue behavior*,
  Computer Methods in Applied Mechanics and Engineering 369, 113128 (2020),
  [doi:10.1016/j.cma.2020.113128](https://doi.org/10.1016/j.cma.2020.113128)
- A. Greiner, N. Reiter, J. Hinrichsen, M. P. Kainz, G. Sommer, G. A. Holzapfel,
  P. Steinmann, E. Comellas, S. Budday: *Model-driven exploration of
  poro-viscoelasticity in human brain tissue: be careful with the parameters!*,
  Interface Focus 14, 20240026 (2024),
  [doi:10.1098/rsfs.2024.0026](https://doi.org/10.1098/rsfs.2024.0026)

<!-- After the release: add the Zenodo DOI of the software here. -->

## License

GNU Lesser General Public License, version 2.1 or (at your option) any later
version, see [LICENSE](LICENSE). ExaBrain is research software and is not intended
for clinical use.

## Acknowledgments

dealii-X has received funding from the European High-Performance Computing Joint
Undertaking Programme under grant agreement No 101172493. Funded by the European
Union. Views and opinions expressed are however those of the author(s) only and do
not necessarily reflect those of the European Union or the European
High-Performance Computing Joint Undertaking. Neither the European Union nor the
granting authority can be held responsible for them.
