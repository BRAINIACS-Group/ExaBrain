# ADAVN-driven perivascular tissue cylinder

ExaBrain solves for solid displacement and interstitial pore pressure in a
straight, hollow tissue sample. The calibrated MOX aortic-flow input drives
full ADAVN v3 upstream. ExaBrain replays the resulting lumen area without
feedback to either upstream model.

## Vessel and reference geometry

The example uses the left middle cerebral artery
`A_middle_cerebral_L_1479` (atlas source row 1479 and paper vessel index 1480).
Prepared vessel ID 2958 is the first half of that anatomical segment. Its
length is 11.727586 mm. The sample spans 1–10 mm along that ID in source
vertex order, so the cylinder is 9 mm long. The saved area is a point field
on one linear cell in rank piece 4 in both runs. The exporter selects the cell by its two
vessel labels and obtains the section endpoints from its linear area
profile. The interval avoids junctions. [V3 calibration](https://github.com/dealii-X/dealii-X/issues/42) ·
[Coupling integration](https://github.com/dealii-X/dealii-X/issues/16) ·
[MetricFlowX tabulated cardiac input](https://github.com/luca-heltai/metric-flow-x/issues/10) ·
[V3 comparison release](https://github.com/dealii-X/dealii-X/releases/tag/mox-calibration-v3-2026-11-02).

The reference lumen at each axial station is the time-mean radius of the
closed physiological beat. Both cases use this profile and a uniform
2 mm radial thickness, chosen independently as a tissue-domain assumption.
The outer radius therefore follows the taper. The generator writes a
faceted annulus. Circumferential and axial refinement resolve its reference
geometry more closely.

The existing mixed Q2/Q1 discretization and visco-Ogden material from the
branch's amygdala-fit compression-relaxation example define the sample.
These parameters are a common tissue configuration for the comparison.
The literature documents the formulation and its material sensitivity.
[Greiner et al. (2024)](https://doi.org/10.1098/rsfs.2024.0026) ·
[Greiner et al. (2021)](https://doi.org/10.3389/fmech.2021.708350) ·
[Comellas et al. (2020)](https://doi.org/10.1016/j.cma.2020.113128).

## Prepare and run

Use the existing full ADAVN v3 campaign `runs` directory containing
`normal_pressure/adavn_full`, `severe_hypertension/adavn_full`, and the
local native-file hash receipt at
`comparisons/arterial_compartment/arterial_pressure_comparison.json`. Each run needs
its input receipt, mesh/mapping and time-series PVD/PVTU/VTU files. The
release comparison bundle alone does not contain the full raw time series.
The exporter checks the run identity, prepared input hashes and saved
outputs against the campaign evidence.

Set `spackgpu_v2_env` to the existing stack's activation script.
`source_dir` is the absolute ExaBrain checkout, `build_dir` is a separate
absolute build directory, `dealii_prefix` is the matching deal.II install,
and `CCACHE_DIR` points to the shared workspace cache. Use a compute node
with an active allocation.

```sh
source "$spackgpu_v2_env"
export PATH="$dealii_prefix/bin:$PATH"
export CCACHE_BASEDIR="$(dirname "$source_dir")" CCACHE_NOHASHDIR=true
prefix_maps=
for kind in file debug macro; do
  prefix_maps="$prefix_maps -f${kind}-prefix-map=$source_dir=/exabrain/source"
  prefix_maps="$prefix_maps -f${kind}-prefix-map=$build_dir=/exabrain/build"
done
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR="$dealii_prefix" \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_EXE_LINKER_FLAGS="-L$dealii_prefix/lib" \
  -DCMAKE_CXX_FLAGS="-fopenmp $prefix_maps"
cmake --build "$build_dir" -j 2
```

The Python preparation and diagnostics require NumPy. Preparation also
requires meshio. Set `database` to the campaign's absolute `runs` path.
Use a fresh run directory for each case and size. Carry the mesh and
forcing selection together by rerunning preparation after a selection
change. For smoke tests shorten `Time/End time`, for example to 2.4 s
for three physiological beats or to 2.181818181818182 s for three
severe beats. For 80 equal steps per beat use 0.01 s for physiological
and 0.009090909090909091 s for severe.

```sh
mkdir -p "$run_dir/output"
cp "$source_dir/parameter_files/adavn/tiny.prm" "$run_dir/case.prm"
cd "$run_dir"
# For severe, set ADAVN/Case to severe_hypertension before preparing.
python3 -B "$source_dir/examples/adavn/prepare.py" case.prm \
  --database "$database" --output .
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  mpirun --oversubscribe -np "$ranks" \
  "$build_dir/nonlinear-poro-viscoelasticity" 1 case.prm > run.log 2>&1
```

The time-major forcing CSV is `time_s,axial_position_m,area_m2` with the
same increasing spatial grid at each saved time. Time starts at zero
and includes the closed beat endpoint. Axial coordinates start at zero
at the first endpoint in prepared source-vertex order. The separate reference-radius CSV
uses the same axial coordinates. The UCD mesh and the FE displacement
use millimetres. The selection marker ties the generated pair to the
chosen case, interval and mesh resolution. The companion JSON records
provenance and hashes for reproduction. Keep these generated files and
simulation output in the run directory.

## Replay and boundaries

Phase wraps on each input's own period. At each station the wall
function takes the square root of interpolated area divided by pi,
subtracts that case's own temporal mean radius, and interpolates the
result in the axial direction. Displacement is radial in the reference
coordinate system and is positive outward. A smooth startup envelope
over the first beat starts from rest. Exclude this beat when judging
periodicity. A smaller ExaBrain time step samples the interpolant more
finely. The upstream sampling cadence is about 0.01 s.

| UCD boundary ID | Surface | Solid | Fluid |
| --- | --- | --- | --- |
| 1 | Lumen | Prescribed in-plane radial motion, with zero circumferential displacement and free axial displacement | Impermeable |
| 2 | Outer tissue | Traction free | Drained at 0 Pa gauge |
| 3 | Both ends | Zero axial displacement and free in-plane motion | Impermeable |

The fixed tangential component follows from imposing both Cartesian
in-plane components. The roller ends remove axial translation and may
affect volumetric strain. Outer drainage idealizes far-field interstitial
exchange and sets the pore-pressure datum. Each constraint uses a
distinct component at the edges. ADAVN arterial pressure never enters
the interstitial boundary data.

## Production replay and periodicity

Each size defaults to 600 s of replay. By default it writes no field
snapshots. `output/adavn-diagnostics.csv` records one scalar row per
solved step, including radial displacement, pressure and volume change.
The monitor reports diagnostics for each complete beat and can be run
while the solver writes the CSV or after it exits.

```sh
python3 "$source_dir/examples/adavn/periodicity.py" output/adavn-diagnostics.csv \
  --period 0.8 > beat-report.csv
```

Use the exact period from the provenance receipt for severe. The check
skips the startup beat and compares the reference-volume mean pressure,
RMS pressure, and mean volumetric strain `J - 1` at matching phases. It
linearly interpolates each waveform and compares the maximum absolute
difference and the absolute drift of the cycle mean. Each must be
within its absolute tolerance plus 1% of the larger of the two
peak-to-peak amplitudes. The absolute tolerances are 0.01 Pa for either
pressure observable and 1e-6 for strain. Three consecutive passing
comparisons establish periodicity for these observables. If the
criterion fails at the final time, the report states that periodicity
was not established. These sample averages can hide spatially local
transients.

To enable a clean early exit, set `ADAVN/Stop file` to `periodic.stop`
before starting the solver in a fresh run directory. Add
`--stop-file output/periodic.stop` to the monitor command. Run the
monitor periodically. It creates the marker on a passing report, and the
solver exits after the first subsequent solved step that completes a beat.
Leaving the stop setting empty keeps the 600 s end time in effect.

## Effective parameter paths

| Subsection | Effect in ADAVN mode |
| --- | --- |
| `global` | `input directory` resolves the forcing and mesh paths. |
| `geometry@[type=hydro_graz]` | `Mapping degree` is used. `Geometry type`, `Global refinement`, `Edge refinement`, `Grid scale`, `height`, and `radius` are superseded by the prepared mesh and ADAVN dispatch. |
| `testing_device@[type=porous_tension_compression_testing_device,instance=1]` | Legacy `Load type`, `input files`, `Load value`, `Number of cycle sets`, `Fluid flow value`, `Drained pressure`, `Lateral drained`, `Bottom drained`, and `Lateral confined` are bypassed. |
| `Time` | `End time` and `Time step size` drive the fixed-step integrator, clipping the last step to the requested end. `End load time` is unused in the integrator but is still validated by the common parser. |
| `Finite element system`, `Material properties`, `Nonlinear solver` | The existing settings control the FE approximation, the constitutive model and the nonlinear and linear solves. |
| `Output parameters` | The existing output directory and field output settings apply. ADAVN uses integral CSV diagnostics in place of the legacy tracked-point table. |

For a mesh and DoF check, enable `ADAVN/Setup only` in a run copy.
The solver imports the mesh, checks the reference cell Jacobians and
boundary counts, and distributes the DoFs before returning.

## V3 beat coverage and seam

The source runs used MetricFlowX revision `9e013df07eeaa585bd140bbd629bfbf4d9a5bee4`.
The extraction records the case-specific MOX source, ADAVN parameters,
network and output hashes. The exporter uses the native VTK data and
interpolates a beat endpoint only when the timestamps bracket it.

| Case | Native coverage (s) | Replayed beat (s) | Period (s) | Temporal knots | Maximum seam area mismatch | Maximum seam radius correction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Physiological | 0–8 | 7.2–8 | 0.8 | 81 | 3.8584e-9 m² (0.1181%) | 0.602 µm |
| Severe hypertension | 0–11.636 | 10.181818–10.909091 | 0.7272727272727273 | 74 | 1.1823e-9 m² (0.0351%) | 0.182 µm |

The severe trajectory ends before the exact final beat endpoint
(11.636364 s). Preparation uses beat 15 and retains all covered interior
samples of that beat. At each station it sets the last area equal to the
first, after checking that the discrepancy is at most 0.5% of the
initial area and 5% of the pulse excursion. The two prepared tiny meshes
and reference-radius CSVs are byte-identical. The common inner radii at
the two ends are 1.020347 and 1.021879 mm. The maximum station-wise
radius excursions are 56.90 µm for physiological and 43.05 µm for severe.

Differences between the tissue responses reflect the two prescribed
area waveforms, which combine distinct upstream vascular calibrations
and beat periods. The imposed pulsations remove each case's mean radius
before driving the common annulus.

## Validation

Source checks independently reconstructed 160 physiological and 146 severe
section samples from the native VTK cell. The maximum absolute difference
from the exported values was 4.24e-22 m², excluding the two final endpoint
values per case that are set by the seam correction. Selecting ID 2959 and
a 2–9 mm interval produced a 7 mm domain with new forcing and mesh.
An endpoint outside the source vessel and a nonfinite thickness were
rejected before output.

The public release summary and report were checked against their published
SHA-256 hashes. The local full-ADAVN pressure statistics and supplied-source
hashes agree with the published report. The arterial stiffness factors
are 1.160612 and 1.978399 for physiological and severe, respectively.
The corresponding peripheral resistance factors are 0.880331 and 1.231054,
and the terminal compliance factors are 0.861614 and 0.505459.

The Release build used GCC 12.3.0, deal.II 9.8.0, Open MPI 5.0.10, and
Trilinos 16.1.0 with the CPU MUMPS 5.9.0 backend. The BLR-GMRES branch
selects the local MUMPS wrapper when the installed deal.II wrapper lacks
`get_cntl()`. The example uses MumpsDirect.

| Profile | Radial × circumferential × axial cells | Actual total DoFs | Minimum reference cell Jacobian (mm³) | Verified stage |
| --- | ---: | ---: | ---: | --- |
| tiny | 2 × 16 × 10 | 10,608 | 0.424218 | Three-beat solves for both inputs |
| small | 4 × 40 × 21 | 97,280 | 0.0377462 | Setup, 4 ranks |
| medium | 8 × 96 × 50 | 1,033,056 | 0.00315853 | Setup, 8 ranks |
| large | 16 × 216 × 114 | 10,216,152 | 0.000300443 | Setup, 16 ranks |

The two tiny smoke runs used 12 MPI ranks and one thread per rank.
Each completed 120 fixed steps and exited successfully. The physiological
run took 74.79 s wall time for 2.4 s simulated at a 0.02 s step.
The severe run took 74.55 s wall time for 2.181818 s simulated at a
0.018181818 s step. Equivalent-phase wall displacements in the two
unramped beats matched within 4.4e-16 mm. A constant-area run produced
less than 5e-19 mm wall motion. The executable rejected duplicate CSV
stations and a stale selection marker with explicit errors.

| Beat 3 observable | Physiological min to max | Severe min to max |
| --- | ---: | ---: |
| Prescribed lumen displacement at midlength (µm) | −23.18 to +31.63 | −18.02 to +23.02 |
| Mean radial tissue displacement (µm) | −11.62 to +16.15 | −9.05 to +11.72 |
| Mean interstitial pressure (Pa gauge) | −3.04 to +1.70 | −2.13 to +1.36 |
| Mean volumetric strain (`J - 1`) | −3.78e-5 to +4.80e-5 | −2.92e-5 to +3.46e-5 |
| Minimum local volume ratio | 0.99804 | 0.99856 |

The physiological input produces larger beat-three excursions in all
three tissue observables for this section. These sample responses still
include any residual startup drift and depend on the imposed drainage and
end restraint.

The original quarter-cylinder compression-relaxation input ran with
ADAVN disabled on the integrated build. It completed 50 steps covering
60 simulated seconds with 11,616 DoFs on six ranks, in 84.59 s wall time.
Tracked time, displacements, pore pressure, deformed volume and axial
residual reaction matched the isolated baseline to printed precision.

In the first physiological run configured for 600 s, the 0.02 s
step met the periodicity criterion at beat 5 (4.0 s). The monitor
requested a clean early exit. ExaBrain finished beat 6 at 4.8 s
simulated, in 145.22 s wall time on 12 ranks. At the exit beat the
maximum successive-waveform differences for mean pressure, RMS
pressure, and mean volumetric strain were 0.00855 Pa, 0.00991 Pa, and
5.99e-7. The corresponding cycle-mean drifts were 0.00772 Pa, 0.00130 Pa,
and 5.36e-7.
