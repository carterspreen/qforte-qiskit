# Prompt For Final Figure Generation

You are working in `/Users/nstair/Src/qforte-qiskit`. Generate three final,
publication/presentation-quality plots that tell the scientific story of this
repository. Save all generated scripts, derived CSV/JSON tables, and final
figures under `final_plot_generation/` or subdirectories within it. Do not save
new final figures into the notebook experiment folders.

## Environment And Package Constraints

Use the existing conda environment:

```bash
conda run -n qiskit_env_v1 python ...
```

Known package state:

- `qiskit_env_v1` has `numpy` and `matplotlib`.
- `qiskit_env_v1` does not currently have `pandas`.
- Base `python3` may not have `numpy`.
- Matplotlib may complain that `/Users/nstair/.matplotlib` is not writable, so
  set `MPLCONFIGDIR` to a writable local directory before plotting, for example:

```bash
mkdir -p final_plot_generation/.mplconfig
MPLCONFIGDIR=final_plot_generation/.mplconfig \
conda run -n qiskit_env_v1 python final_plot_generation/make_final_plots.py
```

Prefer the standard library `csv`/`json` modules plus `numpy` and `matplotlib`.
Do not add a dependency on `pandas` unless you first verify it exists in the
environment or install/use a different available environment with explicit
permission.

## Existing Code And Data To Reuse

Do not rebuild all data from scratch. Reuse existing outputs first.

Existing notebook 03 data packages:

```text
notebooks/diatomic_h2_sto_3g/experiments/uqk_overlap_hyperparameters/data/
  plot1_exact_stochastic_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.csv
  plot1_exact_stochastic_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.json
  plot2_stochastic_shot_budget_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.csv
  plot2_stochastic_shot_budget_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.json
  plot3_standard_nmfe_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.csv
  plot3_standard_nmfe_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.json
```

Existing notebook 03 helper code:

```text
notebooks/workflow_helpers/uqk_hyperparameter_helpers.py
```

This helper already contains:

- `prepare_experiment_context`
- `generate_plot1_exact_stochastic_data`
- `generate_plot2_stochastic_shot_budget_data`
- `generate_plot3_standard_nmfe_data`
- `plot1_exact_stochastic`
- `plot2_stochastic_shot_budget`
- `plot3_standard_nmfe`
- CSV/JSON record package helpers
- Frobenius error helpers

For final plots, you may reuse its parsing/data conventions, but create a final
standalone plotting script under `final_plot_generation/` so the final outputs
land in the final folder. Do not rerun the expensive sweeps unless files are
missing or corrupt.

Existing hardware records:

```text
hardware_runs/runs/*/assembled/hardware_overlap_records.json
hardware_runs/runs/*/assembled/hardware_overlap_records.csv
hardware_runs/runs/*/assembled/*/*_hardware_uqk_overlap_matrix.npz
hardware_runs/runs/*/assembled/*/*_hardware_uqk_overlap_matrix_metadata.json
```

The current human-readable hardware summary is:

```text
temp_summary.md
```

The exact-trotter reference matrix is:

```text
notebooks/diatomic_h2_sto_3g/experiments/uqk_overlap_hyperparameters/S_reference/
diatomic_h2_sto_3g_S_reference_exact_trotter_backend_local_noiseless_statevector_M_4_dt_0p1_uqk_overlap_matrix.npz
```

Important caution: `notebooks/diatomic_h2_sto_3g/metadata/workflow_manifest.json`
currently has some older `uqk_overlap_*` entries with an `h4_...` filename
prefix despite being in the H2 workflow. Do not use those manifest
`uqk_overlap_npz` / `uqk_overlap_metadata_json` entries as final plotting
inputs. Use the explicit experiment and hardware paths listed above.

## Output Structure

Create a script like:

```text
final_plot_generation/make_final_plots.py
```

Recommended output directories:

```text
final_plot_generation/figures/
final_plot_generation/tables/
final_plot_generation/data/
```

For each plot, save both PNG and PDF:

```text
final_plot_generation/figures/plot1_noiseless_standard_baseline.png
final_plot_generation/figures/plot1_noiseless_standard_baseline.pdf
final_plot_generation/figures/plot2_noiseless_qdrift_landscape.png
final_plot_generation/figures/plot2_noiseless_qdrift_landscape.pdf
final_plot_generation/figures/plot3_hardware_trotter_vs_qdrift.png
final_plot_generation/figures/plot3_hardware_trotter_vs_qdrift.pdf
```

Also save the final records used for each figure as CSV/JSON under
`final_plot_generation/tables/` or `final_plot_generation/data/`.

## Scientific Story To Tell

The final figure set should support this narrative:

1. In noiseless emulation, standard full-Trotter UQK for H2 can produce an
   accurate enough overlap matrix, and likely meaningful energies, when the MFE
   measurement budget is high enough.
2. In noiseless emulation, stochastic/qDRIFT UQK overlap error depends on both
   `Nd` and `Nw`/shot allocation. This maps the algorithmic and finite
   measurement tradeoff before hardware noise enters.
3. On actual IBM hardware, full Trotter circuits are too deep and produce poor
   correlation/overlap estimates. Shallow qDRIFT circuits are much better, but
   still not yet good enough for robust final energy estimates.

## Plot 1: Noiseless Standard UQK Baseline

Purpose:

Show that H2 standard Trotter UQK works in principle under noiseless emulation:
as MFE shots increase, the overlap matrix approaches the exact-trotter
statevector reference.

Primary input:

```text
notebooks/diatomic_h2_sto_3g/experiments/uqk_overlap_hyperparameters/data/
plot3_standard_nmfe_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.csv
```

Columns available include:

- `Nmfe`
- `absolute_frobenius_error`
- `relative_frobenius_error`
- `max_abs_entry_error`
- `npz_path`
- `metadata_path`

Figure design:

- Single main panel, or two panels if the energy follow-up below is easy.
- x-axis: `Nmfe`, log scale.
- y-axis: `relative_frobenius_error` or `absolute_frobenius_error`, log scale.
- Use markers connected by a line.
- Title: "Noiseless standard UQK converges with MFE shots" or similar.
- Axis labels should be plain text, no raw LaTeX-heavy labels that break
  markdown or downstream rendering.

Optional but strongly recommended local follow-up:

- Use each `npz_path` in the Plot 1 CSV. These files contain correlations
  through `C4`, which is enough to solve the projected unitary GEP for
  `KRYLOV_DIMENSION=4`.
- Reuse the logic in `scripts/qiskit/solve_uqk_gep.py`, especially
  `load_correlation_sequence`, `assemble_s_and_u`, `solve_from_correlations`,
  and `molecule_energy_summary`, but do not rely on its hard-coded paths.
- Build a small local helper in `make_final_plots.py` or a support module that
  computes the lowest UQK energy for each standard `Nmfe` result and compares
  it to the FCI/reference energy in:

```text
notebooks/diatomic_h2_sto_3g/metadata/diatomic_h2_sto_3g_metadata.json
```

- If energy extraction is robust, make Plot 1 a two-panel figure:
  - left: overlap error vs `Nmfe`
  - right: absolute energy error vs `Nmfe`
- If energy extraction is ill-conditioned or ambiguous, save a clear note in
  `final_plot_generation/tables/plot1_energy_followup_notes.md` and only plot
  the overlap error.

Expected story:

Noiseless standard UQK has controllable overlap error; the algorithmic baseline
is sound for H2 when the measured correlations are accurate.

## Plot 2: Noiseless qDRIFT Hyperparameter Landscape

Purpose:

Show how stochastic UQK behaves before hardware noise: `Nd`, `Nw`, and finite
MFE measurement budget control the overlap/correlation error.

Inputs:

```text
notebooks/diatomic_h2_sto_3g/experiments/uqk_overlap_hyperparameters/data/
plot1_exact_stochastic_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.csv

notebooks/diatomic_h2_sto_3g/experiments/uqk_overlap_hyperparameters/data/
plot2_stochastic_shot_budget_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.csv
```

Plot 1 CSV columns include:

- `Nd`
- `sipc` / `Nw`
- `absolute_frobenius_error`
- `relative_frobenius_error`
- `npz_path`
- `metadata_path`

Plot 2 CSV columns include:

- `Nd`
- `Nmfe`
- `Nw`
- `total_shots_per_correlation`
- `ratio_nmfe_over_nw`
- `absolute_frobenius_error`
- `relative_frobenius_error`
- `npz_path`
- `metadata_path`

Figure design:

Make a two-panel figure.

Panel A: exact qDRIFT sampling error.

- Data: Plot 1 exact-stochastic records.
- x-axis: `Nd`, log2 scale.
- y-axis: `relative_frobenius_error` or `absolute_frobenius_error`, log scale.
- line color: `Nw`/`sipc`.
- This isolates qDRIFT sampling error without finite MFE shot noise.

Panel B: finite-shot stochastic error.

- Data: Plot 2 stochastic shot-budget records.
- x-axis: `Nd`, log2 scale.
- y-axis: same error metric as Panel A.
- color: `total_shots_per_correlation` (`Nk = 10,000` vs `100,000`).
- line style or marker: `ratio_nmfe_over_nw`.

Optional local follow-up:

- The notebook 03 CSVs already contain `npz_path`. Use those NPZs to compute
  correlation-wise errors `abs_dC1`, `abs_dC2`, `abs_dC3`, and `abs_dC4`
  against the exact reference. Save an enriched CSV, for example:

```text
final_plot_generation/tables/noiseless_stochastic_enriched_errors.csv
```

- Do not clutter Plot 2 with all correlation errors unless it remains readable.
  The enriched CSV is enough if the main panel focuses on overlap error.

Expected story:

In noiseless emulation, qDRIFT error is tunable and the `Nd`/`Nw`/shot-allocation
tradeoff is visible. This motivates using shallow small-`Nd` qDRIFT on hardware
instead of deep full Trotter circuits.

## Plot 3: Hardware Full Trotter vs Shallow qDRIFT

Purpose:

Make the central hardware result visually obvious: full Trotter hardware
correlation estimates are poor, while shallow qDRIFT is much better, with a
depth/noise tradeoff as `Nd` grows.

Inputs:

Use the assembled hardware records:

```text
hardware_runs/runs/*/assembled/hardware_overlap_records.json
```

Also use the assembled NPZ/metadata files referenced by each hardware record:

```text
hardware_runs/runs/*/assembled/*/*_hardware_uqk_overlap_matrix.npz
hardware_runs/runs/*/assembled/*/*_hardware_uqk_overlap_matrix_metadata.json
```

For depth annotations, use plan metadata when available:

```text
hardware_runs/runs/*/plan/plan_metadata.json
```

Useful values already observed:

- full Trotter on `ibm_miami`: `dS_F = 4.94806`, relative `1.23761`
- qDRIFT `Nd=1` on `ibm_miami`: `dS_F = 1.32038`, relative `0.330255`
- qDRIFT `Nd=2` on `ibm_miami`: `dS_F = 1.01293`, relative `0.253354`
- qDRIFT `Nd=4` on `ibm_miami`: `dS_F = 1.00039`, relative `0.250219`
- qDRIFT `Nd=4` on `ibm_berlin`: `dS_F = 1.00241`, relative `0.250724`
- qDRIFT reduced `Nd=6` on `ibm_berlin`: `dS_F = 1.06356`, relative `0.266017`
- qDRIFT `Nd=8` on `ibm_berlin`: `dS_F = 1.37950`, relative `0.345041`

Do not hard-code these values if they can be parsed from hardware records. Use
the values above only as sanity checks.

Figure design:

Make a two-panel figure.

Panel A: overlap error vs method/depth.

- x-axis: categorical or numerical.
  - Use a category for "standard Trotter" plus numerical `Nd` points for
    qDRIFT, or use separate x locations with clear labels.
- y-axis: `relative_frobenius_error` or `absolute_frobenius_error`.
- marker color: backend (`ibm_miami`, `ibm_berlin`).
- marker shape: standard vs stochastic.
- annotate or encode average transpiled circuit depth if available from
  `plan_metadata.json`.

Panel B: correlation error magnitudes.

- Use grouped bars for `abs_dC1`, `abs_dC2`, `abs_dC3`.
- Categories should include:
  - full Trotter / standard
  - qDRIFT `Nd=1`
  - qDRIFT `Nd=2`
  - qDRIFT `Nd=4`
  - qDRIFT reduced `Nd=6`
  - qDRIFT `Nd=8`
- If both `ibm_miami` and `ibm_berlin` have `Nd=4`, show both or show them as
  adjacent markers/bars. Do not silently average them unless the caption says so.
- `C4` is not currently available for hardware because the hardware workflows
  measured `k=1,2,3` only. Do not plot `C4` for hardware.

Useful depth context from existing plan metadata:

- full Trotter production on `ibm_miami`: average depth about `716`, depth range
  about `354-1080`.
- qDRIFT `Nd=1`: average depth about `16`.
- qDRIFT `Nd=2`: average depth about `30`.
- qDRIFT `Nd=4`: average depth about `51`.
- qDRIFT `Nd=6`: average depth about `71`.
- qDRIFT `Nd=8`: average depth about `95`.

Recompute these values from plan metadata rather than hard-coding when possible.

Expected story:

Full Trotter hardware circuits are too deep and produce poor estimates. Shallow
qDRIFT reduces depth and preserves much more useful correlation/overlap
information. The best hardware points so far are around `Nd=2-4`; larger `Nd`
starts to lose ground, likely because extra depth/noise overwhelms the improved
qDRIFT approximation.

## General Style Requirements

- Use clean, readable scientific plotting.
- Avoid enormous legends that obscure data.
- Use colorblind-friendly colors.
- Include concise titles/subtitles that tell the story.
- Save both `.png` and `.pdf`.
- Save final data tables used for the plots.
- Print a short terminal summary of created files.
- Verify generated images are non-empty files.

## Suggested Script Workflow

1. Create `final_plot_generation/make_final_plots.py`.
2. In the script:
   - Resolve `REPO_ROOT` from the script location.
   - Create `figures/`, `tables/`, `data/`, `.mplconfig/`.
   - Load notebook 03 CSV/JSON packages using `csv`/`json`.
   - Load NPZ files using `numpy`.
   - Load hardware records JSON and optionally plan metadata JSON.
   - Recompute enriched hardware and noiseless error tables.
   - Generate Plot 1, Plot 2, Plot 3.
3. Run:

```bash
MPLCONFIGDIR=final_plot_generation/.mplconfig \
conda run -n qiskit_env_v1 python final_plot_generation/make_final_plots.py
```

4. Inspect generated files and, if possible, open or screenshot the PNGs to
   confirm rendering.

## Acceptance Criteria

The work is complete when:

- The three final plots exist as PNG and PDF under
  `final_plot_generation/figures/`.
- The exact data used for the plots exists as CSV/JSON under
  `final_plot_generation/tables/` or `final_plot_generation/data/`.
- The plots do not require rerunning notebook 03 or resubmitting/retrieving
  hardware jobs.
- The script runs successfully in `qiskit_env_v1` without `pandas`.
- The final figure captions or terminal summary clearly state the main caveats:
  - hardware `C4` was not measured;
  - hardware qDRIFT is better than full Trotter but still not enough for robust
    final energies;
  - `Nd=6` used reduced `Nw=388`, while `Nd=4` and `Nd=8` used `Nw=500`.
