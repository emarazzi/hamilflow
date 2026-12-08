# hamilflow

Community-maintained utilities around [DeepH](https://github.com/kYangLi/DeepH-dock) workflows: from picking training structures, through FHI-aims data generation and basis projection, to uncertainty estimates on model predictions. Not an official DeepH package.

## Installation

```bash
pip install -e .
```

Requires Python ≥ 3.12. `deepx-dock` is installed from its GitHub repository.

The dense eigensolvers (band structures, band uncertainty, orbital removal) run on a GPU when
CuPy is installed and a CUDA device is visible:

```bash
pip install -e .[gpu]
```

**This installs `cupy-cuda12x`, built for CUDA 12.** If the CUDA of your machine or cluster
module is another major version, replace it with the matching wheel, e.g. for CUDA 11:

```bash
pip uninstall cupy-cuda12x && pip install cupy-cuda11x
```

Check with `python -c "import cupy; cupy.show_config()"`; hamilflow also warns at the first
diagonalization if CuPy is installed but cannot use the GPU, and then runs on the CPU. Set
`HAMILFLOW_GPU=0` to always use the CPU, or `HAMILFLOW_GPU=1` to fail instead of falling back
(see `hamilflow/sparse_hamiltonian/dense_backend.py`).

## Components

### Candidate selection — `hamilflow.candidate_selection`

`CandidateSelector` picks representative structures from a trajectory using Average Minimum Distance (AMD) fingerprints. It selects by farthest-point sampling, k-means centroids, or a regex on frame labels, and can draw a 2D MDS map of the dataset. See [examples/candidate_selection/](examples/candidate_selection).

### DFT workflows — `hamilflow.dft_workflows`

jobflow/atomate2 flows that produce DeepH-ready data from FHI-aims, one job per structure:

- `GenerateAimsDFTData`: runs AIMS calculations (or collects existing ones), with optional AIMS → DeepH conversion.
- `GenerateProjectedDeephInputs`, `GenerateAimsToProjectedDeephData`: chain DFT, conversion and projection end to end. `GenerateOvlOnlyAimsToProjectedDeephData` does the same for overlap only.
- Helpers: `get_ksampling` for k-point settings.

### Projection — `hamilflow.projection`

`run_projection(ProjectionConfig)` removes orbitals from a DeepH Hamiltonian and overlap with a k-space Schur-complement reduction, following a `RemovalPlan` (JSON, dict or object). The reduction runs on the sparse `hamilflow.sparse_hamiltonian` objects, so it never builds the dense real-space arrays and works on large structures. Overlap-only and dummy-Hamiltonian modes are supported. See [examples/projection/](examples/projection).

#### Automatic stage-1 (Schur) removal plan

Instead of writing `removal_plan_schur.json` by hand, pass `AutoRemovalPlanConfig(output_root=..., tier="core")` as the `removal_plan` of the first projection of a flow. The flow then:

1. picks representative structures among the projected ones: the fewest, smallest cells that together contain every element (or `representatives=[...]`);
2. proposes, per element, the fully occupied free-atom shells (from `aims.out`) deeper than the tier's cutoff below the free atom's highest occupied level: `"core"` (64 eV) or `"semicore"` (25 eV, also e.g. Mo 4s/4p), or a number in eV. Shells are selected through their *atomic* basis functions (`basis-indices.out`), so the selectors count shells per l in the basis (the tight Mo basis has the ionic 5s before the atomic 5s). Parser limits: species names must be element symbols, and the first atom of each species must have an index ≤ 999;
3. checks the plan on the Hamiltonian the representatives' conversions already have: H0 (`hamiltonian0.h5`; `hamiltonian.h5` is then ΔH and is not used) if present, else the SCF H. It compares the Schur-reduced bands with the full ones over the occupied bands that survive the removal plus as many conduction bands, at Γ and a few points of the projection grid. While a representative's error exceeds `tolerance_meV` (10 meV), it drops the shallowest removed shell of the element with the largest coupling estimate ‖W‖²/ΔE, W = H_rk − H_rr S_rr⁻¹ S_rk, and checks again. The removed shells' on-site (R = 0) energies are also checked against their free-atom levels, per atom: the deepest one sets the atom's SCF shift, and every shell at least 30 eV deep must be within max(5 eV, 10 % of its depth), the others after subtracting that shift (shallower, valence-like shells sit far from their free-atom level in a solid and are only reported). This refuses a ΔH converted without its `hamiltonian0.h5`, and selectors pointing at the wrong shell;
4. writes `removal_plan_schur.json` (an ordinary plan, reusable elsewhere) and `auto_removal_plan_report.json` (candidates, energies, couplings, the Hamiltonian used, every iteration) in `output_root`, and projects every structure with the plan.

Where the Hamiltonian comes from:

- `GenerateAimsToProjectedDeephData`: the representatives' own SCF runs (or their H0 with `output_rs_matrices_h0`), also with `source_run_dirs`. The plan job waits for their conversions.
- `GenerateOvlOnlyAimsToProjectedDeephData`: its runs stop before the SCF, so their Hamiltonian is H0: with `keep_h0=True` (default) it is in their conversions; with `keep_h0=False` (zero placeholder, never used) the representatives' runs are converted once more keeping H0 (`convert_h0_<name>`, under `output_root/deeph_h0`). FHI-aims never runs again.
- `GenerateProjectedDeephInputs`, `GenerateTwoStepProjectedDeephInputs` (existing DeepH root): the free-atom levels and basis types are not in a DeepH root, so give `aims_run_dirs` (a folder with one FHI-aims run per structure name, or a `{name: run folder}` mapping); representatives are chosen among the structures with a run.
- Without a flow: `hamilflow.projection.auto_removal_plan([{"name", "aims_dir", "deeph_dir"}, ...], tier=..., output_dir=...)` writes the plan and report; inspect them, then pass the plan file to any projection (`removal_plan=".../removal_plan_schur.json"`). `check_removal_plan(deeph_dir, plan)` checks any plan.

The plan job is named `projection_schur_auto_removal_plan`, so `set_run_config(name_filter="projection_schur", ...)` gives it the projection's worker. The second (truncation) stage still needs a user plan. On the projections_benchmark structures, `"core"` gives the hand-written core-only plan (≤ 4 meV on H0) and `"semicore"` proposes the hand-written Mo 4s/4p removal, but the H0 check drops Mo 4p (61 meV on the S 3s band, 6 meV without it) at the default tolerance. Errors on H0 are larger than on the SCF Hamiltonian (about 2× for MoS₂). See [examples/dft_workflows/aims_to_projected_deeph_auto_plan.py](examples/dft_workflows/aims_to_projected_deeph_auto_plan.py).

### Uncertainty quantification — `hamilflow.uncertainty`

Tools that estimate how uncertain an ensemble of DeepH predictions is, both on the Hamiltonian matrices and on the band structures, measured against DFT references. See [examples/uncertainty/](examples/uncertainty).

### Learning ΔH = H − H0

A patched FHI-aims (keyword `output_rs_matrices_h0`, before the species blocks of `control.in`) also writes H0, the Hamiltonian of the superposition of free-atom densities, computed before the SCF (`rs_hamiltonian0.*`). Models can then learn the smaller ΔH = H − H0 instead of H:

- **Conversion**: a run folder with both H and H0 is converted to `hamiltonian.h5` = ΔH and `hamiltonian0.h5` = H0 (`ConvertAimsToDeephConfig(h0="auto")`, the default; `h0="off"` ignores H0). Add `"output_rs_matrices_h0": ""` to the flow's `aims_kwargs` to get it, with `output_rs_matrices plain`: H0 in HDF5 is not supported, because deepx-dock 0.9.12 reads the HDF5 H0 file with its plain-text reader (the flows and the conversion stop with an error; `h0="off"` converts such runs by throwing H0 away). Convention for converted and projected data: `hamiltonian0.h5` next to `hamiltonian.h5` means the latter is ΔH. It does not hold in ensemble member folders, where `hamiltonian0.h5` is linked next to the predictions of any model.
- **Projection**: `hamiltonian0.h5` is projected with the same T(k) as ΔH, also in overlap-only mode. T(k) depends on S only, so projected ΔH + projected H0 = projected H, exactly.
- **Inference inputs**: `GenerateOvlOnlyAimsToProjectedDeephData` runs stop before the SCF, so their Hamiltonian is H0; with `keep_h0=True` (default) it is kept as `hamiltonian0.h5`, next to the zero `hamiltonian.h5` placeholder.
- **Training**: unchanged, the models learn `hamiltonian.h5` (ΔH).
- **Bands and uncertainty**: `BandUncertaintyCalculator(add_h0=True)`, `BandOptions(add_h0=True)` / `hamilflow-bands --add-h0` and `get_hamiltonian(..., add_h0=True)` add the folder's `hamiltonian0.h5` to the (predicted) ΔH before diagonalizing. Never implicit: a missing H0 is an error, and without `add_h0` a DFT reference or band-structure folder holding `hamiltonian0.h5` gets a warning (its Hamiltonian is probably ΔH). With `add_h0`, the aligned Hamiltonians written to `aligned_hamiltonian_dir` are ΔH − cS, with the structure's `hamiltonian0.h5` linked next to them. `link_ensemble_files` links `hamiltonian0.h5` from the inference inputs into the member folders. The matrix uncertainty, the rigid-shift alignment and the averaging need no H0: it cancels in the difference of two Hamiltonians of the same structure.

H0 needs an FHI-aims run (the `_stop` run is cheap, no SCF), so the two-centre overlap path, which skips FHI-aims, gives no H0: matrix-spread screening works on ΔH alone, band uncertainty needs the run.

### Supervised ensemble training — `hamilflow.training.supervisor`

Trains a k-fold DeepH ensemble through jobflow-remote with one submission, in rounds: each round runs
every member's `deeph-train` under a watchdog on a GPU worker, then a light supervise job decides from all
members' logs what each member does next. See
[examples/training/supervised_training.py](examples/training/supervised_training.py).

**Typical session**

```bash
python examples/training/supervised_training.py          # writes round 1 and submits the flow
hamilflow-train-supervisor status  CYCLE_DIR [--jobs]    # what each member is doing now, alerts, STOP files
hamilflow-train-supervisor review  CYCLE_DIR             # what is proposed per member, why, what changes
hamilflow-train-supervisor approve CYCLE_DIR [--set 1.patience=15 ...] [--edit]   # writes the next round, submits
hamilflow-train-supervisor stop    CYCLE_DIR [--member J]
hamilflow-train-supervisor summary CYCLE_DIR --infer-tomls infer_overrides.json
```

**Following a cycle.** `status` prints the round (N of `max_rounds`) and one line per member: what it is
doing now (queued, starting, training, stopping, stopped (walltime/…), done, given up), its run, the last
epoch (DeepH's number, which restarts at 1 after a new-optimizer restart, and in brackets the member's
lineage epochs), the val, LR scale and LR, seconds per epoch, the time left before the watchdog's walltime stop, and the
decision that put it in this round (or, while a proposal waits, what is proposed). Alerts, STOP and FINISH
files follow, then the commands for what can be done next. `--jobs` adds the jobflow-remote states, one
line per round, and the fix for a FAILED or REMOTE_ERROR job; `--json` the same as JSON. It reads the ends
of the current logs and the watchdog journals, and each member's chained logs once for its lineage epochs.

**The end of a cycle.** `summary` prints one line per member: its verdict in words (converged, stopped:
overfitting, max rounds reached, finished by the user, …), the rounds it trained, its epochs and best val,
and its final model (the run holding the lineage's best val, relative to the cycle); then each member's
settings per round, the first in full and only what changed after it (`r1 start: lr 0.001, patience 300, …
· r2 retune: patience 15, cooldown 7 · r3 resume`). `--json` is what `summary.json` holds.

**Reviewing a proposal.** `review` prints one line per member (proposed action, `*` if it needs your
approval, epochs, best val, LR scale, reductions, val/train and a val-loss sparkline), then for each member
where its next run starts (e.g. `from best of r1, NEW optimizer`) and only the settings that change
(`patience 120 → 25; cooldown 50 → 12; lr 0.002 (carried over)`), the evidence behind the decisions that
need approval (the overfit trend per LR stage, or a retune's onset and suggested patience), and
ready-to-copy commands. `review --member J` shows one member, `--json` the same as JSON, `--full` the raw
`proposal.toml` and the whole analysis report. `approve --set J.key=value` (repeatable, applied in order)
changes the proposal before approving: `action=resume|done|give_up` (resume fills in a plain resume from the
member's last run), `patience`, `cooldown`, `rtol`, `factor`, `lr`, `min_scale`, or a full train.toml path
(`process.train.scheduler.patience`). It is validated like `--edit` and saved to `proposal.toml`.

**Stopping.** Never `scancel` or `jf job cancel` a train job: jobflow then marks it FAILED and the chain
breaks. Use `hamilflow-train-supervisor stop` (it writes `STOP_ROUND` or `STOP_J`, obeyed within `poll_s`,
5 min). The run is then stopped cleanly and resumed in the next round. A `STOP_ROUND` waits for each
member's first `latest` checkpoint, so that no member is sent back to its round's start; `STOP_J` stops
member J at once. `finish` ends the cycle after the current round.

**Workers.** `train_worker` (GPU, runs `deeph-train`) and `supervise_worker` (light) are both required;
`graph_worker` (CPU, the graph job, see below) is optional.
The light worker runs on the login node: it must see the cycle dir, and the `jf runner` must stay up. Its
jobs only parse logs and write small TOML/JSON files, in seconds. DeepH lives in its own venv:
`train_command` is a template like `["bash", "-c", "source /path/deeph-venv/bin/activate && exec deeph-train
{toml}"]`, started with the hamilflow venv's `PYTHONPATH`, `PYTHONHOME` and `VIRTUAL_ENV` removed.

**Walltime.** No SLURM signal reaches the job under jobflow-remote. The watchdog's own timer, reading the
end time from SLURM, stops `deeph-train` `walltime_margin` (900 s) before the time limit. Give the train
jobs a time limit well above 900 s plus the start-up (graph loading and JIT take minutes). Keep
`latest_interval` small (default 10 epochs): a stop loses at most that many epochs.

**Policy.** Each action is `auto` (act), `ask` (end the round with a `proposal.toml`; `review`, then
`approve`) or `off`:

| action | default | `off` means |
|---|---|---|
| `resume` (walltime/stop: from `latest`, optimizer kept) | auto | the member is done |
| `stop_converged` | auto | keep training |
| `retune` (pooled patience/cooldown: from `best`, new optimizer, LR carried over) | ask | plain resume |
| `divergence` (val > 10 × best for 5 epochs: from `best` at half the LR) | ask | give up (resuming is pointless) |
| `stop_overfit` | ask | keep training |
| `finished_not_converged` (ended at min scale or `max_epoch`) | ask | done |

A non-finite loss always stops the run, whatever the policy; restarting it follows `divergence`.

**Retunes are pooled, at the end of a round.** No member stops the others: a live rule stops at most its own
member, and `STOP_ROUND` only comes from you. A member still at its initial LR well past its noise onset
(patience too large: it would only waste its GPU) stops itself, once per cycle; afterwards that rule only
alerts for it, so it cannot stop, resume and stop again every round. A first LR reduction while the loss
still clearly improves (patience too small) only alerts: the LR already dropped. At the end of the round the
retune is decided once for the ensemble, from the pooled suggestion, and only with a quorum: at least
`retune_quorum` (0.5) of the cycle's members past their noise onset, so one difficult fold cannot retune
the others. It is due when a member trained this round has a patience off the suggestion by more than
`retune_threshold` (50 %), or is at its initial LR past its onset; it then applies to every member **whose
current schedule is still at its first LR** (one schedule for the ensemble). Once a schedule has reduced the
LR the pooled suggestion leaves it alone, and a different suggested `rtol` alone is no reason to retune.

**The graph.** Before round 1's members start, one job builds the DeepH graph of `inputs_dir` (DeepH builds
it on the CPU only: `device = "cpu"`, `only_save_graph`, through `train_command`) into
`<inputs_dir>/graph/<dataset_name>.train-<graph_type>.<storage_type>.pt`; every member then reuses it
instead of building it on its GPU node. Give it a CPU partition: `graph_worker` (default: the train
worker) and `resources_graph` (default: the train resources). It is skipped when that graph exists and
matches the manifest written next to it (`*.hamilflow.json`: the graph settings and the size and
modification time of each structure's files). DeepH would train on an existing graph whatever the data is
now, so `make()` refuses a graph built from other data (e.g. an AL cycle that added structures under the
same `dataset_name`: give each cycle its own) and a graph without a manifest (`adopt_existing_graph=True`
records the current data as its manifest, if you know it matches). `build_graph=False` leaves the graph
to DeepH. `inputs_dir` must be absolute; the data may be reached through a symlink or copied elsewhere
(`rsync -a`): only the settings and the files are compared. Give the graph job its own CPU resources with
`graph_worker` (`make()` refuses a `graph_worker` without `resources_graph`). If the graph job fails, the
members wait: fix the cause, then `jf job rerun <id>` (its output is in `CYCLE_DIR/graph_build/`). The
graph is built in a private folder (`<inputs_dir>/graph/.build-<token>/`, its `dft` a symlink to the real
one) and moved into place, the `.pt` last, only while the build still holds `<graph file>.lock`: a
published graph is always complete and described by its own manifest, whatever overlaps. The lock (host,
pid, a token, start time, touched every minute) only keeps two cycles from building the same graph twice: a
lock left by a killed job (walltime, node failure) is taken over once it is 10 minutes old, or at once on
the same node, so a rerun needs no cleanup, and the private folders of killed builds are deleted once that
old. A publish killed before its manifest leaves a `*.hamilflow.pending` marker: the next graph job builds
the graph again (it is never offered for adoption).

**Convergence and floors.** Scales are relative to the cycle's first initial LR. A member is converged when
its last `conv_stages` (2) completed reduced-LR stages each improved the best val by less than `conv_tol`
(2 %), **or** when its scale is ≤ `done_scale`. The training floor `min_scale` is read from your
`min_learning_rate_scale` and kept through every retune and restart.

> **Note:** the default `done_scale = 1e-3` stops members well before DeepH's own floor
> (`min_learning_rate_scale`, e.g. 1e-7). Lower it to train further down, or raise it to stop earlier.

**Resumes.** A plain resume loads `latest` with the optimizer kept, so the epoch numbers continue. A retune
or a divergence restart loads `best` with a new optimizer and the LR carried over, so the epochs restart at
1. Epochs the resumed model does not descend from (after the loaded checkpoint, or a crashed run started
again) are dead branches: the analysis leaves them out and the reports say so ("left out").

**Files.**

```
CYCLE_DIR/
  dataset_split_J.json
  graph_build/{build_graph.toml, build_graph.out, outputs/}     the graph job (round 1)
  train_J/train_rN.toml, train_J/outputs_rN/<timestamp>/{deepx.log, model/}
  supervisor/state.json                       the single source of truth (written atomically)
  supervisor/round_N/{report.txt, decision.json, proposal.toml, watchdog_J.log, alerts/, STOP_*}
  supervisor/summary.json, supervisor/FINISH
```

Do not edit `state.json` by hand while a round runs: the supervise job owns it; use the CLI.

**Recovery.** `status --jobs` shows the jobflow-remote states. A FAILED supervise job: fix the cause, then
`jf job rerun <id>`; it decides the round again, once. A REMOTE_ERROR job (files not transferred):
`jf job retry <id>`. A failed `approve` restores the state and can be run again. If `approve` was interrupted
during or before the submission, `approve --resubmit` submits the round again, after checking in the DB that
no job of that round exists.

**Inference.** `summary --infer-tomls overrides.json` writes `train_J/infer/infer.toml` for each member,
from the run holding the lineage's best validation loss, or failing that, the latest run with a complete
`best` checkpoint.

**Next AL cycle.** A new cycle starts fresh chains. Members of a supervised cycle end in different rounds,
so warm-start from each member's final run: `make(cycle_dir, continue_from=warm_start_from(previous_cycle_dir))`
(best params, new optimizer, new training data). `make(cycle_dir, previous_cycle_dir=..., previous_round=N)`
only works when every member ended in round N.

### Other utilities

- `hamilflow.band_structures`: k-path setup, band calculation and plotting, gap and shift analysis.
- `hamilflow.training`: writes DeepH training and inference TOML configs from dataclasses; analyzes training logs (LR reductions, convergence, `patience` and `cooldown` suggestions). Supervised training: see above.

## Testing

```bash
pip install -e .[test]
pytest
```

The suite takes about 15 seconds and little memory: it builds small synthetic structures on the fly (see
`tests/conftest.py`), so it needs no DFT data, no FHI-aims and no GPU. `tests/` mirrors the package.

```bash
pytest tests/projection                  # one part of the package
pytest -m "not slow"                     # skip the slowest tests
pytest --cov=hamilflow --cov-report=term # with coverage
```

Tests that need a GPU are marked `gpu` and skipped when none is available. GitHub Actions runs `ruff check .` and
`pytest` on every push; its runners have no GPU, so the GPU code paths have to be checked by hand on a machine with one.
`dft_workflows` is only lightly tested so far.
