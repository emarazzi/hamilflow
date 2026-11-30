"""Overlap-only FHI-aims -> DeepH -> projected DeepH inputs workflow (jobflow-remote).

Same chain as ``aims_to_projected_deeph.py``, but only the overlap matrix S is
needed, e.g. to run DeepH inference on new structures (the model predicts H,
but still needs S in the projected basis). Compared with the full workflow:

  * AIMS stops right after writing the real-space matrices and the SCF
    criteria are loose (S does not depend on the density), so runs are short;
  * the converted ``hamiltonian.h5`` keeps its layout but is filled with zeros
    (``dummy_hamiltonian`` is forced by the flow);
  * the projections act on S only (``overlap_only=True``), and each stage
    writes a dummy ``hamiltonian.h5`` (``write_dummy_hamiltonian=True``),
    since the next stage reads the structure metadata from it.
  * with ``keep_h0=True`` (default) the run's Hamiltonian, which is H0 (the run
    stops before the SCF; patched FHI-aims, see the README), is kept as
    ``hamiltonian0.h5`` and projected with S: models trained on Delta H = H - H0
    need it to turn their predictions into H (``add_h0=True`` in the band
    uncertainty). Set ``KEEP_H0 = False`` for models trained on H.

Before running, edit the "User settings" section below (see
``aims_to_projected_deeph.py`` for the removal-plan format).

Run with:  python aims_overlap_only_to_projected_deeph.py
"""

from pathlib import Path

from jobflow_remote import set_run_config, submit_flow

from hamilflow.dft_workflows.flows_base import (
    ConvertAimsToDeephConfig,
    ProjectDeephInputsConfig,
)
from hamilflow.dft_workflows.flows_core import GenerateOvlOnlyAimsToProjectedDeephData

# --- User settings -----------------------------------------------------------
KEEP_H0 = True  # keep the runs' H0 for models trained on Delta H (see above)
WORKDIR = Path("/path/to/your/work/folder")
STRUCTURES_FILE = WORKDIR / "structures.extxyz"
SCHUR_REMOVAL_PLAN = WORKDIR / "removal_plan_schur.json"
TRUNCATE_REMOVAL_PLAN = WORKDIR / "removal_plan_truncate.json"

# K-points of the AIMS runs.
# "kspacing": uniform linear spacing in 1/Å (2π included), k_i = ceil(|b_i| / kspacing),
# so bulk, slabs, wires and molecules get the same density along their periodic axes.
# "vacuum_gap" (Å, default 8.3): k_i = 1 along every axis with a gap larger than this
# (slabs, wires, molecules in a box); None turns the detection off. Other options:
# {"reciprocal_density": 1000}, {"grid_density": 1000} (both accept "vacuum_gap" too)
# or {"k_grid": [6, 6, 1]}.
KPOINTS_SETTINGS = {"kspacing": 0.16, "vacuum_gap": 8.3}
FORCE_2D = False  # True forces k_z = 1 on top of the vacuum detection
# True: ignore KPOINTS_SETTINGS and use, for each structure, the grid stored in
# its frame of STRUCTURES_FILE as info["k_grid"], e.g. written with
# ``atoms.info["k_grid"] = [6, 6, 1]`` before ``ase.io.write(..., format="extxyz")``.
# Every frame must carry one. FORCE_2D still applies on top of it.
KGRID_FROM_STRUCTURES = False

SLURM_ACCOUNT = "your_account"
JOBFLOW_PROJECT = "your_project"
PRE_RUN = "source /path/to/your/venv/bin/activate"
# -----------------------------------------------------------------------------

convert_config = ConvertAimsToDeephConfig(output_dir=WORKDIR / "deeph_full_ovl")

# K-point arguments of the AIMS runs (see KGRID_FROM_STRUCTURES).
kpoints = (
    {"kgrid_from_structure": True}
    if KGRID_FROM_STRUCTURES
    else {"user_kpoints_settings": KPOINTS_SETTINGS}
)

# n_workers=None: automatic. For Schur, one worker using all cores in BLAS when
# many orbitals (>= 128) are removed, otherwise one worker per core.
# The projections need no k-points: by default each structure is projected on the
# smallest grid that tells its stored R vectors apart, max(R) - min(R) + 1 per
# direction. Passing kgrid, user_kpoints_settings or kgrid_from_structure here
# overrides it: that grid is used as given, with a warning (a grid coarser than the
# span mixes the blocks of different R in the output).
schur_config = ProjectDeephInputsConfig(
    output_root=WORKDIR / "deeph_projected_schur_ovl",
    removal_plan=SCHUR_REMOVAL_PLAN,
    reduction_mode="schur",
    overlap_only=True,
    write_dummy_hamiltonian=True,
    n_workers=None,
)

truncate_config = ProjectDeephInputsConfig(
    output_root=WORKDIR / "deeph_projected_truncated_ovl",
    removal_plan=TRUNCATE_REMOVAL_PLAN,
    reduction_mode="truncate",
    overlap_only=True,
    write_dummy_hamiltonian=True,
    n_workers=None,
)

maker = GenerateOvlOnlyAimsToProjectedDeephData(
    structures_path=STRUCTURES_FILE,
    aims_kwargs={
        "species_dir": "tight",
        "density_update_method": "density_matrix",
        "output_rs_matrices": "plain",
        "occupation_type": "gaussian 0.01",
        "use_local_index": "false",
        "KS_method": "parallel",
        "collect_eigenvectors": "false",
        # Only S matters: no MBD and loose SCF criteria. The flow adds
        # output_rs_matrices_stop to stop AIMS once the matrices are written.
        "sc_accuracy_etot": "1.0e-03 eV",
        "sc_accuracy_rho": 1.0e-2,
    },
    **kpoints,
    force_2d=FORCE_2D,
    collected_runs_root=WORKDIR / "aims_output_ovl",
    aims_to_deeph_config=convert_config,
    keep_h0=KEEP_H0,
    projection_config=schur_config,
    second_projection_config=truncate_config,
)
flow = maker.make()

# --- Per-job SLURM resources (matched on the job-name prefix) -----------------
# AIMS: same parallel layout as a full run, much shorter wall time.
resources_aims = {"nodes": 1, "ntasks": 128, "mem": 0, "partition": "your_partition",
                  "time": "02:00:00", "account": SLURM_ACCOUNT}
flow = set_run_config(flow, name_filter="aims_static_", worker="submit",
                      resources=resources_aims, dynamic=False)

resources_conv = {"nodes": 1, "ntasks": 1, "cpus_per_task": 1, "mem": "30G",
                  "partition": "your_partition", "time": "00:40:00", "account": SLURM_ACCOUNT}
flow = set_run_config(flow, name_filter="convert_", worker="submit", resources=resources_conv)

# Schur on S only: about half the work and memory of the full run.
resources_schur = {"nodes": 1, "ntasks": 1, "cpus_per_task": 32, "mem": "40G",
                   "partition": "your_partition", "time": "01:00:00", "account": SLURM_ACCOUNT}
flow = set_run_config(flow, name_filter="projection_schur", worker="submit", resources=resources_schur)

resources_trunc = {"nodes": 1, "ntasks": 1, "cpus_per_task": 8, "mem": "30G",
                   "partition": "your_partition", "time": "00:10:00", "account": SLURM_ACCOUNT}
flow = set_run_config(flow, name_filter="projection_trunc", worker="submit", resources=resources_trunc)

# Jobs without their own run config (the light collect_ jobs) go to the
# default worker, here a local "shell" worker.
submit_flow(
    flow,
    worker="shell",
    exec_config={"pre_run": PRE_RUN},
    project=JOBFLOW_PROJECT,
)
