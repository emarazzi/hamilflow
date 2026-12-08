"""FHI-aims -> DeepH -> projected DeepH inputs, with an automatic Schur removal plan (jobflow-remote).

Same chain as ``aims_to_projected_deeph.py``, but the stage-1 (Schur) removal
plan is made by the flow instead of being read from ``removal_plan_schur.json``
(``AutoRemovalPlanConfig``, see the README):

    aims_static_<name> -> collect_<name> -> convert_<name>       every structure, as usual
    -> projection_schur_auto_removal_plan                        once, after the conversions of a few
                                                                 representative structures: propose the
                                                                 plan from their free-atom levels, check
                                                                 it on their Hamiltonian (H0 if converted,
                                                                 else the SCF H), drop shells that fail,
                                                                 write it to AUTO_PLAN_DIR
    -> projection_schur_<name>                                   waits for its conversion and the plan
    -> projection_truncate_<name>                                user plan, as usual

The representatives are the fewest, smallest structures that together contain
every element of the dataset. The written ``AUTO_PLAN_DIR/removal_plan_schur.json``
is an ordinary plan: reuse it for later batches of the same dataset
(``removal_plan=<that file>``), and read ``auto_removal_plan_report.json`` next
to it to see what was proposed, the checked errors and which shells were dropped.
To make the plan for data that is already converted, see
``projection/auto_removal_plan.py``.

Before running, edit the "User settings" section below.

Run with:  python aims_to_projected_deeph_auto_plan.py
"""

from pathlib import Path

from jobflow_remote import set_run_config, submit_flow

from hamilflow.dft_workflows.flows_base import (
    AutoRemovalPlanConfig,
    ConvertAimsToDeephConfig,
    GenerateAimsDFTData,
    ProjectDeephInputsConfig,
)
from hamilflow.dft_workflows.flows_core import GenerateAimsToProjectedDeephData

# --- User settings -----------------------------------------------------------
WORKDIR = Path("/path/to/your/work/folder")
STRUCTURES_FILE = WORKDIR / "structures.extxyz"
TRUNCATE_REMOVAL_PLAN = WORKDIR / "removal_plan_truncate.json"
AUTO_PLAN_DIR = WORKDIR / "auto_removal_plan"  # plan and report

# "core": fully occupied free-atom shells more than 64 eV below the atom's
# highest occupied level (e.g. Mo keeps 4s/4p); "semicore": 25 eV (Mo 4s/4p
# removed too); or a cutoff in eV.
TIER = "core"
TOLERANCE_MEV = 10.0  # largest allowed band error of the reduced H0 (see the README)

KPOINTS_SETTINGS = {"kspacing": 0.16, "vacuum_gap": 8.3}

SLURM_ACCOUNT = "your_account"
JOBFLOW_PROJECT = "your_project"
PRE_RUN = "source /path/to/your/venv/bin/activate"
# -----------------------------------------------------------------------------

aims_dft = GenerateAimsDFTData(
    structures_path=STRUCTURES_FILE,
    aims_kwargs={
        "species_dir": "tight",
        "density_update_method": "density_matrix",
        "output_rs_matrices": "plain",  # required: writes the real-space H and S
        "occupation_type": "gaussian 0.01",
        "sc_accuracy_etot": "1.0e-07 eV",
        "sc_accuracy_rho": 1.0e-5,
        "use_local_index": "false",
        "KS_method": "parallel",
        "collect_eigenvectors": "false",
    },
    user_kpoints_settings=KPOINTS_SETTINGS,
    collected_runs_root=WORKDIR / "aims_output",
    aims_to_deeph_config=ConvertAimsToDeephConfig(output_dir=WORKDIR / "deeph_full"),
)

schur_config = ProjectDeephInputsConfig(
    output_root=WORKDIR / "deeph_projected_schur",
    removal_plan=AutoRemovalPlanConfig(
        output_root=AUTO_PLAN_DIR,
        tier=TIER,
        tolerance_meV=TOLERANCE_MEV,
        # representatives=["name_a", "name_b"],  # to choose them yourself
    ),
    reduction_mode="schur",
)

truncate_config = ProjectDeephInputsConfig(
    output_root=WORKDIR / "deeph_projected_truncated",
    removal_plan=TRUNCATE_REMOVAL_PLAN,
    reduction_mode="truncate",
)

flow = GenerateAimsToProjectedDeephData(
    dft_data_flow=aims_dft,
    projection_config=schur_config,
    second_projection_config=truncate_config,
).make()

# --- Per-job SLURM resources (matched on the job-name prefix) -----------------
resources_aims = {"nodes": 1, "ntasks": 64, "partition": "your_partition",
                  "time": "12:00:00", "account": SLURM_ACCOUNT}
flow = set_run_config(flow, name_filter="aims_static_", worker="submit",
                      resources=resources_aims, dynamic=False)

resources_conv = {"nodes": 1, "ntasks": 1, "cpus_per_task": 1, "mem": "30G",
                  "partition": "your_partition", "time": "00:40:00", "account": SLURM_ACCOUNT}
flow = set_run_config(flow, name_filter="convert_", worker="submit", resources=resources_conv)

# Also matches projection_schur_auto_removal_plan: small dense eigensolves of the
# representatives, but not login-node light, so it must not run on the "shell" worker.
resources_schur = {"nodes": 1, "ntasks": 1, "cpus_per_task": 32, "mem": "60G",
                   "partition": "your_partition", "time": "02:00:00", "account": SLURM_ACCOUNT}
flow = set_run_config(flow, name_filter="projection_schur", worker="submit", resources=resources_schur)

resources_trunc = {"nodes": 1, "ntasks": 1, "cpus_per_task": 8, "mem": "60G",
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
