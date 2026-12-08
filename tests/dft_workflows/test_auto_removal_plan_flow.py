"""
Construction of the flows with an automatic stage-1 removal plan (``AutoRemovalPlanConfig``): job graph,
references and errors. Nothing runs here; the mocked end-to-end runs are in test_aims_pipeline.py.
"""

import json

import h5py
import numpy as np
import pytest
from ase.build import bulk
from ase.io import write
from jobflow import OutputReference

from hamilflow.dft_workflows import (
    AutoRemovalPlanConfig,
    ConvertAimsToDeephConfig,
    GenerateAimsDFTData,
    GenerateAimsToProjectedDeephData,
    GenerateOvlOnlyAimsToProjectedDeephData,
    GenerateProjectedDeephInputs,
    ProjectDeephInputsConfig,
    ProjectionRemovalPlanConfig,
)
from hamilflow.dft_workflows.jobs import AUTO_REMOVAL_PLAN_JOB_NAME

USER_PLAN = {"rules": [{"target_elements": ["Si"], "remove_shells": ["1s"]}]}


@pytest.fixture
def trajectory(tmp_path):
    """Si (2 atoms), SiC (2 atoms), C (diamond, 2 atoms): SiC alone contains every element."""
    frames = [bulk("Si"), bulk("SiC", "zincblende", a=4.36), bulk("C")]
    for i, atoms in enumerate(frames):
        atoms.info["index"] = i
    path = tmp_path / "frames.extxyz"
    write(path, frames, format="extxyz")
    return path


def _dft(tmp_path, trajectory, **kwargs):
    return GenerateAimsDFTData(
        structures_path=trajectory,
        aims_kwargs={"output_rs_matrices_h0": ""},
        kgrid=(3, 3, 3),
        collected_runs_root=tmp_path / "aims",
        aims_to_deeph_config=ConvertAimsToDeephConfig(output_dir=tmp_path / "deeph"),
        **kwargs,
    )


def _auto(tmp_path, **kwargs):
    return AutoRemovalPlanConfig(output_root=tmp_path / "auto", **kwargs)


def _schur(tmp_path, removal_plan, **kwargs):
    return ProjectDeephInputsConfig(output_root=tmp_path / "schur", removal_plan=removal_plan, **kwargs)


def _jobs(flow):
    return {job.name: job for job, _ in flow.iterflow()}


def test_scf_flow_checks_on_the_representatives_own_conversions(tmp_path, trajectory):
    flow = GenerateAimsToProjectedDeephData(
        dft_data_flow=_dft(tmp_path, trajectory), projection_config=_schur(tmp_path, _auto(tmp_path, tier="semicore"))
    ).make()
    jobs = _jobs(flow)
    # they have a usable Hamiltonian (H0 here, the SCF H otherwise): no extra run
    assert not any("_h0_" in n for n in jobs)
    plan_job = jobs[AUTO_REMOVAL_PLAN_JOB_NAME]
    assert plan_job.name.startswith("projection_schur")  # gets the projections' run config
    kwargs = plan_job.function_kwargs
    assert kwargs["tier"] == "semicore" and kwargs["elements"] == ["C", "Si"]
    assert kwargs["output_dir"] == str(tmp_path / "auto")
    # SiC (frame 1) is the only representative
    (rep,) = kwargs["representatives"]
    assert isinstance(rep, OutputReference) and rep.uuid == jobs["convert_1"].uuid

    for n in ("0", "1", "2"):
        plan = jobs[f"projection_schur_{n}"].function_kwargs["removal_plan"]
        assert isinstance(plan, OutputReference)
        assert plan.uuid == plan_job.uuid and plan.attributes == (("i", "removal_plan"),)
    assert flow.output["auto_removal_plan"].uuid == plan_job.uuid
    assert [f.name for f in flow.jobs] == ["0", "1", "2", "auto_removal_plan"]


def test_placeholder_conversions_are_converted_again_keeping_h0(tmp_path, trajectory):
    """Overlap-only runs with keep_h0=False: the representative's stop run is converted once more, keeping H0."""
    flow = GenerateOvlOnlyAimsToProjectedDeephData(
        projection_config=_schur(tmp_path, _auto(tmp_path), overlap_only=True, write_dummy_hamiltonian=True),
        structures_path=trajectory,
        kgrid=(3, 3, 3),
        collected_runs_root=tmp_path / "aims",
        aims_to_deeph_config=ConvertAimsToDeephConfig(output_dir=tmp_path / "deeph"),
        keep_h0=False,
    ).make()
    jobs = _jobs(flow)
    # no FHI-aims run again: one extra conversion of the representative (SiC, frame 1)
    assert {n for n in jobs if "_h0_" in n} == {"convert_h0_1"}
    kwargs = jobs["convert_h0_1"].function_kwargs
    assert kwargs["dummy_hamiltonian"] is True and kwargs["keep_h0"] is True
    assert kwargs["output_dir"] == tmp_path / "auto" / "deeph_h0"
    assert kwargs["collection_output"].uuid == jobs["collect_1"].uuid
    # after the structure's own conversion, which unzips and re-zips the same run folder
    assert kwargs["upstream_output"].uuid == jobs["convert_1"].uuid
    assert jobs["convert_1"].function_kwargs["keep_h0"] is False  # the flow's own conversions are unchanged
    (rep,) = jobs[AUTO_REMOVAL_PLAN_JOB_NAME].function_kwargs["representatives"]
    assert rep.uuid == jobs["convert_h0_1"].uuid


def test_user_plan_flow_is_unchanged(tmp_path, trajectory):
    flow = GenerateAimsToProjectedDeephData(
        dft_data_flow=_dft(tmp_path, trajectory), projection_config=_schur(tmp_path, USER_PLAN)
    ).make()
    jobs = _jobs(flow)
    assert AUTO_REMOVAL_PLAN_JOB_NAME not in jobs and not any("_h0_" in n for n in jobs)
    assert all(jobs[f"projection_schur_{n}"].function_kwargs["removal_plan"] == USER_PLAN for n in ("0", "1", "2"))
    assert flow.output["auto_removal_plan"] is None
    assert [f.name for f in flow.jobs] == ["0", "1", "2"]


def test_representatives_override_and_auto_options_reach_the_job(tmp_path, trajectory):
    auto = _auto(tmp_path, representatives=["0", "2"], tolerance_meV=5.0, window_factor=0.5, n_kpoints=2,
                 kpoints=[[0, 0, 0], [0.5, 0, 0]], tier=40.0)
    jobs = _jobs(GenerateAimsToProjectedDeephData(
        dft_data_flow=_dft(tmp_path, trajectory), projection_config=_schur(tmp_path, auto)
    ).make())
    kwargs = jobs[AUTO_REMOVAL_PLAN_JOB_NAME].function_kwargs
    assert [rep.uuid for rep in kwargs["representatives"]] == [jobs["convert_0"].uuid, jobs["convert_2"].uuid]
    assert (kwargs["tier"], kwargs["tolerance_meV"], kwargs["window_factor"], kwargs["n_kpoints"]) == (40.0, 5.0, 0.5, 2)
    assert kwargs["kpoints"] == [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]


def test_representatives_only_cover_the_projected_structures(tmp_path, trajectory):
    """Structures outside projection_config.structure_pattern are not projected, so their elements do not count."""
    jobs = _jobs(GenerateAimsToProjectedDeephData(
        dft_data_flow=_dft(tmp_path, trajectory),
        projection_config=_schur(tmp_path, _auto(tmp_path), structure_pattern="0"),
    ).make())
    (rep,) = jobs[AUTO_REMOVAL_PLAN_JOB_NAME].function_kwargs["representatives"]
    assert rep.uuid == jobs["convert_0"].uuid
    assert jobs[AUTO_REMOVAL_PLAN_JOB_NAME].function_kwargs["elements"] == ["Si"]


def test_overlap_only_flow_reuses_its_own_runs(tmp_path, trajectory):
    flow = GenerateOvlOnlyAimsToProjectedDeephData(
        projection_config=_schur(tmp_path, _auto(tmp_path), overlap_only=True, write_dummy_hamiltonian=True),
        structures_path=trajectory,
        kgrid=(3, 3, 3),
        collected_runs_root=tmp_path / "aims",
        aims_to_deeph_config=ConvertAimsToDeephConfig(output_dir=tmp_path / "deeph"),
    ).make()
    jobs = _jobs(flow)
    assert not any("_h0_" in n for n in jobs)
    (rep,) = jobs[AUTO_REMOVAL_PLAN_JOB_NAME].function_kwargs["representatives"]
    assert rep.uuid == jobs["convert_1"].uuid
    assert jobs["convert_1"].function_kwargs["keep_h0"] is True
    plan = jobs["projection_schur_0"].function_kwargs["removal_plan"]
    assert plan.uuid == jobs[AUTO_REMOVAL_PLAN_JOB_NAME].uuid


def test_collected_placeholder_runs_are_converted_again(tmp_path):
    run = tmp_path / "runs" / "si"
    run.mkdir(parents=True)
    (run / "geometry.in").write_text("atom 0 0 0 Si\n")
    jobs = _jobs(GenerateOvlOnlyAimsToProjectedDeephData(
        projection_config=_schur(tmp_path, _auto(tmp_path), overlap_only=True),
        source_run_dirs=[run],
        aims_maker=None,
        collected_runs_root=tmp_path / "collected",
        aims_to_deeph_config=ConvertAimsToDeephConfig(output_dir=tmp_path / "deeph"),
        keep_h0=False,
    ).make())
    assert jobs["convert_h0_si"].function_kwargs["upstream_output"].uuid == jobs["convert_si"].uuid


def _collect_only_dft(tmp_path, with_h0=False):
    run_dirs = []
    for name, species in (("si_run", ["Si", "Si"]), ("sic_run", ["Si", "C"])):
        run = tmp_path / "runs" / name
        run.mkdir(parents=True)
        (run / "geometry.in").write_text("".join(f"atom 0 0 {i} {sp}\n" for i, sp in enumerate(species)))
        if with_h0:
            (run / "rs_hamiltonian0.out").write_text("")
        run_dirs.append(run)
    return GenerateAimsDFTData(
        aims_maker=None,
        source_run_dirs=run_dirs,
        collected_runs_root=tmp_path / "aims",
        aims_to_deeph_config=ConvertAimsToDeephConfig(output_dir=tmp_path / "deeph"),
    )


@pytest.mark.parametrize("with_h0", [True, False])
def test_collect_only_flow_reuses_the_collected_runs(tmp_path, with_h0):
    """With or without H0 in the runs: the check takes H0 if converted, else the SCF H; no extra run."""
    jobs = _jobs(GenerateAimsToProjectedDeephData(
        dft_data_flow=_collect_only_dft(tmp_path, with_h0), projection_config=_schur(tmp_path, _auto(tmp_path))
    ).make())
    assert not any("_h0_" in n for n in jobs)
    (rep,) = jobs[AUTO_REMOVAL_PLAN_JOB_NAME].function_kwargs["representatives"]
    assert rep.uuid == jobs["convert_sic_run"].uuid


@pytest.mark.parametrize(
    ("first", "second", "match"),
    [
        ("auto", "auto", "stage-1"),
        ("auto_truncate", None, "reduction_mode"),
        ("in_config", None, "ProjectionRemovalPlanConfig"),
        ("in_override", None, "ProjectionRemovalPlanConfig"),
        (None, "in_config", "ProjectionRemovalPlanConfig"),
    ],
)
def test_unsupported_uses_are_rejected(tmp_path, trajectory, first, second, match):
    auto = _auto(tmp_path)
    plans = {
        None: USER_PLAN,
        "auto": auto,
        "in_config": ProjectionRemovalPlanConfig(default_plan=auto),
        "in_override": ProjectionRemovalPlanConfig(default_plan=USER_PLAN, per_structure={"0": auto}),
    }
    first_config = (
        _schur(tmp_path, auto, reduction_mode="truncate") if first == "auto_truncate" else _schur(tmp_path, plans[first])
    )
    second_config = None if second is None else ProjectDeephInputsConfig(
        output_root=tmp_path / "trunc", removal_plan=plans[second], reduction_mode="truncate"
    )
    with pytest.raises(ValueError, match=match):
        GenerateAimsToProjectedDeephData(
            dft_data_flow=_dft(tmp_path, trajectory), projection_config=first_config,
            second_projection_config=second_config,
        ).make()


def test_aims_flows_reject_aims_run_dirs(tmp_path, trajectory):
    with pytest.raises(ValueError, match="aims_run_dirs"):
        GenerateAimsToProjectedDeephData(
            dft_data_flow=_dft(tmp_path, trajectory),
            projection_config=_schur(tmp_path, _auto(tmp_path, aims_run_dirs=tmp_path / "runs")),
        ).make()


@pytest.mark.parametrize(
    "kwargs",
    [{"tier": "valence"}, {"tier": -5.0}, {"tolerance_meV": 0}, {"window_factor": -1}, {"n_kpoints": 0},
     {"kpoints": [[0, 0]]}, {"representatives": "SiC"}, {"representatives": []}],
)
def test_auto_config_validates_its_options(tmp_path, kwargs):
    with pytest.raises((ValueError, TypeError)):
        _auto(tmp_path, **kwargs)


def test_auto_config_normalizes_lists_to_tuples(tmp_path):
    auto = _auto(tmp_path, kpoints=[[0, 0, 0]], representatives=["a", "b"])
    assert auto.kpoints == ((0.0, 0.0, 0.0),) and auto.representatives == ("a", "b")


# --- projection-only flows, from an existing DeepH root ------------------------------------------------------------


def _deeph_root(tmp_path, runs=("si", "sic")):
    """A DeepH root with Si, SiC and C structures (info.json only) and FHI-aims run folders for ``runs``."""
    maps = {"si": {"Si": [0, 0, 1]}, "sic": {"Si": [0, 0, 1], "C": [0, 1]}, "c": {"C": [0, 1]}}
    for name, orbital_map in maps.items():
        d = tmp_path / "deeph" / name
        d.mkdir(parents=True)
        n_orb = sum(2 * sum(2 * l + 1 for l in ls) for ls in orbital_map.values())
        (d / "info.json").write_text(json.dumps({"elements_orbital_map": orbital_map, "orbits_quantity": n_orb}))
        with h5py.File(d / "hamiltonian.h5", "w") as f:
            f["entries"] = np.ones(4)
    for name in runs:
        run = tmp_path / "aims_runs" / name
        run.mkdir(parents=True)
        for f in ("aims.out", "basis-indices.out.gz", "geometry.in"):
            (run / f).write_text("")
    return tmp_path / "deeph"


@pytest.mark.parametrize("as_mapping", [False, True])
def test_projection_only_flow_makes_the_plan_from_the_given_runs(tmp_path, as_mapping):
    root = _deeph_root(tmp_path)
    runs = {"si": tmp_path / "aims_runs" / "si", "sic": tmp_path / "aims_runs" / "sic"} if as_mapping else (
        tmp_path / "aims_runs"
    )
    flow = GenerateProjectedDeephInputs(
        deeph_inputs_root=root, projection_config=_schur(tmp_path, _auto(tmp_path, aims_run_dirs=runs))
    ).make()
    jobs = _jobs(flow)
    kwargs = jobs[AUTO_REMOVAL_PLAN_JOB_NAME].function_kwargs
    assert kwargs["representatives"] == [
        {"structure_name": "sic", "input_dir": str(tmp_path / "aims_runs" / "sic"), "deeph_dir": str(root / "sic")}
    ]
    assert kwargs["elements"] == ["C", "Si"]
    for n in ("c", "si", "sic"):
        assert jobs[f"projection_schur_{n}"].function_kwargs["removal_plan"].uuid == jobs[AUTO_REMOVAL_PLAN_JOB_NAME].uuid
    assert flow.output["auto_removal_plan"] is not None


def test_two_step_flow_makes_the_first_plan(tmp_path):
    from hamilflow.dft_workflows import GenerateTwoStepProjectedDeephInputs

    root = _deeph_root(tmp_path)
    flow = GenerateTwoStepProjectedDeephInputs(
        deeph_inputs_root=root,
        first_projection_config=_schur(tmp_path, _auto(tmp_path, aims_run_dirs=tmp_path / "aims_runs")),
        second_projection_config=ProjectDeephInputsConfig(output_root=tmp_path / "trunc", removal_plan=USER_PLAN,
                                                          reduction_mode="truncate"),
    ).make()
    jobs = _jobs(flow)
    assert jobs["projection_schur_c"].function_kwargs["removal_plan"].uuid == jobs[AUTO_REMOVAL_PLAN_JOB_NAME].uuid
    assert jobs["projection_truncate_c"].function_kwargs["removal_plan"] == USER_PLAN


def test_projection_only_flow_needs_the_runs(tmp_path):
    root = _deeph_root(tmp_path)
    with pytest.raises(ValueError, match="aims_run_dirs="):
        GenerateProjectedDeephInputs(deeph_inputs_root=root, projection_config=_schur(tmp_path, _auto(tmp_path))).make()
    # runs of Si only: C is not covered
    with pytest.raises(ValueError, match=r"do not contain \['C'\]"):
        GenerateProjectedDeephInputs(
            deeph_inputs_root=root,
            projection_config=_schur(tmp_path, _auto(tmp_path, aims_run_dirs={"si": tmp_path / "aims_runs" / "si"})),
        ).make()


def test_projection_only_flow_checks_the_run_files(tmp_path):
    root = _deeph_root(tmp_path)
    (tmp_path / "aims_runs" / "sic" / "basis-indices.out.gz").unlink()
    with pytest.raises(ValueError, match="no basis-indices.out"):
        GenerateProjectedDeephInputs(
            deeph_inputs_root=root,
            projection_config=_schur(tmp_path, _auto(tmp_path, aims_run_dirs=tmp_path / "aims_runs")),
        ).make()


@pytest.mark.slow
@pytest.mark.integration
def test_projection_only_flow_runs_with_the_auto_plan(tmp_path, make_synthetic_structure, fake_aims_run):
    """The synthetic structure (decoupled Mo core) with fake FHI-aims files: the Mo 1s is folded out."""
    from jobflow.managers.local import run_locally

    root = tmp_path / "deeph"
    make_synthetic_structure("deeph/cell", core_level=-20000.0)
    runs = tmp_path / "runs"
    fake_aims_run(runs / "cell")
    flow = GenerateProjectedDeephInputs(
        deeph_inputs_root=root,
        projection_config=_schur(tmp_path, _auto(tmp_path, aims_run_dirs=runs), n_workers=1),
    ).make()
    (tmp_path / "jobs").mkdir()
    run_locally(flow, root_dir=tmp_path / "jobs", create_folders=True, ensure_success=True)
    plan = json.loads((tmp_path / "auto" / "removal_plan_schur.json").read_text())
    assert [(r["target_elements"], r["remove_shells"]) for r in plan["rules"]] == [(["Mo"], ["1s"])]
    report = json.loads((tmp_path / "auto" / "auto_removal_plan_report.json").read_text())
    assert report["representatives"][0]["hamiltonian"].startswith("H (hamiltonian.h5")
    info = json.loads((tmp_path / "schur" / "cell" / "info.json").read_text())
    assert info["elements_orbital_map"] == {"Mo": [1], "S": [0]}


def test_projection_only_flow_refuses_a_placeholder_representative_early(tmp_path):
    from hamilflow.projection.io import zero_h5_entries

    root = _deeph_root(tmp_path)
    zero_h5_entries(root / "sic" / "hamiltonian.h5")
    with pytest.raises(ValueError, match="representative 'sic'.*zero placeholder"):
        GenerateProjectedDeephInputs(
            deeph_inputs_root=root,
            projection_config=_schur(tmp_path, _auto(tmp_path, aims_run_dirs=tmp_path / "aims_runs")),
        ).make()


def test_projection_only_override_without_a_run_says_so(tmp_path):
    root = _deeph_root(tmp_path)
    auto = _auto(tmp_path, aims_run_dirs=tmp_path / "aims_runs", representatives=["c", "sic"])
    with pytest.raises(ValueError, match=r"\['c'\] have no FHI-aims run folder"):
        GenerateProjectedDeephInputs(deeph_inputs_root=root, projection_config=_schur(tmp_path, auto)).make()


def test_auto_config_stores_n_kpoints_as_int(tmp_path):
    assert _auto(tmp_path, n_kpoints=3.0).n_kpoints == 3 and isinstance(_auto(tmp_path, n_kpoints=3.0).n_kpoints, int)
