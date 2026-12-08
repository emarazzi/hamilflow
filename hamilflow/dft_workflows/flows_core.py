import logging
import os
import warnings
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, cast

from pymatgen.core.structure import FileFormats

__all__ = [
    "GenerateAimsToProjectedDeephData",
    "GenerateOvlOnlyAimsToProjectedDeephData",
    "GenerateTwoStepProjectedDeephInputs",
]

from atomate2.aims.jobs.core import StaticMaker
from jobflow.core.flow import Flow
from jobflow.core.job import Job
from pymatgen.core import Structure
from pymatgen.io.aims.sets.core import StaticSetGenerator

from ..projection.auto_plan import parse_aims_geometry_species, select_representatives
from .aims_makers import OvlOnlyAimsMaker
from .flows_base import (
    AutoRemovalPlanConfig,
    ConvertAimsToDeephConfig,
    GenerateAimsDFTData,
    ProjectDeephInputsConfig,
    _auto_plan_sub_flow,
    _check_auto_plan_stage,
    _deeph_root_auto_plan_flow,
    projection_kpoints_kwargs,
    reject_kgrid_from_structure,
    resolve_projection_removal_plan,
)
from .jobs import (
    run_projection_for_structure,
    set_projection_job_name,
)

logger = logging.getLogger(__name__)

# Added on top of DEFAULT_AIMS_KWARGS for overlap-only runs: stop FHI-aims
# right after writing the real-space matrices.
DEFAULT_OVL_ONLY_AIMS_KWARGS: dict[str, Any] = {
    "output_rs_matrices_stop": "",
}

def _structure_elements(source: Structure | Path) -> tuple[list[str], int]:
    """Elements and atom count of a structure, or of the run in an existing FHI-aims run directory."""
    if isinstance(source, Structure):
        symbols = [getattr(site.specie, "symbol", str(site.specie)) for site in source]
    else:
        symbols = parse_aims_geometry_species(Path(source) / "geometry.in")
    return sorted(set(symbols)), len(symbols)


def _insert_h0_in_job_name(job: Job) -> None:
    for prefix in ("aims_static_", "collect_", "convert_"):
        if job.name is not None and job.name.startswith(prefix):
            job.name = f"{prefix}h0_{job.name[len(prefix):]}"
            return


@dataclass
class GenerateAimsToProjectedDeephData:
    """
    Convenience wrapper flow chaining, independently for every structure:

    AIMS run -> collect -> AIMS-to-DeepH conversion (required here) -> projection
    -> optional second projection stage.

    The flow contains one sub-flow per structure (named after it). Each job only
    depends on the previous job of the same structure, so a structure is
    projected as soon as its own conversion finishes, regardless of the others.
    Structures not matching ``projection_config.structure_pattern`` still run the
    DFT/conversion stages but are not projected.

    With an :class:`~hamilflow.dft_workflows.flows_base.AutoRemovalPlanConfig` as
    ``projection_config.removal_plan``, the stage-1 plan is made by the flow
    (a sub-flow named ``auto_removal_plan``) from the conversions of a few
    representative structures, and every projection also waits for that plan.
    Extra H0-only runs are made only when those conversions have no usable
    Hamiltonian (a zero placeholder without H0).
    """

    dft_data_flow: GenerateAimsDFTData
    projection_config: ProjectDeephInputsConfig
    second_projection_config: ProjectDeephInputsConfig | None = None
    name: str = "generate_aims_to_projected_deeph_data"

    def _hamiltonian_is_placeholder(self) -> bool:
        """Whether the conversions hold only a zero hamiltonian.h5 and no H0 (overlap-only runs, keep_h0=False)."""
        config = self.dft_data_flow.aims_to_deeph_config
        return config is not None and config.dummy_hamiltonian and not config._keep_h0

    def _validate_removal_plans(self) -> AutoRemovalPlanConfig | None:
        _check_auto_plan_stage(self.projection_config, self.second_projection_config)
        auto = self.projection_config.removal_plan
        if not isinstance(auto, AutoRemovalPlanConfig):
            return None
        if auto.aims_run_dirs is not None:
            raise ValueError(
                "AutoRemovalPlanConfig.aims_run_dirs is for the projection-only flows: this flow knows its runs"
            )
        if self._hamiltonian_is_placeholder():
            maker = self.dft_data_flow.aims_maker
            if maker is None:
                raise ValueError(
                    "AutoRemovalPlanConfig: the collected runs are converted with a zero Hamiltonian placeholder "
                    "and no H0 (keep_h0=False), so the plan cannot be checked, and without aims_maker no H0 run "
                    "can be made: set keep_h0=True"
                )
            if not isinstance(maker, (StaticMaker, OvlOnlyAimsMaker)):
                raise ValueError(
                    "AutoRemovalPlanConfig runs the representatives once more, stopping before the SCF, with "
                    "the flow's aims_kwargs: it needs the default StaticMaker (or OvlOnlyAimsMaker), not a "
                    f"custom {type(maker).__name__}, whose basis settings it cannot reproduce"
                )
        return auto

    def _auto_removal_plan_flow(
        self,
        auto: AutoRemovalPlanConfig,
        projected: list[tuple[str, Structure | Path]],
        dft_by_structure: dict[str, dict[str, Any]],
    ) -> tuple[Flow, Any]:
        """The sub-flow making the removal plan, and the reference to the plan the projections take."""
        elements_and_sizes = {name: _structure_elements(source) for name, source in projected}
        elements = {name: els for name, (els, _) in elements_and_sizes.items()}
        representatives = select_representatives(
            elements,
            {name: size for name, (_, size) in elements_and_sizes.items()},
            override=auto.representatives,
        )
        sources = dict(projected)
        dft = self.dft_data_flow
        jobs: list[Job] = []
        conversions: list[Any] = []
        if not self._hamiltonian_is_placeholder():
            # The conversions have a usable Hamiltonian: H0 (hamiltonian0.h5) or else the SCF H, which the
            # check takes in that order. No extra run; the plan waits for the representatives' conversions.
            conversions = [dft_by_structure[name]["deeph"] for name in representatives]
        else:
            # Only zero placeholders: run the representatives once more, with the same settings and k-points,
            # stopped before the SCF, and keep their Hamiltonian, which is H0, as hamiltonian0.h5.
            output_root = Path(auto.output_root)
            h0_kwargs = {k: v for k, v in dft.aims_kwargs.items() if k != "output_rs_matrices_h0"}
            h0_kwargs.update(DEFAULT_OVL_ONLY_AIMS_KWARGS)
            h0_dft = GenerateAimsDFTData(
                structures_path=dft.structures_path,
                structure_pattern=dft.structure_pattern,
                structure_file_format=dft.structure_file_format,
                name=f"{self.name}_h0",
                aims_kwargs=h0_kwargs,
                kgrid=dft.kgrid,
                kpoints_updates=dft.kpoints_updates,
                user_kpoints_settings=dft.user_kpoints_settings,
                force_gamma=dft.force_gamma,
                force_2d=dft.force_2d,
                force_1d=dft.force_1d,
                symprec=dft.symprec,
                kgrid_from_structure=dft.kgrid_from_structure,
                aims_maker=OvlOnlyAimsMaker(
                    input_set_generator=StaticSetGenerator(),
                    run_aims_kwargs=dict(getattr(dft.aims_maker, "run_aims_kwargs", {}) or {}),
                ),
                collected_runs_root=output_root / "aims_h0",
                aims_to_deeph_config=ConvertAimsToDeephConfig(
                    output_dir=output_root / "deeph_h0", dummy_hamiltonian=True, _keep_h0=True
                ),
            )
            for name in representatives:
                h0_jobs, h0_outputs = h0_dft.make_structure_jobs(name, sources[name])
                for h0_job in h0_jobs:
                    _insert_h0_in_job_name(h0_job)
                jobs.extend(h0_jobs)
                conversions.append(h0_outputs["deeph"])
        logger.info(
            f"{self.name}: automatic removal plan from {representatives}" + (" (H0-only runs)" if jobs else "")
        )
        return _auto_plan_sub_flow(auto, representatives, conversions, elements, jobs)

    def make(self) -> Flow:
        aims_to_deeph_config = self.dft_data_flow.aims_to_deeph_config
        if aims_to_deeph_config is None:
            raise ValueError(
                "GenerateAimsToProjectedDeephData requires dft_data_flow.aims_to_deeph_config "
                "to be provided."
            )
        auto = self._validate_removal_plans()

        entries = self.dft_data_flow.structure_entries()
        structure_names = [
            name
            for name, _ in entries
            if fnmatch(name, self.projection_config.structure_pattern)
        ]
        if entries and not structure_names:
            warnings.warn(
                f"No structure matches projection_config.structure_pattern "
                f"{self.projection_config.structure_pattern!r}: the flow runs DFT only, no projection",
                # attributed to the first caller outside hamilflow
                skip_file_prefixes=(os.path.dirname(os.path.dirname(__file__)) + os.sep,),
            )

        second_structure_names: list[str] = []
        if self.second_projection_config is not None:
            first_root = Path(self.projection_config.output_root)
            second_root = Path(self.second_projection_config.output_root)
            if first_root.resolve() == second_root.resolve():
                raise ValueError(
                    "projection_config.output_root and second_projection_config.output_root "
                    "must be different directories."
                )

            second_structure_names = [
                name
                for name in structure_names
                if fnmatch(name, self.second_projection_config.structure_pattern)
            ]
            if not second_structure_names:
                raise ValueError(
                    "No projected DeepH structure directories matched the second projection "
                    f"pattern {self.second_projection_config.structure_pattern!r}."
                )

        structure_flows: list[Flow] = []
        dft_by_structure: dict[str, dict[str, Any]] = {}
        first_results: dict[str, Any] = {}
        second_results: dict[str, Any] = {}

        dft_jobs: dict[str, list[Job]] = {}
        for structure_name, source in entries:
            dft_jobs[structure_name], dft_by_structure[structure_name] = self.dft_data_flow.make_structure_jobs(
                structure_name, source
            )

        auto_flow = None
        auto_plan = None
        if auto is not None and structure_names:
            projected = [(name, source) for name, source in entries if name in structure_names]
            auto_flow, auto_plan = self._auto_removal_plan_flow(auto, projected, dft_by_structure)

        for structure_name, source in entries:
            jobs = dft_jobs[structure_name]
            dft_outputs = dft_by_structure[structure_name]
            structure_output: dict[str, Any] = {"dft": dft_outputs}

            if structure_name in structure_names:
                projection_job = run_projection_for_structure(
                    structure_name=structure_name,
                    deeph_inputs_root=aims_to_deeph_config.output_dir,
                    projected_root=self.projection_config.output_root,
                    removal_plan=(
                        auto_plan
                        if auto is not None
                        else resolve_projection_removal_plan(
                            structure_name=structure_name,
                            removal_plan=self.projection_config.removal_plan,
                        )
                    ),
                    **projection_kpoints_kwargs(self.projection_config, structure_name, source),
                    force_2d=self.projection_config.force_2d,
                    force_1d=self.projection_config.force_1d,
                    reduction_mode=self.projection_config.reduction_mode,
                    overlap_only=self.projection_config.overlap_only,
                    write_dummy_hamiltonian=self.projection_config.write_dummy_hamiltonian,
                    n_workers=self.projection_config.n_workers,
                    project_h0=self.projection_config.project_h0,
                    deeph_conversion_output=dft_outputs["deeph"],
                )
                projection_job = set_projection_job_name(
                    projection_job,
                    structure_name=structure_name,
                    reduction_mode=self.projection_config.reduction_mode,
                )
                jobs.append(projection_job)
                first_results[structure_name] = projection_job.output
                structure_output["projection"] = projection_job.output

                if (
                    self.second_projection_config is not None
                    and structure_name in second_structure_names
                ):
                    second_projection_job = run_projection_for_structure(
                        structure_name=structure_name,
                        deeph_inputs_root=self.projection_config.output_root,
                        projected_root=self.second_projection_config.output_root,
                        removal_plan=resolve_projection_removal_plan(
                            structure_name=structure_name,
                            removal_plan=self.second_projection_config.removal_plan,
                        ),
                        **projection_kpoints_kwargs(self.second_projection_config, structure_name, source),
                        force_2d=self.second_projection_config.force_2d,
                        force_1d=self.second_projection_config.force_1d,
                        reduction_mode=self.second_projection_config.reduction_mode,
                        overlap_only=self.second_projection_config.overlap_only,
                        write_dummy_hamiltonian=self.second_projection_config.write_dummy_hamiltonian,
                        n_workers=self.second_projection_config.n_workers,
                        project_h0=self.second_projection_config.project_h0,
                        upstream_projection_output=projection_job.output,
                    )
                    second_projection_job = set_projection_job_name(
                        second_projection_job,
                        structure_name=structure_name,
                        reduction_mode=self.second_projection_config.reduction_mode,
                    )
                    jobs.append(second_projection_job)
                    second_results[structure_name] = second_projection_job.output
                    structure_output["second_projection"] = second_projection_job.output

            structure_flows.append(
                Flow(jobs=jobs, name=structure_name, output=structure_output)
            )

        second_outputs: dict[str, object] | None = None
        if self.second_projection_config is not None:
            second_outputs = {
                "projected_root": str(Path(self.second_projection_config.output_root).resolve()),
                "structure_names": second_structure_names,
                "projection_results": second_results,
            }

        if auto_flow is not None:
            structure_flows.append(auto_flow)
        outputs = {
            "upstream": self.dft_data_flow.flow_output(dft_by_structure),
            "auto_removal_plan": None if auto_flow is None else auto_flow.output,
            "projected_deeph_inputs": {
                "projected_root": str(Path(self.projection_config.output_root).resolve()),
                "structure_names": structure_names,
                "projection_results": first_results,
            },
            "second_projected_deeph_inputs": second_outputs,
        }
        logger.info(
            f"{self.name}: {len(entries)} structures, {len(structure_names)} projected"
            + (f", {len(second_structure_names)} projected twice" if self.second_projection_config is not None else "")
        )
        return Flow(jobs=structure_flows, name=self.name, output=outputs)


@dataclass
class GenerateOvlOnlyAimsToProjectedDeephData:
    """
    Convenience wrapper flow chaining:

    AIMS run/collect using ``OvlOnlyAimsMaker`` -> optional AIMS-to-DeepH
    conversion (required here) -> projection -> optional second projection stage.

    The runs stop before the SCF (``output_rs_matrices_stop``), so their
    Hamiltonian is H0, the Hamiltonian of the superposition of free-atom
    densities (patched FHI-aims, see the README). With ``keep_h0=True`` (the
    default) it is kept as ``hamiltonian0.h5`` and projected like the overlap,
    next to a zero ``hamiltonian.h5`` placeholder: the inference inputs of
    models trained on Delta H = H - H0 then carry the H0 their predictions are
    added to (``add_h0`` in ``hamilflow.uncertainty`` and
    ``hamilflow.band_structures``). ``keep_h0=False`` keeps only the zero
    placeholder, as for models trained on H.

    An :class:`~hamilflow.dft_workflows.flows_base.AutoRemovalPlanConfig` as
    ``projection_config.removal_plan`` makes the stage-1 plan from these same
    runs (they are H0 runs) with ``keep_h0=True``: no extra FHI-aims run. With
    ``keep_h0=False`` their Hamiltonian is a zero placeholder, so the
    representatives are run once more (H0 only, kept apart in the plan's
    ``output_root``) when the flow runs from structures; collecting existing
    runs (``source_run_dirs``) with ``keep_h0=False`` is rejected.
    """

    projection_config: ProjectDeephInputsConfig
    second_projection_config: ProjectDeephInputsConfig | None = None
    structures_path: str | Path | None = None
    structure_pattern: str = "*"
    structure_file_format: FileFormats = "poscar"
    name: str = "generate_ovl_only_aims_to_projected_deeph_data"
    aims_kwargs: dict[str, Any] = field(default_factory=dict)
    kgrid: tuple[int, int, int] | None = None
    kpoints_updates: dict[str, Any] | None = None
    user_kpoints_settings: dict[str, Any] | Any | None = None
    force_gamma: bool = True
    force_2d: bool = False
    force_1d: bool = False
    symprec: float = 1e-5
    kgrid_from_structure: bool = False
    aims_maker: OvlOnlyAimsMaker = field(
        default_factory=lambda: OvlOnlyAimsMaker(input_set_generator=StaticSetGenerator())
        )
                                   
    collected_runs_root: str | Path = "./aims_calculations"
    source_run_dirs: list[str | Path] | None = None
    aims_to_deeph_config: ConvertAimsToDeephConfig | None = None
    keep_h0: bool = True

    def _build_dft_data_flow(self) -> GenerateAimsDFTData:
        # The overlap-only Hamiltonian is a placeholder: store it as zeros (after keeping it as H0).
        aims_to_deeph_config = (
            replace(self.aims_to_deeph_config, dummy_hamiltonian=True, _keep_h0=self.keep_h0)
            if self.aims_to_deeph_config is not None
            else None
        )
        return GenerateAimsDFTData(
            structures_path=self.structures_path,
            structure_pattern=self.structure_pattern,
            structure_file_format=self.structure_file_format,
            name=self.name,
            aims_kwargs={**DEFAULT_OVL_ONLY_AIMS_KWARGS, **self.aims_kwargs},
            kgrid=self.kgrid,
            kpoints_updates=self.kpoints_updates,
            user_kpoints_settings=self.user_kpoints_settings,
            force_gamma=self.force_gamma,
            force_2d=self.force_2d,
            force_1d=self.force_1d,
            symprec=self.symprec,
            kgrid_from_structure=self.kgrid_from_structure,
            aims_maker=self.aims_maker,
            collected_runs_root=self.collected_runs_root,
            source_run_dirs=self.source_run_dirs,
            aims_to_deeph_config=aims_to_deeph_config,
        )

    def make(self) -> Flow:
        return GenerateAimsToProjectedDeephData(
            dft_data_flow=self._build_dft_data_flow(),
            projection_config=self.projection_config,
            second_projection_config=self.second_projection_config,
            name=self.name,
        ).make()


@dataclass
class GenerateTwoStepProjectedDeephInputs:
    """
    Run two chained projection stages over an existing DeepH input root.

    A common setup is stage 1 ``schur`` then stage 2 ``truncate``. Stage 2 jobs
    depend explicitly on stage 1 outputs to prevent race conditions.
    """

    deeph_inputs_root: str | Path
    first_projection_config: ProjectDeephInputsConfig
    second_projection_config: ProjectDeephInputsConfig
    name: str = "generate_two_step_projected_deeph_inputs"

    def make(self) -> Flow:
        reject_kgrid_from_structure(self.first_projection_config, type(self).__name__)
        reject_kgrid_from_structure(self.second_projection_config, type(self).__name__)
        deeph_inputs_root = Path(self.deeph_inputs_root)
        if not deeph_inputs_root.is_dir():
            raise ValueError(f"DeepH input root does not exist: {deeph_inputs_root}")

        first_root = Path(self.first_projection_config.output_root)
        second_root = Path(self.second_projection_config.output_root)
        if first_root.resolve() == second_root.resolve():
            raise ValueError(
                "first_projection_config.output_root and second_projection_config.output_root "
                "must be different directories."
            )

        structure_names = sorted(
            path.name
            for path in deeph_inputs_root.glob(self.first_projection_config.structure_pattern)
            if path.is_dir() and fnmatch(path.name, self.second_projection_config.structure_pattern)
        )
        if not structure_names:
            raise ValueError(
                "No DeepH structure directories found under "
                f"{deeph_inputs_root} matching both patterns "
                f"{self.first_projection_config.structure_pattern!r} and "
                f"{self.second_projection_config.structure_pattern!r}."
            )

        _check_auto_plan_stage(self.first_projection_config, self.second_projection_config)
        auto_flow = auto_plan = None
        if isinstance(self.first_projection_config.removal_plan, AutoRemovalPlanConfig):
            auto_flow, auto_plan = _deeph_root_auto_plan_flow(
                self.first_projection_config.removal_plan, deeph_inputs_root, structure_names, self.name
            )

        first_stage_jobs: list[Job] = []
        second_stage_jobs: list[Job] = []

        for structure_name in structure_names:
            first_removal_plan = auto_plan if auto_flow is not None else resolve_projection_removal_plan(
                structure_name=structure_name,
                removal_plan=self.first_projection_config.removal_plan,
            )
            first_job = cast(
                Job,
                run_projection_for_structure(
                    structure_name=structure_name,
                    deeph_inputs_root=deeph_inputs_root,
                    projected_root=self.first_projection_config.output_root,
                    removal_plan=first_removal_plan,
                    kgrid=self.first_projection_config.kgrid,
                    user_kpoints_settings=self.first_projection_config.user_kpoints_settings,
                    force_2d=self.first_projection_config.force_2d,
                    force_1d=self.first_projection_config.force_1d,
                    reduction_mode=self.first_projection_config.reduction_mode,
                    overlap_only=self.first_projection_config.overlap_only,
                    write_dummy_hamiltonian=self.first_projection_config.write_dummy_hamiltonian,
                    n_workers=self.first_projection_config.n_workers,
                    project_h0=self.first_projection_config.project_h0,
                ),
            )
            first_job = set_projection_job_name(
                first_job,
                structure_name=structure_name,
                reduction_mode=self.first_projection_config.reduction_mode,
            )
            first_stage_jobs.append(first_job)

            second_removal_plan = resolve_projection_removal_plan(
                structure_name=structure_name,
                removal_plan=self.second_projection_config.removal_plan,
            )
            second_job = cast(
                Job,
                run_projection_for_structure(
                    structure_name=structure_name,
                    deeph_inputs_root=self.first_projection_config.output_root,
                    projected_root=self.second_projection_config.output_root,
                    removal_plan=second_removal_plan,
                    kgrid=self.second_projection_config.kgrid,
                    user_kpoints_settings=self.second_projection_config.user_kpoints_settings,
                    force_2d=self.second_projection_config.force_2d,
                    force_1d=self.second_projection_config.force_1d,
                    reduction_mode=self.second_projection_config.reduction_mode,
                    overlap_only=self.second_projection_config.overlap_only,
                    write_dummy_hamiltonian=self.second_projection_config.write_dummy_hamiltonian,
                    n_workers=self.second_projection_config.n_workers,
                    project_h0=self.second_projection_config.project_h0,
                    upstream_projection_output=first_job.output,
                ),
            )
            second_job = set_projection_job_name(
                second_job,
                structure_name=structure_name,
                reduction_mode=self.second_projection_config.reduction_mode,
            )
            second_stage_jobs.append(second_job)

        outputs = {
            "deeph_inputs_root": str(deeph_inputs_root.resolve()),
            "first_stage": {
                "projected_root": str(first_root.resolve()),
                "reduction_mode": self.first_projection_config.reduction_mode,
                "structure_names": structure_names,
                "projection_results": [job.output for job in first_stage_jobs],
            },
            "second_stage": {
                "projected_root": str(second_root.resolve()),
                "reduction_mode": self.second_projection_config.reduction_mode,
                "structure_names": structure_names,
                "projection_results": [job.output for job in second_stage_jobs],
            },
            "auto_removal_plan": None if auto_flow is None else auto_flow.output,
        }
        logger.info(f"{self.name}: {len(structure_names)} structures under {deeph_inputs_root}, projected twice")
        return Flow(
            jobs=[*([] if auto_flow is None else [auto_flow]), *first_stage_jobs, *second_stage_jobs],
            name=self.name,
            output=outputs,
        )

