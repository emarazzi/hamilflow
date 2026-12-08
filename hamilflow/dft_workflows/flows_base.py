import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast, get_args

__all__ = [
    "DEFAULT_AIMS_KWARGS",
    "AutoRemovalPlanConfig",
    "ConvertAimsToDeephConfig",
    "GenerateAimsDFTData",
    "GenerateProjectedDeephInputs",
    "ProjectDeephInputsConfig",
    "ProjectionRemovalPlanConfig",
    "projection_kpoints_kwargs",
    "resolve_projection_removal_plan",
]

from atomate2.aims.jobs.core import StaticMaker
from deepx_dock.CONSTANT import DEEPX_INFO_FILENAME
from jobflow.core.flow import Flow
from jobflow.core.job import Job
from jobflow.core.maker import Maker
from pymatgen.core import Structure
from pymatgen.core.structure import FileFormats
from pymatgen.io.aims.sets.core import StaticSetGenerator

from ..projection.auto_plan import (
    DEFAULT_N_KPOINTS,
    DEFAULT_TOLERANCE_MEV,
    DEFAULT_WINDOW_FACTOR,
    resolve_tier_cutoff,
    select_representatives,
    usable_hamiltonian,
)
from ..projection.models import ReductionMode, RemovalPlanLike
from .aims_makers import OvlOnlyAimsMaker
from .jobs import (
    AUTO_REMOVAL_PLAN_JOB_NAME,
    H0_HDF5_UNSUPPORTED,
    H0Mode,
    build_aims_dft_job,
    collect_aims_output,
    convert_aims_to_deeph_structure,
    kgrid_from_properties,
    make_auto_removal_plan,
    resolve_structure_removal_plan,
    run_projection_for_structure,
    set_projection_job_name,
)
from .utils import load_structures

logger = logging.getLogger(__name__)

DEFAULT_AIMS_KWARGS: dict[str, Any] = {
    "species_dir": "tight",
    "density_update_method": "density_matrix",
    "output_rs_matrices": "plain",
    "occupation_type": "gaussian 0.01",
    "sc_accuracy_etot": "1.0e-08 eV",
    "preconditioner": "kerker 2.0",
    "sc_accuracy_rho": 1.0e-6,
    "use_local_index": "false",
}


@dataclass(frozen=True, slots=True)
class ConvertAimsToDeephConfig:
    """
    Configuration for the optional AIMS-to-DeepH conversion step.

    ``h0="auto"`` (default): a run that has both the converged Hamiltonian and
    H0 (patched FHI-aims, keyword ``output_rs_matrices_h0``) is converted to
    ``hamiltonian.h5 = H - H0`` plus ``hamiltonian0.h5 = H0``; runs without H0
    are converted as before. ``h0="off"`` ignores (throws away) H0 files. H0 in
    HDF5 is not supported (a deepx-dock 0.9.12 bug, see
    ``jobs.H0_HDF5_UNSUPPORTED``). See
    :func:`~hamilflow.dft_workflows.jobs.convert_aims_to_deeph_structure`.

    ``dummy_hamiltonian=True`` zeroes the converted ``hamiltonian.h5`` entries
    without storing them on disk (shape and layout kept). Meant for overlap-only
    runs, where the Hamiltonian is a placeholder; set automatically by
    ``GenerateOvlOnlyAimsToProjectedDeephData``, together with ``_keep_h0``
    from that flow's ``keep_h0`` (its only control: keep the overlap-only
    run's Hamiltonian, which is H0, as ``hamiltonian0.h5``).
    """

    output_dir: str | Path
    export_rho: bool = False
    export_r: bool = False
    h0: H0Mode = "auto"
    dummy_hamiltonian: bool = False
    _keep_h0: bool = field(default=False, repr=False)

    def __post_init__(self):
        if self.h0 not in ("auto", "off"):
            raise ValueError(f"h0 must be 'auto' or 'off', got {self.h0!r}")


@dataclass(frozen=True, slots=True)
class ProjectionRemovalPlanConfig:
    """
    Optional per-structure removal-plan configuration for projection workflows.

    Precedence is:
    1) ``per_structure`` exact match
    2) ``pattern_overrides`` glob match (deterministic sorted iteration)
    3) ``default_plan``
    """

    default_plan: RemovalPlanLike
    per_structure: dict[str, RemovalPlanLike] = field(default_factory=dict)
    pattern_overrides: dict[str, RemovalPlanLike] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AutoRemovalPlanConfig:
    """
    Make the stage-1 (Schur) removal plan automatically instead of reading a user-written one.

    Pass it as ``ProjectDeephInputsConfig.removal_plan`` of the first (Schur) projection of
    ``GenerateAimsToProjectedDeephData`` or ``GenerateOvlOnlyAimsToProjectedDeephData``; see
    :mod:`hamilflow.projection.auto_plan` for the method. The flow then

    - picks representative structures among the projected ones: the fewest, smallest cells (atom count) that
      together contain every element, or ``representatives`` (structure names) when given;
    - checks the plan on the Hamiltonian the representatives' conversions already have: H0
      (``hamiltonian0.h5``, then ``hamiltonian.h5`` is Delta H and is not used) if present, else the SCF H in
      ``hamiltonian.h5``. A zero ``hamiltonian.h5`` placeholder (overlap-only runs with ``keep_h0=False``) is
      never used: only then (overlap-only runs with ``keep_h0=False``) are the representatives' runs, which
      stopped before the SCF so their raw Hamiltonian is H0, converted once more keeping it as
      ``hamiltonian0.h5``, in ``output_root/deeph_h0`` (jobs ``convert_h0_<name>``, after the structure's own
      conversion). FHI-aims never runs again: the plan job waits for the representatives' conversions;
    - runs one job, ``projection_schur_auto_removal_plan`` (so ``set_run_config(name_filter="projection_schur")``
      gives it the projection's worker and resources), that proposes the plan from the free-atom levels in
      ``aims.out``, checks it on H0 and drops shells until the check passes. It writes
      ``output_root/removal_plan_schur.json`` (an ordinary removal plan) and
      ``output_root/auto_removal_plan_report.json``;
    - projects every structure with that plan (each projection job waits for it).

    ``tier``: ``"core"`` or ``"semicore"`` (cutoffs in ``hamilflow.projection.auto_plan.TIER_CUTOFFS_EV``), or
    a cutoff in eV: fully occupied free-atom shells deeper than this below the atom's highest occupied level
    are proposed. ``tolerance_meV``: largest allowed |e_reduced - e_full| of H0 over the window (the occupied
    bands left after the removal plus ``window_factor`` times as many conduction bands), at Gamma plus
    ``n_kpoints - 1`` points of the projection's k-grid, or at ``kpoints`` (fractional) when given.

    Projection-only flows (``GenerateProjectedDeephInputs``, ``GenerateTwoStepProjectedDeephInputs``) start
    from a DeepH root, which has neither the free-atom levels nor the basis types: give ``aims_run_dirs``, a
    folder with one FHI-aims run folder per structure name or a ``{structure name: run folder}`` mapping
    (``aims.out``, ``basis-indices.out``, ``geometry.in``, gzipped or not). Representatives are chosen among the
    structures that have a run folder. The AIMS flows know their runs and reject ``aims_run_dirs``. Without any
    flow, :func:`hamilflow.projection.auto_plan.auto_removal_plan` does the same on given folders, and the
    written plan file can then be passed to any projection.

    Only the first projection can use it, with ``reduction_mode="schur"``, and not inside a
    ``ProjectionRemovalPlanConfig``: the plan is per element and the same for every structure.
    """

    output_root: str | Path
    tier: str | float = "core"
    tolerance_meV: float = DEFAULT_TOLERANCE_MEV
    window_factor: float = DEFAULT_WINDOW_FACTOR
    n_kpoints: int = DEFAULT_N_KPOINTS
    kpoints: tuple[tuple[float, float, float], ...] | None = None
    representatives: tuple[str, ...] | None = None
    aims_run_dirs: str | Path | Mapping[str, str | Path] | None = None

    def __post_init__(self):
        resolve_tier_cutoff(self.tier)
        if not self.tolerance_meV > 0:
            raise ValueError(f"tolerance_meV must be positive, got {self.tolerance_meV}")
        if not self.window_factor >= 0:
            raise ValueError(f"window_factor must be >= 0, got {self.window_factor}")
        if int(self.n_kpoints) < 1:
            raise ValueError(f"n_kpoints must be at least 1, got {self.n_kpoints}")
        object.__setattr__(self, "n_kpoints", int(self.n_kpoints))
        if self.kpoints is not None:
            kpoints = tuple(tuple(float(x) for x in k) for k in self.kpoints)
            if not kpoints or any(len(k) != 3 for k in kpoints):
                raise ValueError(f"kpoints must be a non-empty list of 3 fractional coordinates, got {self.kpoints}")
            object.__setattr__(self, "kpoints", kpoints)
        if self.representatives is not None:
            if isinstance(self.representatives, str) or not self.representatives:
                raise ValueError(f"representatives must be a non-empty list of structure names, got "
                                 f"{self.representatives!r}")
            object.__setattr__(self, "representatives", tuple(str(n) for n in self.representatives))
        if isinstance(self.aims_run_dirs, Mapping):
            object.__setattr__(self, "aims_run_dirs", {str(k): Path(v) for k, v in self.aims_run_dirs.items()})
        elif self.aims_run_dirs is not None:
            object.__setattr__(self, "aims_run_dirs", Path(self.aims_run_dirs))


@dataclass(frozen=True, slots=True)
class ProjectDeephInputsConfig:
    """
    Configuration for projecting a DeepH-formatted directory tree.

    ``kgrid_from_structure=True`` projects each structure on the grid stored in
    its trajectory frame as ``info["k_grid"]`` (``force_2d``/``force_1d`` still
    apply). It needs the structures, so it is only supported by the flows that
    also run AIMS from ``structures_path`` (e.g. ``GenerateAimsToProjectedDeephData``);
    ``kgrid`` is then ignored.

    With ``kgrid=None`` and no ``user_kpoints_settings`` (the default), each
    structure is projected on the span of its stored R vectors,
    ``max(R) - min(R) + 1`` per direction. An explicit grid is used exactly as
    given, with a warning (see :class:`hamilflow.projection.models.ProjectionConfig`).

    ``project_h0`` (default True): project each structure's ``hamiltonian0.h5``
    (H0) when it has one, also with ``overlap_only`` (see ``ProjectionConfig``).

    ``removal_plan`` can be an :class:`AutoRemovalPlanConfig` in the first (Schur) projection of
    ``GenerateAimsToProjectedDeephData`` and ``GenerateOvlOnlyAimsToProjectedDeephData``: the plan is then
    made by the flow (see there). Other flows reject it.
    """

    output_root: str | Path
    removal_plan: RemovalPlanLike | ProjectionRemovalPlanConfig | AutoRemovalPlanConfig
    structure_pattern: str = "*"
    kgrid: tuple[int, int, int] | None = None
    user_kpoints_settings: dict[str, Any] | Any | None = None
    force_2d: bool = False
    force_1d: bool = False
    reduction_mode: ReductionMode = "schur"
    overlap_only: bool = False
    write_dummy_hamiltonian: bool = False
    n_workers: int | None = None
    kgrid_from_structure: bool = False
    project_h0: bool = True

    def __post_init__(self):
        if self.kgrid_from_structure and self.user_kpoints_settings not in (None, {}):
            raise ValueError(
                "kgrid_from_structure cannot be combined with user_kpoints_settings."
            )


def reject_kgrid_from_structure(config: ProjectDeephInputsConfig, flow_name: str) -> None:
    """Projection-only flows start from a DeepH root, which has no trajectory info."""
    if config.kgrid_from_structure:
        raise ValueError(
            f"{flow_name} starts from existing DeepH directories, which do not carry "
            "info['k_grid']: kgrid_from_structure is only supported when the flow also runs "
            "AIMS from structures_path (e.g. GenerateAimsToProjectedDeephData)."
        )


def projection_kpoints_kwargs(
    config: ProjectDeephInputsConfig,
    structure_name: str,
    source: Structure | Path,
) -> dict[str, Any]:
    """``kgrid``/``user_kpoints_settings`` arguments of one projection job."""
    if not config.kgrid_from_structure:
        return {"kgrid": config.kgrid, "user_kpoints_settings": config.user_kpoints_settings}
    if not isinstance(source, Structure):
        raise TypeError(
            f"[{structure_name}] kgrid_from_structure needs the structure, but this flow "
            "collects existing runs (source_run_dirs)."
        )
    return {"kgrid": kgrid_from_properties(source, structure_name), "user_kpoints_settings": None}


AUTO_PLAN_ONLY_IN_FLOWS = (
    "AutoRemovalPlanConfig is only supported as the removal_plan of the first (Schur) projection of a flow "
    "(GenerateAimsToProjectedDeephData, GenerateOvlOnlyAimsToProjectedDeephData, GenerateProjectedDeephInputs, "
    "GenerateTwoStepProjectedDeephInputs), which resolves it once for all structures; it cannot be part of a "
    "ProjectionRemovalPlanConfig (the plan is per element, the same for every structure). Elsewhere, run "
    "hamilflow.projection.auto_plan.auto_removal_plan once and pass the written removal_plan_schur.json."
)


def reject_auto_removal_plan_in(removal_plan: object) -> None:
    """Raise if a ProjectionRemovalPlanConfig holds an AutoRemovalPlanConfig anywhere."""
    if isinstance(removal_plan, ProjectionRemovalPlanConfig):
        plans = [removal_plan.default_plan, *removal_plan.per_structure.values(),
                 *removal_plan.pattern_overrides.values()]
        if any(isinstance(p, AutoRemovalPlanConfig) for p in plans):
            raise ValueError(AUTO_PLAN_ONLY_IN_FLOWS)


def resolve_projection_removal_plan(
    structure_name: str,
    removal_plan: RemovalPlanLike | ProjectionRemovalPlanConfig | AutoRemovalPlanConfig,
) -> RemovalPlanLike:
    """The removal plan of one structure. An ``AutoRemovalPlanConfig`` is resolved by the flows, not here."""
    if isinstance(removal_plan, AutoRemovalPlanConfig):
        raise ValueError(AUTO_PLAN_ONLY_IN_FLOWS)  # noqa: TRY004 - a supported type, in the wrong flow
    reject_auto_removal_plan_in(removal_plan)
    if isinstance(removal_plan, ProjectionRemovalPlanConfig):
        return resolve_structure_removal_plan(
            structure_name=structure_name,
            default_plan=removal_plan.default_plan,
            per_structure=removal_plan.per_structure,
            pattern_overrides=removal_plan.pattern_overrides,
        )
    return removal_plan


def _auto_plan_sub_flow(
    auto: AutoRemovalPlanConfig,
    representatives: list[str],
    conversions: list[Any],
    elements: dict[str, list[str]],
    jobs: list[Job] | None = None,
) -> tuple[Flow, Any]:
    """
    The ``auto_removal_plan`` sub-flow: ``jobs`` (extra H0 conversions, if any) and the plan job, which takes the
    representatives' conversion outputs (or equivalent dicts). Returns it and the reference to the plan payload.
    """
    plan_job = make_auto_removal_plan(
        representatives=conversions,
        output_dir=str(Path(auto.output_root)),
        tier=auto.tier,
        tolerance_meV=auto.tolerance_meV,
        window_factor=auto.window_factor,
        n_kpoints=auto.n_kpoints,
        kpoints=None if auto.kpoints is None else [list(k) for k in auto.kpoints],
        elements=sorted(set().union(*elements.values())),
    )
    plan_job.name = AUTO_REMOVAL_PLAN_JOB_NAME
    flow = Flow(jobs=[*(jobs or []), plan_job], name="auto_removal_plan", output=plan_job.output)
    return flow, plan_job.output["removal_plan"]


def _check_auto_plan_stage(config: ProjectDeephInputsConfig, second: ProjectDeephInputsConfig | None) -> None:
    """AutoRemovalPlanConfig only in the first (Schur) stage, never inside a ProjectionRemovalPlanConfig."""
    reject_auto_removal_plan_in(config.removal_plan)
    if second is not None:
        if isinstance(second.removal_plan, AutoRemovalPlanConfig):
            raise ValueError(
                "AutoRemovalPlanConfig only makes stage-1 (Schur) plans: the second projection needs a "
                "user-written plan"
            )
        reject_auto_removal_plan_in(second.removal_plan)
    if isinstance(config.removal_plan, AutoRemovalPlanConfig) and config.reduction_mode != "schur":
        raise ValueError(
            f"AutoRemovalPlanConfig makes Schur plans, but the projection's reduction_mode is "
            f"{config.reduction_mode!r}"
        )


def _deeph_root_auto_plan_flow(
    auto: AutoRemovalPlanConfig, deeph_inputs_root: Path, structure_names: list[str], flow_name: str
) -> tuple[Flow, Any]:
    """
    Auto plan for the projection-only flows, which start from converted data: the representatives' FHI-aims run
    folders (free-atom levels and basis types, which a DeepH root does not have) come from ``auto.aims_run_dirs``.
    """
    if auto.aims_run_dirs is None:
        raise ValueError(
            f"{flow_name} starts from a DeepH root, which has no aims.out / basis-indices.out: give "
            "AutoRemovalPlanConfig(aims_run_dirs=...) (a folder with one FHI-aims run per structure name, or a "
            "{structure name: run folder} mapping) for the structures that may serve as representatives"
        )
    run_dirs = (
        {name: Path(path) for name, path in auto.aims_run_dirs.items()}
        if isinstance(auto.aims_run_dirs, Mapping)
        else {name: Path(auto.aims_run_dirs) / name for name in structure_names
              if (Path(auto.aims_run_dirs) / name).is_dir()}
    )
    elements: dict[str, list[str]] = {}
    sizes: dict[str, int] = {}
    for name in structure_names:
        with open(deeph_inputs_root / name / DEEPX_INFO_FILENAME, encoding="utf-8") as f:
            info = json.load(f)
        elements[name] = sorted(info["elements_orbital_map"])
        sizes[name] = int(info["orbits_quantity"])
    with_runs = [name for name in structure_names if name in run_dirs]
    missing = sorted(set().union(*elements.values()) - set().union(*(elements[n] for n in with_runs)))
    if missing:
        raise ValueError(
            f"AutoRemovalPlanConfig.aims_run_dirs has FHI-aims runs for {with_runs}, which do not contain "
            f"{missing}: add the run folders of structures containing them"
        )
    if auto.representatives is not None:
        no_run = [n for n in auto.representatives if n in elements and n not in run_dirs]
        if no_run:
            raise ValueError(f"representatives {no_run} have no FHI-aims run folder in aims_run_dirs")
    representatives = select_representatives(
        {n: elements[n] for n in with_runs}, sizes, override=auto.representatives
    )
    for name in representatives:
        try:
            usable_hamiltonian(deeph_inputs_root / name)
        except ValueError as err:
            raise ValueError(f"representative {name!r}: {err}") from None
        for needed in ("aims.out", "basis-indices.out", "geometry.in"):
            if not any((run_dirs[name] / f).is_file() for f in (needed, f"{needed}.gz")):
                raise ValueError(f"{run_dirs[name]} (run of representative {name!r}) has no {needed}")
    conversions = [
        {"structure_name": n, "input_dir": str(run_dirs[n]), "deeph_dir": str(deeph_inputs_root / n)}
        for n in representatives
    ]
    logger.info(f"{flow_name}: automatic removal plan from {representatives}")
    return _auto_plan_sub_flow(auto, representatives, conversions, elements)


@dataclass
class GenerateAimsDFTData:
    """
    Create a flow for FHI-aims calculations, output collection, and optional
    DeepH input conversion.

    Every structure is handled independently: the flow contains one sub-flow per
    structure, named after the structure, chaining

        aims_static_<name> -> collect_<name> -> convert_<name> (optional)

    Each job depends only on the previous job of the same structure, so a
    structure is collected and converted as soon as its own AIMS run finishes,
    and a failed structure does not block the others.

    Two modes are supported:

    - Run-and-collect: provide ``aims_maker`` and ``structures_path``. Structures
      are read and named with :func:`load_structures`, AIMS jobs are launched, and
      each produced run directory is moved into ``collected_runs_root / <name>``.
    - Collect-only: provide ``source_run_dirs`` and set ``aims_maker`` to ``None``.
      Each existing run directory is moved into ``collected_runs_root`` under its
      own directory name.

    If ``aims_to_deeph_config`` is provided, each collected run is converted to
    DeepH format with ``PeriodicAimsDataTranslator.transfer_one_aims_to_deeph``.

    ``aims_kwargs`` are applied only when a ``StaticMaker`` is used. K-point
    sampling can be provided either as a direct ``kgrid`` or as richer sampling
    settings through ``kpoints_updates`` or ``user_kpoints_settings``; those are
    resolved into an AIMS k-point payload before job construction. Provide either
    ``kgrid`` or a k-point sampling payload, not both. Alternatively, set
    ``kgrid_from_structure=True`` to use each frame's ``info["k_grid"]`` when
    ``structures_path`` is a trajectory file (e.g. extxyz).

    Wrapper flows can extend each structure's chain by calling
    :meth:`structure_entries` and :meth:`make_structure_jobs` directly.
    """

    structures_path: str | Path | None = None
    structure_pattern: str = "*"
    structure_file_format: FileFormats = "poscar"
    name: str = "generate_aims_dft_data"
    aims_kwargs: dict[str, Any] = field(default_factory=dict)
    kgrid: tuple[int, int, int] | None = None
    kpoints_updates: dict[str, Any] | None = None
    user_kpoints_settings: dict[str, Any] | Any | None = None
    force_gamma: bool = True
    force_2d: bool = False
    force_1d: bool = False
    symprec: float = 1e-5
    kgrid_from_structure: bool = False
    aims_maker: Maker | None = field(
        default_factory=lambda: StaticMaker(input_set_generator=StaticSetGenerator())
    )
    collected_runs_root: str | Path = "./aims_calculations"
    source_run_dirs: list[str | Path] | None = None
    aims_to_deeph_config: ConvertAimsToDeephConfig | None = None

    def __post_init__(self):
        merged_aims_kwargs = {**DEFAULT_AIMS_KWARGS, **self.aims_kwargs}
        if (
            self.aims_maker is not None
            and "output_rs_matrices_h0" in merged_aims_kwargs
            and str(merged_aims_kwargs.get("output_rs_matrices", "")).strip().lower() == "hdf5"
        ):
            # fail before any AIMS run rather than at the conversion of every structure
            raise ValueError(H0_HDF5_UNSUPPORTED)

        if self.force_2d and self.force_1d:
            raise ValueError("force_2d and force_1d are mutually exclusive.")

        if self.structure_file_format and self.structure_file_format not in get_args(FileFormats):
            raise ValueError(
                f"Unsupported structure_file_format: {self.structure_file_format}. "
                f"Supported formats are: {[fmt for fmt in get_args(FileFormats)]}"
            )

        if self.aims_maker is not None and self.structures_path is None:
            raise ValueError(
                "structures_path is required when aims_maker is provided to run new "
                "AIMS jobs."
            )

        if self.aims_maker is None and not self.source_run_dirs:
            raise ValueError(
                "Provide aims_maker to run AIMS jobs or source_run_dirs to collect "
                "existing runs."
            )

        if self.kgrid is not None and (self.kpoints_updates or self.user_kpoints_settings not in (None, {})):
            raise ValueError("Provide either kgrid or k-point sampling settings, not both.")
        if self.kgrid_from_structure and (
            self.kgrid is not None or self.kpoints_updates
            or self.user_kpoints_settings not in (None, {})
        ):
            raise ValueError(
                "kgrid_from_structure cannot be combined with kgrid or k-point sampling settings."
            )
        if (
            self.aims_maker is not None
            and not isinstance(self.aims_maker, (StaticMaker, OvlOnlyAimsMaker))
            and (self.aims_kwargs or self.kgrid is not None or self.kpoints_updates
                 or self.user_kpoints_settings not in (None, {}) or self.kgrid_from_structure)
        ):
            raise ValueError(
                "aims_kwargs and k-point sampling options are only supported with StaticMaker. "
                "Provide a configured custom maker or use the default StaticMaker path."
            )

        self.aims_kwargs = merged_aims_kwargs

    def structure_entries(self) -> list[tuple[str, Structure | Path]]:
        """
        Return ``(structure_name, source)`` for every structure of the flow.

        ``source`` is a ``Structure`` in run-and-collect mode and an existing run
        directory in collect-only mode.
        """
        if self.aims_maker is not None:
            if self.structures_path is None:
                raise ValueError(
                    "structures_path is required when aims_maker is provided to run new "
                    "AIMS jobs."
                )
            return list(
                load_structures(
                    self.structures_path, self.structure_pattern, self.structure_file_format
                )
            )

        entries: list[tuple[str, Structure | Path]] = [
            (Path(path).name, Path(path)) for path in self.source_run_dirs or []
        ]
        names = [name for name, _ in entries]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"Duplicate run directory names in source_run_dirs: {duplicates}")
        return entries

    def make_structure_jobs(
        self, structure_name: str, source: Structure | Path
    ) -> tuple[list[Job], dict[str, Any]]:
        """
        Build the AIMS -> collect -> convert chain of a single structure.

        Returns the jobs and a dict of their outputs with keys ``aims`` (``None`` in
        collect-only mode), ``collection`` and ``deeph`` (``None`` without
        ``aims_to_deeph_config``).
        """
        jobs: list[Job] = []
        aims_output = None

        if isinstance(source, Structure):
            if self.aims_maker is None:
                raise ValueError("aims_maker is required to run AIMS on a Structure.")
            aims_job = build_aims_dft_job(
                source,
                structure_name,
                self.aims_maker,
                aims_kwargs=self.aims_kwargs,
                kgrid=self.kgrid,
                kpoints_updates=self.kpoints_updates,
                user_kpoints_settings=self.user_kpoints_settings,
                force_gamma=self.force_gamma,
                force_2d=self.force_2d,
                force_1d=self.force_1d,
                symprec=self.symprec,
                kgrid_from_structure=self.kgrid_from_structure,
            )
            jobs.append(aims_job)
            aims_output = aims_job.output
            source_run_dir = cast(str, aims_job.output.dir_name)
        else:
            source_run_dir = str(source)

        collect_job = cast(
            Job,
            collect_aims_output(
                source_run_dir=source_run_dir,
                structure_name=structure_name,
                collected_runs_root=self.collected_runs_root,
            ),
        )
        collect_job.name = f"collect_{structure_name}"
        jobs.append(collect_job)

        convert_output = None
        if self.aims_to_deeph_config is not None:
            convert_job = cast(
                Job,
                convert_aims_to_deeph_structure(
                    structure_name=structure_name,
                    input_root=self.collected_runs_root,
                    output_dir=self.aims_to_deeph_config.output_dir,
                    export_rho=self.aims_to_deeph_config.export_rho,
                    export_r=self.aims_to_deeph_config.export_r,
                    h0=self.aims_to_deeph_config.h0,
                    dummy_hamiltonian=self.aims_to_deeph_config.dummy_hamiltonian,
                    keep_h0=self.aims_to_deeph_config._keep_h0,
                    collection_output=collect_job.output,
                ),
            )
            convert_job.name = f"convert_{structure_name}"
            jobs.append(convert_job)
            convert_output = convert_job.output

        outputs = {
            "aims": aims_output,
            "collection": collect_job.output,
            "deeph": convert_output,
        }
        return jobs, outputs

    def flow_output(self, by_structure: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Assemble the flow-level output from the per-structure outputs."""
        return {
            "aims_kwargs": self.aims_kwargs,
            "collected_runs_root": str(Path(self.collected_runs_root).resolve()),
            "deeph_inputs_root": (
                str(Path(self.aims_to_deeph_config.output_dir).resolve())
                if self.aims_to_deeph_config is not None
                else None
            ),
            "structure_names": list(by_structure),
            "by_structure": by_structure,
        }

    def make(self) -> Flow:
        structure_flows: list[Flow] = []
        by_structure: dict[str, dict[str, Any]] = {}
        for structure_name, source in self.structure_entries():
            jobs, outputs = self.make_structure_jobs(structure_name, source)
            structure_flows.append(Flow(jobs=jobs, name=structure_name, output=outputs))
            by_structure[structure_name] = outputs

        logger.info(f"{self.name}: {len(by_structure)} structures")
        return Flow(
            jobs=structure_flows, name=self.name, output=self.flow_output(by_structure)
        )


@dataclass
class GenerateProjectedDeephInputs:
    """
    Create a projection-only flow over an existing DeepH input root.

    One projection job is created per matched child directory. With an
    ``AutoRemovalPlanConfig`` (and its ``aims_run_dirs``) as the removal plan, a
    ``projection_schur_auto_removal_plan`` job makes the plan first and every
    projection waits for it.
    """

    deeph_inputs_root: str | Path
    projection_config: ProjectDeephInputsConfig
    name: str = "generate_projected_deeph_inputs"

    def make(self) -> Flow:
        reject_kgrid_from_structure(self.projection_config, type(self).__name__)
        deeph_inputs_root = Path(self.deeph_inputs_root)
        if not deeph_inputs_root.is_dir():
            raise ValueError(f"DeepH input root does not exist: {deeph_inputs_root}")

        structure_names = sorted(
            path.name
            for path in deeph_inputs_root.glob(self.projection_config.structure_pattern)
            if path.is_dir()
        )
        if not structure_names:
            raise ValueError(
                "No DeepH structure directories found under "
                f"{deeph_inputs_root} matching pattern {self.projection_config.structure_pattern}"
            )

        _check_auto_plan_stage(self.projection_config, None)
        auto_flow = auto_plan = None
        if isinstance(self.projection_config.removal_plan, AutoRemovalPlanConfig):
            auto_flow, auto_plan = _deeph_root_auto_plan_flow(
                self.projection_config.removal_plan, deeph_inputs_root, structure_names, self.name
            )

        projection_jobs: list[Job] = []
        for structure_name in structure_names:
            removal_plan = auto_plan if auto_flow is not None else resolve_projection_removal_plan(
                structure_name=structure_name,
                removal_plan=self.projection_config.removal_plan,
            )
            projection_job = run_projection_for_structure(
                structure_name=structure_name,
                deeph_inputs_root=deeph_inputs_root,
                projected_root=self.projection_config.output_root,
                removal_plan=removal_plan,
                kgrid=self.projection_config.kgrid,
                user_kpoints_settings=self.projection_config.user_kpoints_settings,
                force_2d=self.projection_config.force_2d,
                force_1d=self.projection_config.force_1d,
                reduction_mode=self.projection_config.reduction_mode,
                overlap_only=self.projection_config.overlap_only,
                write_dummy_hamiltonian=self.projection_config.write_dummy_hamiltonian,
                n_workers=self.projection_config.n_workers,
                project_h0=self.projection_config.project_h0,
            )
            projection_job = set_projection_job_name(
                projection_job,
                structure_name=structure_name,
                reduction_mode=self.projection_config.reduction_mode,
            )
            projection_jobs.append(projection_job)

        outputs = {
            "deeph_inputs_root": str(deeph_inputs_root.resolve()),
            "projected_root": str(Path(self.projection_config.output_root).resolve()),
            "structure_names": structure_names,
            "projection_results": [job.output for job in projection_jobs],
            "auto_removal_plan": None if auto_flow is None else auto_flow.output,
        }
        logger.info(f"{self.name}: {len(structure_names)} structures under {deeph_inputs_root}")
        return Flow(
            jobs=([] if auto_flow is None else [auto_flow]) + projection_jobs, name=self.name, output=outputs
        )
