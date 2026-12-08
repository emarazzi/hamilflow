import copy
import gzip
import logging
import shutil
from collections.abc import Sequence
from fnmatch import fnmatch
from pathlib import Path
from shutil import move, rmtree
from typing import Any, Literal

import numpy as np
from atomate2.aims.jobs.core import StaticMaker
from deepx_dock.CONSTANT import DEEPX_HAMILTONIAN_FILENAME
from deepx_dock.convert.fhi_aims.aims_to_deeph import PeriodicAimsDataTranslator
from jobflow.core.job import Job, job
from jobflow.core.maker import Maker
from pymatgen.core import Structure
from pymatgen.io.aims.sets.core import StaticSetGenerator

from hamilflow.dft_workflows.aims_makers import OvlOnlyAimsMaker

from .._constants import DEEPX_HAMILTONIAN0_FILENAME
from .._logging import job_logging
from ..projection import (
    ProjectionConfig,
    ReductionMode,
    RemovalPlanLike,
    run_projection,
)
from ..projection.io import zero_h5_entries
from .kpoints import get_ksampling

logger = logging.getLogger(__name__)

# How the conversion treats H0 files (see convert_aims_to_deeph_structure)
type H0Mode = Literal["auto", "off"]


def _gunzip_in_place(root: Path) -> None:
    """
    atomate2 gzips run outputs (control.in.gz, ...); deepx_dock expects plain files.

    The raw ``rs_*`` matrices are restored too: ``_compress_raw`` gzips them after a
    conversion, so converting the same run again needs them back.
    """
    names = ["control.in", "geometry.in", "aims.out", "basis-indices.out"]
    names += [gz.name[: -len(".gz")] for gz in sorted(root.glob("rs_*.gz"))]
    for name in names:
        gz = root / f"{name}.gz"
        out = root / name
        if gz.exists() and not out.exists():
            with gzip.open(gz, "rb") as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo)


# Raw FHI-aims Hamiltonian files: plain, plain spin-collinear (up first), HDF5, HDF5 spin-collinear.
_AIMS_H_FILES = ("rs_hamiltonian.out", "rs_hamiltonian_up.out", "rs_hamiltonian.h5", "rs_hamiltonian_up.h5")
# The same for H0, the Hamiltonian of the superposition of free-atom densities, written before the
# SCF by the patched FHI-aims keyword ``output_rs_matrices_h0`` (see the README).
_AIMS_H0_PLAIN_FILES = ("rs_hamiltonian0.out", "rs_hamiltonian0_up.out")
_AIMS_H0_HDF5_FILES = ("rs_hamiltonian0.h5", "rs_hamiltonian0_up.h5", "rs_hamiltonian0_down.h5")

# deepx-dock 0.9.12 reads the HDF5 H0 with its plain-text reader (``_read_ham0_hdf5`` calls
# ``_read_mx_val``), so export_H0 fails on HDF5 runs with a UnicodeDecodeError.
H0_HDF5_UNSUPPORTED = (
    "H0 in HDF5 (output_rs_matrices hdf5 with output_rs_matrices_h0) cannot be converted: deepx-dock 0.9.12 "
    "reads the HDF5 H0 file with its plain-text reader (_read_ham0_hdf5 calls _read_mx_val). Use "
    "'output_rs_matrices plain' for runs with H0, or convert with h0='off', which ignores (throws away) H0 "
    "and converts H as it is."
)


def _has_any(run_dir: Path, names: Sequence[str]) -> bool:
    return any((run_dir / name).is_file() for name in names)


def _compress_raw(d: Path) -> None:
    """Free space after conversion: gzip raw rs_* matrices, drop the unzipped copies."""
    for f in d.glob("rs_*"):
        if f.is_file() and f.suffix != ".gz":
            with open(f, "rb") as fi, gzip.open(f"{f}.gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            f.unlink()
    for n in ("control.in", "geometry.in", "aims.out"):
        if (d / f"{n}.gz").exists():
            (d / n).unlink(missing_ok=True)


def kgrid_from_properties(structure: Structure, structure_name: str) -> tuple[int, int, int]:
    """Return the ``k_grid`` stored in ``structure.properties`` (from ``atoms.info``)."""
    k_grid = (structure.properties or {}).get("k_grid")
    if k_grid is None:
        raise ValueError(
            f"[{structure_name}] kgrid_from_structure is set but the structure has no 'k_grid' "
            "entry; add info['k_grid'] to every frame of the trajectory file."
        )
    values = [int(v) for v in np.ravel(k_grid)]
    if len(values) != 3 or any(v < 1 for v in values):
        raise ValueError(f"[{structure_name}] k_grid must be three positive integers, got: {k_grid}")
    return (values[0], values[1], values[2])


def build_aims_dft_job(
    structure: Structure,
    structure_name: str,
    aims_maker: Maker,
    aims_kwargs: dict[str, Any] | None = None,
    kgrid: tuple[int, int, int] | None = None,
    kpoints_updates: dict[str, Any] | None = None,
    user_kpoints_settings: dict[str, Any] | Any | None = None,
    force_gamma: bool = True,
    force_2d: bool = False,
    force_1d: bool = False,
    symprec: float = 0.01,
    kgrid_from_structure: bool = False,
) -> Job:
    """
    Build the AIMS static job for a single structure.

    With ``kgrid_from_structure=True`` the k-grid is read from
    ``structure.properties["k_grid"]``, which holds ``atoms.info["k_grid"]`` for
    structures loaded from a trajectory file (e.g. extxyz).
    """
    if kgrid_from_structure:
        if kgrid is not None or kpoints_updates or user_kpoints_settings not in (None, {}):
            raise ValueError(
                "kgrid_from_structure cannot be combined with kgrid or k-point sampling settings."
            )
        kgrid = kgrid_from_properties(structure, structure_name)
    if kgrid is not None and (kpoints_updates or user_kpoints_settings not in (None, {})):
        raise ValueError("Provide either kgrid or k-point sampling settings, not both.")

    structure_aims_kwargs = dict(aims_kwargs or {})
    # Handle special case: if any fractional coordinate is near 0.5, translate slightly to avoid symmetry issues
    if np.any(np.abs((structure.frac_coords % 1.0) - 0.5) < 1e-3):
        structure = structure.copy()
        structure.translate_sites(
            list(range(len(structure))),
            [0.0137] * 3,
            frac_coords=True,
            to_unit_cell=True,
        )
    kpoints_settings = get_ksampling(
        structure=structure,
        kpoints_updates={"k_grid": kgrid} if kgrid is not None else kpoints_updates,
        user_kpoints_settings=user_kpoints_settings,
        force_gamma=force_gamma,
        force_2d=force_2d,
        force_1d=force_1d,
        symprec=symprec,
    )
    # Merge k-point settings into aims_kwargs for StaticSetGenerator if applicable
    if kpoints_settings is not None:
        structure_aims_kwargs.update(kpoints_settings)

    if isinstance(aims_maker, (StaticMaker, OvlOnlyAimsMaker)):
        maker = copy.deepcopy(aims_maker)
        maker.input_set_generator = StaticSetGenerator(user_params=structure_aims_kwargs)
        aims_job = maker.make(structure)
    else:
        if structure_aims_kwargs or kpoints_settings is not None:
            raise ValueError(
                "aims_kwargs and k-point sampling options are only supported with StaticMaker. "
                "Provide a configured custom maker or use the default StaticMaker path."
            )
        aims_job = aims_maker.make(structure)
    aims_job.name = f"aims_static_{structure_name}"
    return aims_job


def build_aims_dft_jobs(
    structures: Sequence[tuple[str, Structure]],
    aims_maker: Maker,
    **kwargs: Any,
) -> list[Job]:
    """
    Build one AIMS static job per ``(structure_name, structure)`` entry.

    ``kwargs`` are forwarded to :func:`build_aims_dft_job`. Use
    :func:`hamilflow.dft_workflows.utils.load_structures` to produce ``structures``.
    """
    return [
        build_aims_dft_job(structure, structure_name, aims_maker, **kwargs)
        for structure_name, structure in structures
    ]


@job
def collect_aims_output(
    source_run_dir: str | Path,
    structure_name: str,
    collected_runs_root: str | Path,
) -> dict[str, str]:
    """Move one AIMS run directory to ``collected_runs_root / structure_name``."""
    with job_logging():
        source_path = str(source_run_dir)
        # Strip cluster name if path is remote (e.g., "cluster.host.com:/path/to/dir")
        if ":" in source_path and not source_path.startswith("/"):
            source_path = source_path.split(":", 1)[1]

        source_dir = Path(source_path)
        if not source_dir.is_dir():
            raise ValueError(f"AIMS output directory does not exist: {source_dir}")

        output_root = Path(collected_runs_root)
        output_root.mkdir(parents=True, exist_ok=True)

        target_dir = output_root / structure_name
        if target_dir.exists():
            logger.warning(f"[{structure_name}] replacing the previously collected run in {target_dir}")
            rmtree(target_dir)

        moved_dir = Path(move(str(source_dir), str(target_dir)))
        logger.info(f"[{structure_name}] moved AIMS run {source_dir} to {moved_dir}")

        return {
            "structure_name": structure_name,
            "collected_dir": str(moved_dir.resolve()),
            "collected_runs_root": str(output_root.resolve()),
        }


@job
def convert_aims_to_deeph_structure(
    structure_name: str,
    input_root: str | Path,
    output_dir: str | Path,
    export_rho: bool = False,
    export_r: bool = False,
    h0: H0Mode = "auto",
    dummy_hamiltonian: bool = False,
    keep_h0: bool = False,
    collection_output: dict[str, str] | None = None,
    minus_H0: bool = False,
    upstream_output: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Convert one collected AIMS run directory into DeepH format.

    H0 (``h0="auto"``, the default): when the run directory holds both the
    converged Hamiltonian (``rs_hamiltonian*``) and H0 (``rs_hamiltonian0*``,
    written by the patched FHI-aims keyword ``output_rs_matrices_h0``), the
    output gets ``hamiltonian.h5 = H - H0`` (Delta H, what the models learn)
    and ``hamiltonian0.h5 = H0`` (deepx_dock's ``export_H0`` and ``minus_H0``).
    In converted and projected data, ``hamiltonian0.h5`` next to
    ``hamiltonian.h5`` therefore means the latter is Delta H (not in ensemble
    member folders, where ``hamiltonian0.h5`` is linked next to the
    predictions of any model). ``h0="off"`` converts H as is and ignores H0
    files. A run with H0 but no H (killed during the SCF) is an error, and so
    is H0 in HDF5 (``H0_HDF5_UNSUPPORTED``: a deepx-dock 0.9.12 bug).

    ``minus_H0`` is deprecated (kept so that conversion jobs stored by earlier
    versions, which pass ``minus_H0=False``, still run): ``True`` is an error.

    With ``dummy_hamiltonian=True`` (overlap-only runs) the ``entries`` of the
    converted ``hamiltonian.h5`` are replaced by zeros that take no disk space,
    keeping its shape, dtype and block layout. With ``keep_h0=True`` as well,
    the converted Hamiltonian is first moved to ``hamiltonian0.h5``: in an
    ``output_rs_matrices_stop`` run of the patched FHI-aims, ``rs_hamiltonian``
    is H0 (written before the SCF), so the structure gets its H0 and a zero
    Delta H placeholder. ``keep_h0`` is only valid with ``dummy_hamiltonian``.

    ``collection_output`` is the output of this structure's ``collect_aims_output``
    job. It makes this job wait for that collection only (not for other
    structures) and overrides ``input_root``.

    ``upstream_output``: a dependency-only payload, e.g. the output of another
    conversion of the same run folder, which must finish first (both unzip and
    re-zip the raw files of the folder).
    """
    with job_logging():
        _ = upstream_output  # dependency token only
        if minus_H0:
            raise ValueError(
                "minus_H0 is no longer supported: on its own it subtracted H0 and threw it away. Use h0='auto' "
                "(the default), which writes hamiltonian.h5 = H - H0 and hamiltonian0.h5 = H0 whenever the run "
                "has H0 (ConvertAimsToDeephConfig(h0=...) in the flows)."
            )
        if h0 not in ("auto", "off"):
            raise ValueError(f"h0 must be 'auto' or 'off', got {h0!r}")
        if keep_h0 and not dummy_hamiltonian:
            raise ValueError("keep_h0 requires dummy_hamiltonian (overlap-only runs, whose H is H0).")
        if collection_output is not None:
            collected_root = collection_output.get("collected_runs_root")
            if not isinstance(collected_root, str):
                raise ValueError("collection_output is missing 'collected_runs_root'.")
            input_root = collected_root

        input_root = Path(input_root)
        if not input_root.is_dir():
            raise ValueError(f"Input directory does not exist: {input_root}")
        run_dir = input_root / structure_name
        _gunzip_in_place(run_dir)

        export_h0 = False
        if h0 == "auto" and _has_any(run_dir, _AIMS_H0_PLAIN_FILES + _AIMS_H0_HDF5_FILES):
            if _has_any(run_dir, _AIMS_H0_HDF5_FILES):
                raise ValueError(f"[{structure_name}] {run_dir}: {H0_HDF5_UNSUPPORTED}")
            if not _has_any(run_dir, _AIMS_H_FILES):
                raise ValueError(
                    f"[{structure_name}] {run_dir} has H0 (rs_hamiltonian0*) but no converged Hamiltonian "
                    "(rs_hamiltonian*): the run probably stopped during the SCF. Rerun it, or convert it "
                    "with h0='off' after removing the H0 files if only S is needed."
                )
            export_h0 = True

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        ierr = PeriodicAimsDataTranslator.transfer_one_aims_to_deeph(
            dir_name=structure_name,
            aims_path=input_root,
            deeph_path=output_dir,
            export_rho=export_rho,
            export_r=export_r,
            export_H0=export_h0,
            minus_H0=export_h0,
        )

        hamiltonian_file = output_dir / structure_name / DEEPX_HAMILTONIAN_FILENAME
        hamiltonian0_file = output_dir / structure_name / DEEPX_HAMILTONIAN0_FILENAME
        if export_h0:
            logger.info(f"[{structure_name}] H0 found: wrote Delta H = H - H0 to {hamiltonian_file.name} "
                        f"and H0 to {hamiltonian0_file.name}")
        elif hamiltonian0_file.exists():
            # left by an earlier conversion of this structure: it would be taken for this H's H0
            logger.warning(f"[{structure_name}] removing the stale {hamiltonian0_file}")
            hamiltonian0_file.unlink()

        if dummy_hamiltonian and hamiltonian_file.exists():
            if keep_h0 and not export_h0:
                hamiltonian_file.replace(hamiltonian0_file)
                zero_h5_entries(hamiltonian0_file, out_path=hamiltonian_file)
                logger.info(f"[{structure_name}] kept the overlap-only run's H as H0 in {hamiltonian0_file.name}")
            else:
                zero_h5_entries(hamiltonian_file)
        has_h0 = hamiltonian0_file.exists()

        if (output_dir / structure_name / "overlap.h5").exists() and hamiltonian_file.exists():
            _compress_raw(input_root / structure_name)
        elif not (output_dir / structure_name / "overlap.h5").exists():
            logger.warning(f"[{structure_name}] no overlap.h5 in {output_dir / structure_name} after conversion")
        logger.info(f"[{structure_name}] converted {input_root / structure_name} to DeepH format in "
                    f"{output_dir / structure_name} (ierr={ierr})")

        return {
            "structure_name": structure_name,
            "input_dir": str((input_root / structure_name).resolve()),
            "deeph_inputs_root": str(output_dir.resolve()),
            "deeph_dir": str((output_dir / structure_name).resolve()),
            "ierr": ierr,
            "has_h0": has_h0,
        }


def resolve_structure_removal_plan(
    structure_name: str,
    default_plan: RemovalPlanLike,
    per_structure: dict[str, RemovalPlanLike] | None = None,
    pattern_overrides: dict[str, RemovalPlanLike] | None = None,
) -> RemovalPlanLike:
    """
    Resolve the removal plan for one structure directory.

    Precedence is deterministic and intentionally simple:
    1) exact per_structure match
    2) first matching glob pattern (sorted by pattern key)
    3) default_plan
    """
    if per_structure and structure_name in per_structure:
        return per_structure[structure_name]

    if pattern_overrides:
        for pattern in sorted(pattern_overrides):
            if fnmatch(structure_name, pattern):
                return pattern_overrides[pattern]

    return default_plan


def set_projection_job_name(
    job_obj: Job, structure_name: str, reduction_mode: ReductionMode
) -> Job:
    """Assign a stable, human-readable name to a projection Job.

    We intentionally avoid reading internal JobFlow state such as ``_kwargs``
    because those are implementation details and may not include every argument.
    The values are known at the creation site and are the right source of truth.
    """
    job_obj.name = f"projection_{reduction_mode}_{structure_name}"
    return job_obj


@job
def run_projection_for_structure(
    structure_name: str,
    deeph_inputs_root: str | Path,
    projected_root: str | Path,
    removal_plan: RemovalPlanLike,
    kgrid: tuple[int, int, int] | None = None,
    user_kpoints_settings: dict[str, Any] | Any | None = None,
    force_2d: bool = False,
    force_1d: bool = False,
    reduction_mode: ReductionMode = "schur",
    overlap_only: bool = False,
    write_dummy_hamiltonian: bool = False,
    n_workers: int | None = None,
    deeph_conversion_output: dict[str, Any] | None = None,
    project_h0: bool = True,
    upstream_projection_output: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run projection for one converted DeepH subdirectory.

    ``deeph_conversion_output`` is optional: pass the output of this structure's
    ``convert_aims_to_deeph_structure`` job to depend on that conversion only. Its
    ``deeph_inputs_root`` overrides ``deeph_inputs_root``.

    ``upstream_projection_output`` is an optional dependency-only payload used
    to force ordering between projection stages in multi-step workflows.
    """
    with job_logging():
        # Kept as a dependency token for chained projection stages.
        _ = upstream_projection_output

        if deeph_conversion_output is not None:
            if "deeph_inputs_root" not in deeph_conversion_output:
                raise ValueError("deeph_conversion_output is missing 'deeph_inputs_root'.")
            deeph_root = deeph_conversion_output["deeph_inputs_root"]
            if not isinstance(deeph_root, str):
                raise ValueError(
                    "deeph_conversion_output['deeph_inputs_root'] must be a string."
                )
            deeph_inputs_root = deeph_root

        if reduction_mode not in ("schur", "truncate"):
            raise ValueError(
                f"Unsupported reduction_mode '{reduction_mode}'. Expected 'schur' or 'truncate'."
            )

        deeph_inputs_root = Path(deeph_inputs_root)
        input_dir = deeph_inputs_root / structure_name
        if not input_dir.is_dir():
            raise ValueError(f"DeepH structure directory does not exist: {input_dir}")

        projected_root = Path(projected_root)
        output_dir = projected_root / structure_name

        kgrid_3: tuple[int, int, int] | None = None
        if kgrid is not None:
            if len(kgrid) != 3:
                raise ValueError(f"kgrid must contain exactly three integers, got: {kgrid}")
            kgrid_3 = (int(kgrid[0]), int(kgrid[1]), int(kgrid[2]))

        result = run_projection(
            config=ProjectionConfig(
                input_dir=input_dir,
                output_dir=output_dir,
                kgrid=kgrid_3,
                user_kpoints_settings=user_kpoints_settings,
                force_2d=force_2d,
                force_1d=force_1d,
                reduction_mode=reduction_mode,
                overlap_only=overlap_only,
                write_dummy_hamiltonian=write_dummy_hamiltonian,
                n_workers=n_workers,
                project_h0=project_h0,
            ),
            removal_plan=removal_plan,
        )

        payload = result.to_dict()
        payload["structure_name"] = structure_name
        return payload


# Name of the automatic removal-plan job: starts like the Schur projections, so that
# set_run_config(name_filter="projection_schur") gives it their worker and resources (never the login-node one).
AUTO_REMOVAL_PLAN_JOB_NAME = "projection_schur_auto_removal_plan"


@job
def make_auto_removal_plan(
    representatives: list[dict[str, Any]],
    output_dir: str | Path,
    tier: str | float = "core",
    tolerance_meV: float = 10.0,
    window_factor: float = 1.0,
    n_kpoints: int = 4,
    kpoints: Sequence[Sequence[float]] | None = None,
    elements: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Make the stage-1 (Schur) removal plan of a dataset from its representative structures.

    ``representatives``: the outputs of their ``convert_aims_to_deeph_structure`` jobs (``structure_name``,
    ``input_dir`` = the collected FHI-aims run, ``deeph_dir`` = its conversion, with H0 as ``hamiltonian0.h5`` or
    else a non-zero ``hamiltonian.h5``, used in that order). ``elements``: every element of the dataset, which the representatives must contain.
    See :func:`hamilflow.projection.auto_plan.auto_removal_plan`; the plan and the report are written to
    ``output_dir``. The output holds the plan payload (``removal_plan``, what the projections take), the file
    paths and a short summary (the full report is in its file).
    """
    from ..projection.auto_plan import auto_removal_plan

    with job_logging():
        structures = [
            {"name": rep["structure_name"], "aims_dir": rep["input_dir"], "deeph_dir": rep["deeph_dir"]}
            for rep in representatives
        ]
        result = auto_removal_plan(
            structures,
            tier=tier,
            tolerance_meV=tolerance_meV,
            window_factor=window_factor,
            n_kpoints=n_kpoints,
            kpoints=kpoints,
            output_dir=output_dir,
            elements=elements,
        )
        report = result.report
        final = report["iterations"][-1]
        return {
            "removal_plan": result.removal_plan,
            "plan_path": str(result.plan_path),
            "report_path": str(result.report_path),
            "representatives": [s["name"] for s in structures],
            "proposed": report["proposed"],
            "final": report["final"],
            "dropped": [it["dropped"] for it in report["iterations"] if "dropped" in it],
            "max_abs_error_meV": final["max_abs_error_meV"],
            "hamiltonian": {name: check["hamiltonian"] for name, check in final["checks"].items()},
        }
