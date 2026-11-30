from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from pymatgen.core import Structure

from hamilflow.band_structures import SparseBandDataGenerator
from hamilflow.band_structures.band_calculation import (
    get_band_conf_from_file,
    get_band_conf_from_struc,
    get_hamiltonian,
)
from hamilflow.sparse_hamiltonian.dense_backend import (
    GPU_MIN_DIM,
    gpu_use_reported,
    workers_gpu_memory,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BandStructurePaths:
    """Filesystem locations for one band-structure calculation."""

    structure_path: Path
    workdir: Path
    output_path: Path


@dataclass(frozen=True)
class BatchOptions:
    """Configuration for a batch run over multiple independent directories."""

    parent_dir: Path
    pattern: str
    structure_filename: str
    k_path_parent_dir: Path | None
    k_path_filename: str
    output_filename: str
    workers: int
    add_h0: bool = False


def build_band_structure(paths: BandStructurePaths, options: BatchOptions):
    """Build the band structure object for one input directory."""
    if not paths.structure_path.exists():
        raise FileNotFoundError(f"Structure file not found: {paths.structure_path}")
    if not paths.workdir.exists():
        raise FileNotFoundError(f"Working directory not found: {paths.workdir}")

    structure = Structure.from_file(paths.structure_path)
    try:
        band_conf = get_band_conf_from_struc(structure)
    except Exception as auto_kpath_exc:
        if options.k_path_parent_dir is None:
            k_path_dir = paths.workdir
        else:
            k_path_dir = options.k_path_parent_dir

        k_path_path = k_path_dir / options.k_path_filename
        if not k_path_path.exists():
            raise RuntimeError(
                f"Automatic k-path generation failed and fallback file is missing: {k_path_path}"
            ) from auto_kpath_exc
        band_conf = get_band_conf_from_file(k_path_dir, k_path_filename=options.k_path_filename)

    hamiltonian = get_hamiltonian(paths.workdir, add_h0=options.add_h0)

    band_data = SparseBandDataGenerator(hamiltonian, band_conf)
    band_data.calc_band_data()
    return band_data


def parse_args() -> BatchOptions:
    parser = argparse.ArgumentParser(
        description=(
            "Run band-structure calculations for a parent directory containing "
            "independent structure_* subdirectories."
        )
    )
    parser.add_argument(
        "parent_dir",
        type=Path,
        help="Parent directory containing subdirectories such as structure_0, structure_1, ...",
    )
    parser.add_argument(
        "--pattern",
        default="structure_*",
        help="Glob pattern used to select child directories under parent_dir.",
    )
    parser.add_argument(
        "--structure-filename",
        default="POSCAR",
        help="Structure filename expected inside each child directory.",
    )
    parser.add_argument(
        "--k-path-parent-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory holding a fallback K_PATH file shared by all cases, used when "
            "automatic k-path generation fails. Default: each case's own directory."
        ),
    )
    parser.add_argument(
        "--k-path-filename",
        default="K_PATH",
        help="Fallback K-path filename expected inside each child directory.",
    )
    parser.add_argument(
        "--output-filename",
        default="band_data.h5",
        help="Output filename written inside each child directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes to use. Keep this at 1 for pure serial execution.",
    )
    parser.add_argument(
        "--add-h0",
        action="store_true",
        help="hamiltonian.h5 holds Delta H = H - H0 (a model trained on Delta H): add hamiltonian0.h5 to it.",
    )
    args = parser.parse_args()
    return BatchOptions(
        parent_dir=args.parent_dir,
        pattern=args.pattern,
        structure_filename=args.structure_filename,
        k_path_parent_dir=args.k_path_parent_dir,
        k_path_filename=args.k_path_filename,
        output_filename=args.output_filename,
        workers=args.workers,
        add_h0=args.add_h0,
    )


def iter_case_directories(options: BatchOptions) -> list[Path]:
    if not options.parent_dir.exists():
        raise FileNotFoundError(f"Parent directory not found: {options.parent_dir}")

    child_dirs = [path for path in sorted(options.parent_dir.glob(options.pattern)) if path.is_dir()]
    if not child_dirs:
        raise FileNotFoundError(
            f"No subdirectories matched pattern '{options.pattern}' in {options.parent_dir}"
        )
    return child_dirs


def run_single_case(case_dir: Path, options: BatchOptions) -> tuple[Path, bool, str | None]:
    paths = BandStructurePaths(
        structure_path=case_dir / options.structure_filename,
        workdir=case_dir,
        output_path=case_dir / options.output_filename,
    )

    try:
        band_data = build_band_structure(paths, options)
        paths.output_path.parent.mkdir(parents=True, exist_ok=True)
        band_data.dump_band_data(str(paths.output_path))
        return case_dir, True, None
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - surfaced to the user in summary
        return case_dir, False, f"{type(exc).__name__}: {exc}"


def run_batch(options: BatchOptions) -> list[tuple[Path, bool, str | None]]:
    case_dirs = iter_case_directories(options)

    if options.workers <= 1:
        return [run_single_case(case_dir, options) for case_dir in case_dirs]

    # Report the workers' GPU use once here (nvidia-smi, without initializing CUDA in this process)
    # and have the workers log it at DEBUG; if nvidia-smi cannot tell, each worker that sets up
    # the GPU logs it at INFO.
    reported = contextlib.nullcontext()
    if workers_gpu_memory() is not None:
        LOGGER.info(
            "%d workers using the GPU (CUDA_VISIBLE_DEVICES=%s) for dense linear algebra of size >= %d",
            options.workers, os.environ.get("CUDA_VISIBLE_DEVICES"), GPU_MIN_DIM,
        )
        reported = gpu_use_reported()
    with reported, ProcessPoolExecutor(max_workers=options.workers) as executor:
        worker = partial(run_single_case, options=options)
        return list(executor.map(worker, case_dirs))


def main() -> None:
    options = parse_args()
    # Messages and warnings on stdout and in <parent_dir>/band_structure_batch.log
    # (created at the first message). The --workers processes inherit this setup
    # only when they are forked (the default start method on Linux up to Python
    # 3.13); with "spawn" or "forkserver" they show only warnings and errors, on stderr.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(options.parent_dir / "band_structure_batch.log", delay=True),
        ],
    )
    logging.captureWarnings(True)
    results = run_batch(options)

    succeeded = [case_dir for case_dir, ok, _ in results if ok]
    failed = [(case_dir, error) for case_dir, ok, error in results if not ok]

    for case_dir in succeeded:
        LOGGER.info("Completed %s", case_dir)
    for case_dir, error in failed:
        LOGGER.error("Failed %s: %s", case_dir, error)

    LOGGER.info("Finished %d case(s): %d succeeded, %d failed.", len(results), len(succeeded), len(failed))

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
