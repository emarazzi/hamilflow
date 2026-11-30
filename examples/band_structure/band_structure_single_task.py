from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from pymatgen.core import Structure

from hamilflow.band_structures import SparseBandDataGenerator
from hamilflow.band_structures.band_calculation import (
    get_band_conf_from_file,
    get_band_conf_from_struc,
    get_hamiltonian,
)


@dataclass(frozen=True)
class TaskPaths:
    """Filesystem locations for one band-structure task."""

    case_dir: Path
    structure_filename: str
    k_path_dir: Path | None
    k_path_filename: str
    output_filename: str
    add_h0: bool = False


def build_band_data(paths: TaskPaths):
    structure_path = paths.case_dir / paths.structure_filename
    workdir = paths.case_dir
    output_path = paths.case_dir / paths.output_filename

    if not paths.case_dir.exists():
        raise FileNotFoundError(f"Case directory not found: {paths.case_dir}")
    if not structure_path.exists():
        raise FileNotFoundError(f"Structure file not found: {structure_path}")

    structure = Structure.from_file(structure_path)
    try:
        band_conf = get_band_conf_from_struc(structure)
    except Exception as auto_kpath_exc:
        k_path_dir = paths.case_dir if paths.k_path_dir is None else paths.k_path_dir
        k_path_path = k_path_dir / paths.k_path_filename
        if not k_path_path.exists():
            raise RuntimeError(
                f"Automatic k-path generation failed and fallback file is missing: {k_path_path}"
            ) from auto_kpath_exc
        band_conf = get_band_conf_from_file(k_path_dir, k_path_filename=paths.k_path_filename)

    hamiltonian = get_hamiltonian(workdir, add_h0=paths.add_h0)

    band_data = SparseBandDataGenerator(hamiltonian, band_conf)
    band_data.calc_band_data()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    band_data.dump_band_data(str(output_path))
    return output_path


def parse_args() -> TaskPaths:
    parser = argparse.ArgumentParser(
        description="Run one independent band-structure task for a single directory."
    )
    parser.add_argument(
        "case_dir",
        type=Path,
        help="Directory containing the structure and Hamiltonian inputs for one case.",
    )
    parser.add_argument(
        "--structure-filename",
        default="POSCAR",
        help="Structure filename inside the case directory.",
    )
    parser.add_argument(
        "--k-path-dir",
        type=Path,
        default=None,
        help="Optional directory containing fallback K_PATH for this case.",
    )
    parser.add_argument(
        "--k-path-filename",
        default="K_PATH",
        help="Fallback K-path filename inside the case directory.",
    )
    parser.add_argument(
        "--output-filename",
        default="band_data.h5",
        help="HDF5 filename written inside the case directory.",
    )
    parser.add_argument(
        "--add-h0",
        action="store_true",
        help="hamiltonian.h5 holds Delta H = H - H0 (a model trained on Delta H): add hamiltonian0.h5 to it.",
    )
    args = parser.parse_args()
    return TaskPaths(
        case_dir=args.case_dir,
        structure_filename=args.structure_filename,
        k_path_dir=args.k_path_dir,
        k_path_filename=args.k_path_filename,
        output_filename=args.output_filename,
        add_h0=args.add_h0,
    )


def main() -> None:
    paths = parse_args()
    # hamilflow's messages and warnings on stdout (the SLURM .out file) and in
    # <case_dir>/band_structure.log (created at the first message)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(paths.case_dir / "band_structure.log", delay=True),
        ],
    )
    logging.captureWarnings(True)
    output_path = build_band_data(paths)
    print(f"Saved band data to {output_path.resolve()}")


if __name__ == "__main__":
    main()
