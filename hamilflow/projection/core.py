from __future__ import annotations

import json
import logging
import shutil
import time

import numpy as np
from deepx_dock.CONSTANT import (
    DEEPX_HAMILTONIAN_FILENAME,
    DEEPX_OVERLAP_FILENAME,
    DEEPX_POSCAR_FILENAME,
)
from pymatgen.core import Structure

from hamilflow._constants import DEEPX_HAMILTONIAN0_FILENAME
from hamilflow.sparse_hamiltonian import SparseHamiltonianObj
from hamilflow.sparse_hamiltonian.matrix_obj import SparseAOMatrixObj

from .io import (
    build_reduced_output_layout,
    dump_reduced_entries_h5,
    write_reduced_info_json,
)
from .kspace import (
    build_uniform_kmesh,
    stream_project_matrices_to_real_space,
)
from .models import ProjectionConfig, ProjectionResult, RemovalPlanLike
from .removal import coerce_removal_plan, resolve_indices_from_rules

logger = logging.getLogger(__name__)


def _resolve_projection_kgrid(config: ProjectionConfig) -> tuple[int, int, int] | None:
    """Grid requested through the config, or None when the R-span default applies."""
    if config.user_kpoints_settings not in (None, {}):
        from ..dft_workflows.kpoints import get_ksampling

        structure = Structure.from_file(config.input_dir / DEEPX_POSCAR_FILENAME)
        ksampling = get_ksampling(
            structure=structure,
            user_kpoints_settings=config.user_kpoints_settings,
            force_2d=config.force_2d,
            force_1d=config.force_1d,
        )
        if not ksampling or "k_grid" not in ksampling:
            raise ValueError(
                "user_kpoints_settings must resolve to a uniform k_grid for projection."
            )
        k_grid = ksampling["k_grid"]
        if len(k_grid) != 3:
            raise ValueError(f"Resolved k_grid must contain three integers, got: {k_grid}")
        return (int(k_grid[0]), int(k_grid[1]), int(k_grid[2]))

    if config.kgrid is None:
        return None
    if config.force_2d:
        return (int(config.kgrid[0]), int(config.kgrid[1]), 1)
    if config.force_1d:
        return (1, 1, int(config.kgrid[2]))
    return (int(config.kgrid[0]), int(config.kgrid[1]), int(config.kgrid[2]))


def _r_span_kgrid(Rijk_list: np.ndarray) -> tuple[int, int, int]:
    """Smallest grid that tells the stored R vectors apart: ``max(R) - min(R) + 1`` per direction."""
    return tuple(int(n) for n in Rijk_list.max(axis=0) - Rijk_list.min(axis=0) + 1)  # type: ignore[return-value]


def run_projection(
    config: ProjectionConfig,
    removal_plan: RemovalPlanLike,
) -> ProjectionResult:
    """
    Run the k->R orbital-reduction projection.

    The reduction plan can be provided as a model, dict/list payload, or JSON file path.
    By default, both Hamiltonian and overlap are written to files in config.output_dir.
    When overlap_only=True, only the overlap is processed. If write_dummy_hamiltonian=True,
    a zero-filled hamiltonian.h5 is also written to enable sequential projections.
    A hamiltonian0.h5 (H0) in config.input_dir is projected as well, whatever
    overlap_only is, unless config.project_h0 is False (see ``ProjectionConfig``).
    """
    t_start = time.monotonic()

    # HamiltonianObj requires hamiltonian.h5 to exist to load metadata (elements, atom_pairs, etc.)
    # even in overlap_only mode where we don't process the Hamiltonian itself
    hamiltonian_file = config.input_dir / DEEPX_HAMILTONIAN_FILENAME
    if not hamiltonian_file.exists():
        raise FileNotFoundError(
            f"Hamiltonian file '{DEEPX_HAMILTONIAN_FILENAME}' not found in {config.input_dir}.\n"
            f"Note: overlap_only mode still requires this file to exist for loading structure metadata "
            f"(elements, atom pairs, etc.), even though the Hamiltonian won't be processed or written to output.\n"
            f"To generate a dummy hamiltonian.h5 file with matching structure, you can use:\n"
            f"  deepx_dock write --output hamiltonian.h5 [other args]"
        )
    
    obj = SparseHamiltonianObj(config.input_dir, load_hamiltonian=not config.overlap_only)
    if obj.spinful:
        raise NotImplementedError(
            f"{config.input_dir} is spinful, which the projection does not support: removal rules select "
            "spinless orbitals, and the output files store real entries in spinless blocks."
        )

    h0_input = config.input_dir / DEEPX_HAMILTONIAN0_FILENAME
    h0_obj = None
    if config.project_h0 and h0_input.exists():
        # Same block layout as hamiltonian.h5 (deepx_dock writes both from the same indices), so the
        # destination arrays of the loaded Delta H, or of S when Delta H is not loaded (overlap_only;
        # spinless, as the projection requires, S has the same ones), are reused, not rebuilt.
        h0_obj = SparseAOMatrixObj(
            config.input_dir,
            matrix_file_path=h0_input,
            matrix_type="hamiltonian",
            layout_from=obj._s_obj if config.overlap_only else obj,
        )
        if not h0_obj.same_blocks(obj):
            raise ValueError(
                f"{h0_input} does not have the block layout (atom_pairs, chunk boundaries and shapes) of "
                f"{hamiltonian_file}: they should come from the same conversion"
            )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config.input_dir / DEEPX_POSCAR_FILENAME, config.output_dir / DEEPX_POSCAR_FILENAME)
    h0_output = config.output_dir / DEEPX_HAMILTONIAN0_FILENAME
    if h0_obj is None and h0_output.exists():
        # left by an earlier projection into this folder: it would be taken for this Delta H's H0
        logger.warning(f"[projection] removing the stale {h0_output}")
        h0_output.unlink()

    plan_model = coerce_removal_plan(removal_plan)
    rm, plan_meta = resolve_indices_from_rules(
        elements=[str(el) for el in obj.elements],
        elements_orbital_map={k: [int(v) for v in vals] for k, vals in obj.elements_orbital_map.items()},
        plan=plan_model,
    )

    rm = sorted(set(rm))

    if obj.Rijk_list is None:
        raise ValueError("Rijk_list is None")
    requested_kgrid = _resolve_projection_kgrid(config)
    r_span = _r_span_kgrid(obj.Rijk_list)
    if requested_kgrid is None:
        resolved_kgrid = r_span
    else:
        resolved_kgrid = requested_kgrid
        coarse = any(n < need for n, need in zip(requested_kgrid, r_span))
        logger.warning(
            f"[projection] {config.input_dir}: using the requested k-grid {requested_kgrid} as given, "
            f"instead of the default {r_span} (the span max(R) - min(R) + 1 of the stored R vectors); "
            + (
                "it is coarser than that span along some direction, so blocks of different R are "
                "mixed in the output"
                if coarse
                else "leave kgrid and user_kpoints_settings unset to use the default"
            )
        )
    ks = build_uniform_kmesh(resolved_kgrid)
    nb = int(obj.orbits_quantity) * (2 if obj.spinful else 1)
    keep_global = [i for i in range(nb) if i not in rm]
    logger.info(
        f"[projection] {config.input_dir} -> {config.output_dir}: removing {len(rm)}/{nb} orbitals "
        f"({config.reduction_mode}{', overlap only' if config.overlap_only else ''}"
        f"{', with H0' if h0_obj is not None else ''}), k-grid {resolved_kgrid}"
    )

    # Only the real-space entries that end up in the output files (plus their
    # Hermitian partners) are ever accumulated -- never a dense
    # (N_R, Nb_kept, Nb_kept) array; see build_reduced_output_layout and
    # stream_project_to_real_space.
    layout = build_reduced_output_layout(
        obj.Rijk_list, obj.atom_pairs, obj.atom_num_orbits_cumsum, keep_global
    )
    # The overlap's T(k) is applied to every Hamiltonian-like matrix: Delta H (or H) unless
    # overlap_only, and H0 when present.
    h_objs = ([] if config.overlap_only else [obj]) + ([] if h0_obj is None else [h0_obj])
    HR_accs, SR_acc = stream_project_matrices_to_real_space(
        obj._s_obj,
        h_objs,
        ks,
        remove_indices=rm,
        reduction_mode=config.reduction_mode,
        Rijk_list=obj.Rijk_list,
        target_flat=layout.target_flat,
        r_bounds=layout.r_bounds,
        n_workers=config.n_workers,
    )
    HR_acc = None if config.overlap_only else HR_accs[0]
    H0R_acc = None if h0_obj is None else HR_accs[-1]
    del HR_accs, h_objs, h0_obj

    hamiltonian0_path = None
    if H0R_acc is not None:
        hamiltonian0_path = dump_reduced_entries_h5(h0_output, layout, layout.hermitize_real(H0R_acc))
        del H0R_acc

    # Process and store Hamiltonian only if not overlap_only mode
    if not config.overlap_only:
        assert HR_acc is not None
        hamiltonian_path = dump_reduced_entries_h5(
            config.output_dir / DEEPX_HAMILTONIAN_FILENAME,
            layout,
            layout.hermitize_real(HR_acc),
        )
        del HR_acc
    elif config.overlap_only and config.write_dummy_hamiltonian:
        # Write dummy zeros hamiltonian for chaining overlaps in sequence.
        # Entries take no disk space.
        hamiltonian_path = dump_reduced_entries_h5(
            config.output_dir / DEEPX_HAMILTONIAN_FILENAME, layout, None
        )
    else:
        hamiltonian_path = None

    # Process and store Overlap
    overlap_imag = layout.hermitize_imag(SR_acc.imag)
    overlap_imag_max = float(np.max(np.abs(overlap_imag))) if overlap_imag.size > 0 else 0.0
    del overlap_imag

    overlap_path = dump_reduced_entries_h5(
        config.output_dir / DEEPX_OVERLAP_FILENAME,
        layout,
        layout.hermitize_real(SR_acc.real),
    )
    del SR_acc

    reduced_orbital_counts = []
    csum = obj.atom_num_orbits_cumsum
    keep_arr = np.array(keep_global)
    for ia in range(len(csum) - 1):
        a0 = int(csum[ia])
        a1 = int(csum[ia + 1])
        reduced_orbital_counts.append(int(np.sum((keep_arr >= a0) & (keep_arr < a1))))

    metadata = {
        "reduction_mode": config.reduction_mode,
        "overlap_only": config.overlap_only,
        "write_dummy_hamiltonian": config.write_dummy_hamiltonian,
        "requested_kgrid": list(requested_kgrid) if requested_kgrid is not None else None,
        "resolved_kgrid": list(resolved_kgrid),
        "removed_global_indices": rm,
        "kept_global_indices": keep_global,
        "original_orbits_quantity": int(nb),
        "reduced_orbits_quantity": len(keep_global),
        "reduced_orbitals_per_atom": reduced_orbital_counts,
        "rule_plan_resolution": plan_meta,
        "overlap_imag_max_before_real_cast": overlap_imag_max,
        "has_h0": hamiltonian0_path is not None,
    }

    info_path = write_reduced_info_json(
        input_dir=config.input_dir,
        output_dir=config.output_dir,
        elements=[str(el) for el in obj.elements],
        removed_indices=rm,
        reduction_mode=config.reduction_mode,
    )

    meta_path = config.output_dir / "reduced_basis_meta.json"
    with open(meta_path, "w", encoding="utf-8") as fw:
        json.dump(metadata, fw, indent=2)
        fw.write("\n")

    logger.info(f"[projection] wrote {config.output_dir} in {time.monotonic() - t_start:.1f}s")
    return ProjectionResult(
        output_dir=config.output_dir,
        hamiltonian_path=hamiltonian_path,
        overlap_path=overlap_path,
        info_path=info_path,
        meta_path=meta_path,
        metadata=metadata,
        hamiltonian0_path=hamiltonian0_path,
    )
