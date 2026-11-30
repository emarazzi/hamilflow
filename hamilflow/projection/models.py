from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

type ReductionMode = Literal["schur", "truncate"]


@dataclass(frozen=True)
class RemovalRule:
    """Single rule used to select orbitals to remove."""

    target_elements: list[str] = field(default_factory=list)
    target_atom_indices: list[int] = field(default_factory=list)
    remove_orbitals: list[str] = field(default_factory=list)
    remove_shells: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RemovalPlan:
    """Normalized removal plan model used internally by the projection flow."""

    rules: list[RemovalRule] = field(default_factory=list)


@dataclass(frozen=True)
class ProjectionConfig:
    """Runtime configuration for the k->R reduction projection.

    By default (``kgrid=None`` and no ``user_kpoints_settings``) the projection
    uses the smallest grid that tells the stored R vectors apart,
    ``max(R) - min(R) + 1`` along each direction, for both reduction modes.
    R and R' with R - R' a multiple of the grid get the same phase at every
    k-point, so a coarser grid mixes their blocks in the output.

    An explicit ``kgrid`` or ``user_kpoints_settings`` is used exactly as given,
    with a warning (which also says when it is coarser than the span). If
    ``user_kpoints_settings`` is provided, the projection core resolves the
    k-mesh from the POSCAR stored in ``input_dir`` and ignores ``kgrid``;
    ``force_2d``/``force_1d`` only apply to explicit grids.

    H0: when ``input_dir`` holds ``hamiltonian0.h5`` (then ``hamiltonian.h5``
    is Delta H = H - H0, see ``dft_workflows.jobs.convert_aims_to_deeph_structure``),
    it is projected with the same T(k) and written to ``output_dir``, also
    with ``overlap_only=True`` (which refers to ``hamiltonian.h5`` only): the
    projection is linear in H, so the projected Delta H plus the projected H0
    is the projected H. ``project_h0=False`` skips it (no ``hamiltonian0.h5``
    in the output).
    """

    input_dir: Path
    output_dir: Path
    kgrid: tuple[int, int, int] | None = None
    user_kpoints_settings: dict[str, Any] | Any | None = None
    force_2d: bool = False
    force_1d: bool = False
    reduction_mode: ReductionMode = "schur"
    overlap_only: bool = False
    write_dummy_hamiltonian: bool = False
    # Thread worker count for the k-point transform. If None, it is chosen at
    # runtime: one worker with every allocated CPU in BLAS for gemm-bound
    # Schur reductions, otherwise one worker per CPU. Always capped by the
    # available memory and the number of k-points.
    n_workers: int | None = None
    project_h0: bool = True

    def __post_init__(self) -> None:
        if self.force_2d and self.force_1d:
            raise ValueError("force_2d and force_1d are mutually exclusive.")
        object.__setattr__(self, "input_dir", Path(self.input_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))


@dataclass(frozen=True)
class ProjectionResult:
    """Serializable projection outputs for scripts and workflow engines."""

    output_dir: Path
    hamiltonian_path: Path | None
    overlap_path: Path
    info_path: Path
    meta_path: Path
    metadata: dict[str, Any]
    hamiltonian0_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "hamiltonian_path": str(self.hamiltonian_path) if self.hamiltonian_path else None,
            "hamiltonian0_path": str(self.hamiltonian0_path) if self.hamiltonian0_path else None,
            "overlap_path": str(self.overlap_path),
            "info_path": str(self.info_path),
            "meta_path": str(self.meta_path),
            "metadata": self.metadata,
        }


type RemovalPlanLike = RemovalPlan | Path | str | dict[str, Any] | list[dict[str, Any]]
