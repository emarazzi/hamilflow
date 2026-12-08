"""
Automatic stage-1 (Schur) removal plan from free-atom levels, checked on H0 (or the SCF H).

The Schur reduction with T = [I; -S_rr^-1 S_rk] is exact when the removed functions span an invariant
subspace of (H, S), i.e. when they are the core eigenstates. The leftover coupling is

    W = H_rk - H_rr S_rr^-1 S_rk      (zero if H phi_r = eps S phi_r)

and shifts the kept bands by ~ sum |W|^2 / (E - eps_core) (Loewdin partitioning). The reduced problem is a
Rayleigh-Ritz restriction of (H, S), so by Cauchy interlacing its i-th eigenvalue lies between the i-th and the
(i + N_removed)-th full ones: paired with the latter, as done here, the error is one-sided (reduced <= full).

The plan is made in three steps, all from files FHI-aims and the DeepH conversion already write:

1. :func:`propose_removal_plan`: for every element, the fully occupied free-atom shells (the "List of occupied
   orbitals and eigenvalues" of ``aims.out``, :func:`parse_aims_free_atom_levels`) deeper than a cutoff below the
   free atom's highest occupied level. The cutoff is a named tier (``TIER_CUTOFFS_EV``) or a number in eV. Shells
   are selected through the *atomic* basis functions of the element (:func:`parse_aims_basis_shells`), which
   gives the per-l selectors of the plan ("Ns" = the N-th shell with that l in the basis). Those are not
   principal quantum numbers: e.g. the tight Mo basis has the ionic 5s before the atomic 5s.
2. :func:`check_removal_plan`: on the H0 (Hamiltonian of the superposition of free-atom densities), or else the
   SCF H, and S of a few representative structures, the eigenvalues of the reduced problem against the full one over a window of
   bands, at a few k-points.
3. :func:`auto_removal_plan`: propose, check, and while a structure fails drop the removed shell with the largest
   coupling estimate (among the shallowest removed shell of each element of a failing structure), until every
   structure passes. Writes the plan (an ordinary removal-plan JSON) and a report.

Only spinless data is supported, like the projection itself. Parser limits: FHI-aims species names must be element
symbols (as written by pymatgen/atomate2), and the first atom of every species must have an index <= 999 (FHI-aims
writes '***' above that in ``basis-indices.out``).
"""

from __future__ import annotations

import gzip
import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
from deepx_dock.CONSTANT import DEEPX_HAMILTONIAN_FILENAME, DEEPX_INFO_FILENAME

from .._constants import DEEPX_HAMILTONIAN0_FILENAME
from .kspace import apply_tk_projection, build_elimination_tk, build_uniform_kmesh
from .models import RemovalPlanLike
from .removal import L_TO_LABEL, coerce_removal_plan, resolve_indices_from_rules

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_N_KPOINTS",
    "DEFAULT_TOLERANCE_MEV",
    "DEFAULT_WINDOW_FACTOR",
    "TIER_CUTOFFS_EV",
    "AutoRemovalPlanResult",
    "BasisShell",
    "FreeAtomLevel",
    "ShellCandidate",
    "auto_removal_plan",
    "check_kpoints",
    "check_removal_plan",
    "parse_aims_basis_shells",
    "parse_aims_free_atom_levels",
    "parse_aims_geometry_species",
    "propose_removal_plan",
    "removal_plan_payload",
    "resolve_tier_cutoff",
    "select_representatives",
    "usable_hamiltonian",
]

# Depth below the free atom's highest occupied level (eV) beyond which a fully occupied shell is removed.
# Tuned on the FHI-aims PBE free atoms of projections_benchmark (depths: B 2s 5.8, Al 3s 5.1, Si 3s 6.7,
# C 2s 8.5, S 3s 10.2, N 2s 11.5, O 2s 14.9 | Mo 4p 34.7, Mo 4s 60.6 | Al 2p 66.9, Si 2p 91.5, S 2p 149.5,
# B 1s 177, Mo 3d 217, C 1s 268, N 1s 378, O 1s 506 eV):
#   "core"     keeps the Mo 4s/4p semicore and removes the Al 2p: the cutoff must lie in (60.6, 66.9) eV.
#   "semicore" also removes the Mo 4s/4p and keeps every valence s of the first rows (up to F 2s, ~20 eV).
# The "core" window is narrow: check the candidate table of the report for elements outside the benchmark,
# or pass a cutoff in eV instead of a tier.
TIER_CUTOFFS_EV: dict[str, float] = {"core": 64.0, "semicore": 25.0}

DEFAULT_TOLERANCE_MEV = 10.0
DEFAULT_WINDOW_FACTOR = 1.0
DEFAULT_N_KPOINTS = 4
# S_rr (the overlap of the removed functions) is inverted by the Schur reduction: refuse a plan whose S_rr has
# an eigenvalue below this, at any checked k-point.
MIN_S_RR_EIGENVALUE = 1e-6
# Sanity check of the Hamiltonian and of the selectors, per atom: the on-site (H, S) energy of the deepest removed
# shell must be within max(SHELL_ENERGY_TOLERANCE_EV, SHELL_ENERGY_TOLERANCE_FRACTION * depth below the HOMO) of
# its free-atom level (that offset is the atom's SCF shift), the other removed shells within the same limit of their
# level plus the shift. It catches a Delta H = H - H0 converted without its hamiltonian0.h5 (on-site energies near 0, not at the
# core levels) and selectors pointing at the wrong basis shell.
# Only shells at least this deep are held to it: valence-like shells (S 3s, C 2s, ...) sit several eV, up to ~15 eV,
# away from their free-atom level in a solid (neighbours' potential), so they are only reported. The energies are
# those of the R = 0 (on-site) blocks, without the Bloch sum over periodic images.
SHELL_ENERGY_TOLERANCE_EV = 5.0
SHELL_ENERGY_TOLERANCE_FRACTION = 0.1
SHELL_ENERGY_CHECK_MIN_DEPTH_EV = 30.0

# What the check ran on (the "hamiltonian" field of its result)
HAMILTONIAN_H0 = "H0 (hamiltonian0.h5)"
HAMILTONIAN_H = "H (hamiltonian.h5: the SCF H, or the H0 of a stop run converted as is)"

PLAN_FILENAME = "removal_plan_schur.json"
REPORT_FILENAME = "auto_removal_plan_report.json"

_LABEL_TO_L = {label: l for l, label in L_TO_LABEL.items()}


# --- file parsing ---------------------------------------------------------------------------------------------


def _read_text(path: str | Path) -> str:
    """Text of ``path``, or of ``path.gz`` when only the gzipped file exists (atomate2 gzips run outputs)."""
    path = Path(path)
    if path.is_file():
        return path.read_text()
    gz = path.with_name(path.name + ".gz")
    if gz.is_file():
        with gzip.open(gz, "rt") as f:
            return f.read()
    raise FileNotFoundError(f"neither {path} nor {gz} exists")


@dataclass(frozen=True)
class FreeAtomLevel:
    """One occupied level of a free atom, as listed in ``aims.out``."""

    n: int
    l: int
    occupation: float
    energy_eV: float

    @property
    def label(self) -> str:
        return f"{self.n}{L_TO_LABEL.get(self.l, f'l{self.l}')}"

    @property
    def fully_occupied(self) -> bool:
        return self.occupation >= 2 * (2 * self.l + 1) - 1e-6


def parse_aims_free_atom_levels(aims_out: str | Path) -> dict[str, list[FreeAtomLevel]]:
    """
    Free-atom levels per species from the "List of occupied orbitals and eigenvalues" tables of ``aims.out``.

    Each table follows a ``Species: <name>`` line and has the columns ``n l occ energy[Ha] energy[eV]``; the
    first table of a species is used. ``aims.out.gz`` is read when ``aims.out`` does not exist.
    """
    lines = _read_text(aims_out).splitlines()
    levels: dict[str, list[FreeAtomLevel]] = {}
    species: str | None = None
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("Species:"):
            species = stripped.split(":", 1)[1].strip() or None
        elif stripped.startswith("List of occupied orbitals and eigenvalues") and species is not None:
            i += 2  # the column header
            rows: list[FreeAtomLevel] = []
            while i < len(lines):
                tokens = lines[i].split()
                if len(tokens) != 5:
                    break
                try:
                    rows.append(FreeAtomLevel(int(tokens[0]), int(tokens[1]), float(tokens[2]), float(tokens[4])))
                except ValueError:
                    break
                i += 1
            if species not in levels and rows:
                levels[species] = rows
            species = None
            continue
        i += 1
    if not levels:
        raise ValueError(f"{aims_out}: no 'List of occupied orbitals and eigenvalues' table of a free atom")
    return levels


def parse_aims_geometry_species(geometry_in: str | Path) -> list[str]:
    """Species of the atoms of an FHI-aims ``geometry.in`` (``atom``/``atom_frac`` lines), in file order."""
    species = []
    for raw in _read_text(geometry_in).splitlines():
        tokens = raw.split("#", 1)[0].split()
        if len(tokens) >= 5 and tokens[0] in ("atom", "atom_frac"):
            species.append(tokens[4])
    if not species:
        raise ValueError(f"{geometry_in}: no atom lines")
    return species


@dataclass(frozen=True)
class BasisShell:
    """One shell (2l + 1 functions) of an element's basis, in FHI-aims order (= the DeepH order)."""

    basis_type: str  # "atomic", "ionic", "hydro", ...
    n: int
    l: int
    selector: str  # per-l position in the basis, as in removal plans: "2s" = second s shell

    @property
    def label(self) -> str:
        return f"{self.n}{L_TO_LABEL.get(self.l, f'l{self.l}')}"


def parse_aims_basis_shells(
    basis_indices_out: str | Path,
    geometry_in: str | Path,
    elements_orbital_map: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, list[BasisShell]]:
    """
    The basis shells of every species, from ``basis-indices.out`` (columns ``fn type atom n l m``).

    The shells of the first atom of each species (``geometry.in`` order) are read; a shell starts at its
    ``m = -l`` function, as in deepx_dock's converter, which keeps the FHI-aims order. The selector of a shell
    counts the shells with the same l before it, so it is what a removal plan's ``remove_shells`` means. With
    ``elements_orbital_map`` (from the converted ``info.json``), the l sequence of every species must match it.
    """
    species = parse_aims_geometry_species(geometry_in)
    first_atom: dict[str, int] = {}
    for i, sp in enumerate(species, start=1):
        first_atom.setdefault(sp, i)
    wanted = {atom: sp for sp, atom in first_atom.items()}

    shells: dict[str, list[BasisShell]] = {sp: [] for sp in first_atom}
    counts: dict[str, dict[int, int]] = {sp: {} for sp in first_atom}
    for raw in _read_text(basis_indices_out).splitlines():
        tokens = raw.split()
        if len(tokens) < 6 or not tokens[0].isdigit():
            continue
        try:  # FHI-aims writes '***' for atom indices above 999; the first atoms of the species come before
            atom = int(tokens[2])
        except ValueError:
            continue
        sp = wanted.get(atom)
        if sp is None:
            continue
        n, l, m = int(tokens[3]), int(tokens[4]), int(tokens[5])
        if m != -l:
            continue
        position = counts[sp].get(l, 0) + 1
        counts[sp][l] = position
        shells[sp].append(BasisShell(tokens[1], n, l, f"{position}{L_TO_LABEL.get(l, f'l{l}')}"))

    for sp, sp_shells in shells.items():
        if not sp_shells:
            raise ValueError(f"{basis_indices_out}: no basis function of atom {first_atom[sp]} ({sp})")
        if elements_orbital_map is not None:
            if sp not in elements_orbital_map:
                raise ValueError(f"species {sp} of {geometry_in} is not in elements_orbital_map")
            ls = [s.l for s in sp_shells]
            if ls != [int(v) for v in elements_orbital_map[sp]]:
                raise ValueError(
                    f"{basis_indices_out}: the shells of {sp} (l = {ls}) do not match elements_orbital_map "
                    f"{list(elements_orbital_map[sp])}: the basis file and the converted data differ"
                )
    return shells


# --- proposal -------------------------------------------------------------------------------------------------


def resolve_tier_cutoff(tier: str | float) -> float:
    """Cutoff in eV below the free atom's highest occupied level: a ``TIER_CUTOFFS_EV`` name or a number."""
    if isinstance(tier, bool):
        raise TypeError("tier must be a tier name or a cutoff in eV, not a bool")
    if isinstance(tier, (int, float)):
        cutoff = float(tier)
    elif isinstance(tier, str) and tier in TIER_CUTOFFS_EV:
        cutoff = TIER_CUTOFFS_EV[tier]
    else:
        raise ValueError(f"Unknown tier {tier!r}: use one of {sorted(TIER_CUTOFFS_EV)} or a cutoff in eV")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError(f"The cutoff must be a positive number of eV, got {cutoff}")
    return cutoff


@dataclass(frozen=True)
class ShellCandidate:
    """A free-atom level of one element and what the proposal made of it."""

    element: str
    level: str  # "4s"
    n: int
    l: int
    occupation: float
    energy_eV: float
    depth_eV: float  # below the free atom's highest occupied level
    selector: str | None  # the atomic basis shell, as a removal-plan selector; None if there is none
    removed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def propose_removal_plan(
    levels: Mapping[str, Sequence[FreeAtomLevel]],
    basis_shells: Mapping[str, Sequence[BasisShell]],
    tier: str | float = "core",
    elements: Iterable[str] | None = None,
) -> tuple[dict[str, list[ShellCandidate]], list[ShellCandidate]]:
    """
    Shells to remove per element and the table of every free-atom level considered.

    A level is removed when it is fully occupied (partially occupied shells never are: the occupation
    bookkeeping subtracts 2 electrons per removed orbital), lies deeper than the tier's cutoff below the
    highest occupied level of the free atom, and has an *atomic* basis shell (whose selector goes in the plan).
    ``elements`` restricts the proposal (default: every element with both levels and a basis). Removed shells
    are listed deepest first.
    """
    cutoff = resolve_tier_cutoff(tier)
    names = sorted(set(levels) & set(basis_shells)) if elements is None else sorted(set(elements))
    removed: dict[str, list[ShellCandidate]] = {}
    table: list[ShellCandidate] = []
    for el in names:
        if el not in levels:
            raise ValueError(f"no free-atom levels for {el} (aims.out)")
        if el not in basis_shells:
            raise ValueError(f"no basis shells for {el} (basis-indices.out)")
        el_levels = list(levels[el])
        homo = max(lv.energy_eV for lv in el_levels if lv.occupation > 0)
        atomic = {(s.n, s.l): s.selector for s in basis_shells[el] if s.basis_type == "atomic"}
        for lv in sorted(el_levels, key=lambda lv: lv.energy_eV):
            depth = homo - lv.energy_eV
            selector = atomic.get((lv.n, lv.l))
            if not lv.fully_occupied:
                ok, reason = False, "partially occupied"
            elif depth <= cutoff:
                ok, reason = False, f"{depth:.1f} eV below the HOMO, within the {cutoff:g} eV cutoff"
            elif selector is None:
                ok, reason = False, "no atomic basis function"
            else:
                ok, reason = True, f"{depth:.1f} eV below the HOMO, beyond the {cutoff:g} eV cutoff"
            cand = ShellCandidate(el, lv.label, lv.n, lv.l, lv.occupation, lv.energy_eV, depth, selector, ok, reason)
            table.append(cand)
            if ok:
                removed.setdefault(el, []).append(cand)
    return removed, table


def _selector_key(selector: str) -> tuple[int, int]:
    return _LABEL_TO_L[selector[-1]], int(selector[:-1])


def removal_plan_payload(
    removed: Mapping[str, Sequence[ShellCandidate]], comment: Sequence[str] = ()
) -> dict[str, Any]:
    """An ordinary removal-plan JSON payload (one rule per element), with ``_comment`` fields."""
    rules = []
    for el in sorted(removed):
        shells = list(removed[el])
        if not shells:
            continue
        desc = ", ".join(f"{c.level} ({c.energy_eV:.1f} eV) -> {c.selector}" for c in shells)
        rules.append(
            {
                "_comment": f"{el} free-atom shells removed (selector = n-th basis shell of that l): {desc}",
                "target_elements": [el],
                "remove_shells": sorted((c.selector for c in shells), key=_selector_key),  # type: ignore[arg-type]
                "remove_orbitals": [],
            }
        )
    return {"_comment": list(comment), "rules": rules}


# --- representatives ------------------------------------------------------------------------------------------


def select_representatives(
    elements_by_structure: Mapping[str, Iterable[str]],
    size_by_structure: Mapping[str, int],
    override: Sequence[str] | None = None,
) -> list[str]:
    """
    Fewest, smallest structures that together contain every element (greedy set cover).

    Each step takes the structure with the most elements not covered yet; ties go to the smaller size (orbital
    or atom count), then to the name. ``override`` is used as given, after checking that it covers every
    element.
    """
    elements = {name: set(els) for name, els in elements_by_structure.items()}
    needed = set().union(*elements.values()) if elements else set()
    if override is not None:
        chosen = list(dict.fromkeys(override))
        unknown = [name for name in chosen if name not in elements]
        if unknown:
            raise ValueError(f"representatives not among the structures: {unknown}")
        missing = needed - set().union(*(elements[name] for name in chosen)) if chosen else needed
        if missing:
            raise ValueError(f"the representatives {chosen} do not contain {sorted(missing)}")
        return chosen
    chosen = []
    uncovered = set(needed)
    while uncovered:
        best = min(
            elements,
            key=lambda name: (-len(elements[name] & uncovered), size_by_structure[name], name),
        )
        chosen.append(best)
        uncovered -= elements[best]
    return chosen


# --- check ----------------------------------------------------------------------------------------------------


def check_kpoints(r_span: Sequence[int], n_kpoints: int = DEFAULT_N_KPOINTS) -> np.ndarray:
    """Gamma plus ``n_kpoints - 1`` points spread over the rest of the uniform grid ``r_span`` (the projection's)."""
    if n_kpoints < 1:
        raise ValueError(f"n_kpoints must be at least 1, got {n_kpoints}")
    mesh = build_uniform_kmesh(tuple(int(n) for n in r_span))  # type: ignore[arg-type]
    rest = mesh[1:]
    n_rest = min(n_kpoints - 1, len(rest))
    if n_rest == 0:
        return mesh[:1]
    idx = np.unique(np.round(np.linspace(0, len(rest) - 1, n_rest)).astype(int))
    return np.vstack([mesh[:1], rest[idx]])


def usable_hamiltonian(deeph_dir: str | Path) -> str:
    """
    Which Hamiltonian :func:`check_removal_plan` would use in ``deeph_dir`` (``HAMILTONIAN_H0`` or
    ``HAMILTONIAN_H``), from the files alone: cheap, for checks at flow construction. Raises ``ValueError`` when
    there is no ``hamiltonian0.h5`` and ``hamiltonian.h5`` is missing or a zero placeholder (no stored entries,
    or zeros in its first entries).
    """
    import h5py

    deeph_dir = Path(deeph_dir)
    if (deeph_dir / DEEPX_HAMILTONIAN0_FILENAME).is_file():
        return HAMILTONIAN_H0
    h_file = deeph_dir / DEEPX_HAMILTONIAN_FILENAME
    if not h_file.is_file():
        raise ValueError(f"{deeph_dir} has neither {DEEPX_HAMILTONIAN0_FILENAME} nor {DEEPX_HAMILTONIAN_FILENAME}")
    with h5py.File(h_file, "r") as f:
        entries = f["entries"]
        placeholder = entries.id.get_storage_size() == 0 or not np.any(entries[: min(len(entries), 100_000)])
    if placeholder:
        raise ValueError(
            f"{h_file} is a zero placeholder (overlap-only conversion) and {deeph_dir} has no "
            f"{DEEPX_HAMILTONIAN0_FILENAME}: there is no Hamiltonian to check the plan on"
        )
    return HAMILTONIAN_H


def _load_h0_and_s(deeph_dir: Path, require_h0: bool):
    from hamilflow.sparse_hamiltonian.matrix_obj import SparseAOMatrixObj

    # H0 first: next to it, hamiltonian.h5 is Delta H = H - H0 (or a zero placeholder), never usable alone
    h_file = deeph_dir / DEEPX_HAMILTONIAN0_FILENAME
    kind = HAMILTONIAN_H0
    if not h_file.is_file():
        if require_h0:
            raise FileNotFoundError(
                f"{deeph_dir} has no {DEEPX_HAMILTONIAN0_FILENAME}, and require_h0 refuses the SCF H"
            )
        h_file = deeph_dir / DEEPX_HAMILTONIAN_FILENAME
        kind = HAMILTONIAN_H
    h_obj = SparseAOMatrixObj(deeph_dir, matrix_file_path=h_file, matrix_type="hamiltonian")
    if h_obj.spinful:
        raise NotImplementedError(f"{deeph_dir} is spinful, which the projection (and this check) does not support")
    if not np.any(h_obj._entries_expanded):
        raise ValueError(
            f"{h_file} is all zeros (the placeholder of an overlap-only conversion) and {deeph_dir} has no "
            f"{DEEPX_HAMILTONIAN0_FILENAME}: there is no Hamiltonian to check the plan on. Convert the run with "
            "its H0 kept (keep_h0=True), or use a run with an SCF Hamiltonian."
        )
    s_obj = SparseAOMatrixObj(deeph_dir, matrix_type="overlap", layout_from=h_obj)
    return h_obj, s_obj, h_file, kind


def _dense_r0(obj) -> np.ndarray:
    """The dense R = 0 (home cell) block of a loaded :class:`SparseAOMatrixObj`."""
    r0 = np.nonzero((np.asarray(obj.Rijk_list) == 0).all(axis=1))[0]
    out = np.zeros((obj._mat_dim, obj._mat_dim), dtype=np.asarray(obj._entries_expanded).dtype)
    if len(r0):
        mask = obj._entry_r_index == r0[0]
        np.add.at(out, (obj._entry_row[mask], obj._entry_col[mask]), obj._entries_expanded[mask])
    return out


def _check_shell_energies(
    h_obj, s_obj, rm, atom_shells, free_atom_levels, deeph_dir
) -> list[dict[str, Any]]:
    """
    On-site (R = 0) energies of the removed shells against their free-atom levels, per atom; raise if off.

    The SCF potential shifts all core levels of an atom by about the same amount (several eV in ionic
    compounds), so the shift is estimated from the atom's deepest removed shell. Every shell at least
    ``SHELL_ENERGY_CHECK_MIN_DEPTH_EV`` deep must be within max(``SHELL_ENERGY_TOLERANCE_EV``,
    ``SHELL_ENERGY_TOLERANCE_FRACTION`` x depth): the deepest one of its free-atom level (a Delta H puts it near 0,
    off by ~ its whole depth), the others of their level plus the shift (catches swapped selectors). Shallower
    shells, and all shells of an atom whose deepest removed shell is shallower, are reported with ``ok`` None.
    """
    if free_atom_levels is None or not rm:
        return []
    H0 = _dense_r0(h_obj)
    S0 = _dense_r0(s_obj)
    out = []
    bad = []
    for atom_index, atom in sorted(atom_shells.items()):
        el = atom["element"]
        known = [(sel, rows) for sel, rows in atom["shells"].items() if (el, sel) in free_atom_levels]
        if not known:
            continue
        known.sort(key=lambda item: free_atom_levels[(el, item[0])][0])  # deepest first
        atom_enforced = free_atom_levels[(el, known[0][0])][1] >= SHELL_ENERGY_CHECK_MIN_DEPTH_EV
        shift = None
        for sel, rows in known:
            level, depth = free_atom_levels[(el, sel)]
            g = [rm[r] for r in rows]
            onsite = float(np.mean(scipy.linalg.eigh(H0[np.ix_(g, g)], S0[np.ix_(g, g)], eigvals_only=True)))
            deepest = shift is None
            if deepest:  # the deepest shell: sets the atom's shift
                shift = onsite - level
                diff = shift
            else:
                diff = onsite - level - shift
            threshold = max(SHELL_ENERGY_TOLERANCE_EV, SHELL_ENERGY_TOLERANCE_FRACTION * depth)
            enforced = atom_enforced and depth >= SHELL_ENERGY_CHECK_MIN_DEPTH_EV
            entry = {"atom_index": atom_index, "element": el, "shell": sel, "free_atom_energy_eV": level,
                     "depth_eV": depth, "onsite_energy_eV": onsite, "atom_shift_eV": shift, "difference_eV": diff,
                     "threshold_eV": threshold, "sets_shift": deepest,
                     "ok": bool(abs(diff) <= threshold) if enforced else None}
            out.append(entry)
            if entry["ok"] is False:
                what = "shift" if deepest else "after the atom's shift"
                bad.append(f"atom {atom_index} {el} {sel}: on-site {onsite:.2f} eV vs free atom {level:.2f} eV "
                           f"({what} {diff:+.2f} eV, limit {threshold:.2f} eV)")
    if bad:
        raise ValueError(
            f"{deeph_dir}: the removed shells' on-site energies do not match their free-atom levels ({'; '.join(bad)}). "
            "Either the Hamiltonian is not H (e.g. hamiltonian.h5 is Delta H = H - H0 and hamiltonian0.h5 is missing), "
            "or the selectors do not point at the shells (basis-indices.out of another basis)."
        )
    return out


def check_removal_plan(
    deeph_dir: str | Path,
    removal_plan: RemovalPlanLike,
    tolerance_meV: float = DEFAULT_TOLERANCE_MEV,
    window_factor: float = DEFAULT_WINDOW_FACTOR,
    n_kpoints: int = DEFAULT_N_KPOINTS,
    kpoints: Sequence[Sequence[float]] | None = None,
    require_h0: bool = False,
    free_atom_levels: Mapping[tuple[str, str], tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """
    Compare the bands of the Schur-reduced H0 with the full ones, for one converted structure.

    The Hamiltonian is the one the folder has, in this order: H0, ``hamiltonian0.h5`` (then ``hamiltonian.h5`` is
    Delta H = H - H0 or a zero placeholder, and is not used); otherwise ``hamiltonian.h5``, the SCF H (or the H0 of
    an ``output_rs_matrices_stop`` run converted as is). An all-zero ``hamiltonian.h5`` (the placeholder of an
    overlap-only conversion) is refused. ``require_h0=True`` refuses the SCF fallback. The result says which was
    used (``hamiltonian``: ``HAMILTONIAN_H0`` or ``HAMILTONIAN_H``). Core levels barely change in the SCF, so either works; errors on
    H0 tend to be larger than on the SCF H (about 2x for MoS2 with the Mo 4s/4p removed).

    Window: the occupied bands that survive the removal (``ceil(occupation / 2)`` minus the removed orbitals)
    plus ``window_factor`` times as many conduction bands. Matching: the full problem's states with the largest
    Mulliken weight on the removed orbitals (one per removed orbital) are the removed ones, the others are paired
    with the reduced bands in energy order. This is band i <-> band i + N_removed when the removed states are the
    lowest ones (``index_shift_matching`` says whether it was at every k-point). The structure passes when the
    largest |e_reduced - e_full| over the window and the k-points (Gamma plus ``n_kpoints - 1`` points of the
    projection's grid, or ``kpoints``) is at most ``tolerance_meV``.

    Per removed shell (element and selector), the coupling estimate is the largest, over the atoms and k-points,
    of ||W_shell||^2 / (E_window - e_shell) in eV, with W = H_rk - H_rr S_rr^-1 S_rk, e_shell the mean of the
    shell's (H, S) on-site eigenvalues and E_window the mean full energy of the window.

    ``free_atom_levels``: ``{(element, selector): (free-atom energy, depth below the HOMO)}`` (eV) of the removed
    shells. The removed shells' on-site (R = 0) energies are then checked per atom (see
    :func:`_check_shell_energies`: the deepest one sets the atom's shift; shells at least
    ``SHELL_ENERGY_CHECK_MIN_DEPTH_EV`` deep within max(``SHELL_ENERGY_TOLERANCE_EV``,
    ``SHELL_ENERGY_TOLERANCE_FRACTION`` x depth), the others after subtracting the shift), else
    ``ValueError`` (wrong Hamiltonian, e.g. a Delta H without its H0, or wrong selectors); the comparison is in
    ``shell_energy_check``.
    """
    deeph_dir = Path(deeph_dir)
    h_obj, s_obj, h_file, h_kind = _load_h0_and_s(deeph_dir, require_h0)
    with open(deeph_dir / DEEPX_INFO_FILENAME, encoding="utf-8") as f:
        info = json.load(f)
    elements = [str(el) for el in h_obj.elements]
    plan = coerce_removal_plan(removal_plan)
    rm, plan_meta = resolve_indices_from_rules(
        elements, {k: [int(v) for v in vals] for k, vals in info["elements_orbital_map"].items()}, plan
    )
    nb = int(h_obj._mat_dim)
    n_rm = len(rm)
    rm_set = set(rm)
    keep = [i for i in range(nb) if i not in rm_set]
    occupation = float(info["occupation"])
    n_occ = math.ceil(occupation / 2 - 1e-9)
    n_val = n_occ - n_rm
    failure = None
    if n_val <= 0:  # nothing left to compare: a failed check, so that the loop drops a shell
        failure = (f"the plan removes {n_rm} orbitals, not fewer than the {n_occ} occupied bands: "
                   "no valence band is left to compare")
    n_window = max(0, min(n_val + math.ceil(window_factor * n_val), len(keep)))

    if kpoints is None:
        r_span = h_obj.Rijk_list.max(axis=0) - h_obj.Rijk_list.min(axis=0) + 1
        ks = check_kpoints(r_span, n_kpoints)
    else:
        ks = np.asarray(kpoints, dtype=np.float64).reshape(-1, 3)

    # removed shells, by (element, selector), with their positions in rm
    rm_pos = {g: i for i, g in enumerate(rm)}
    shells: dict[tuple[str, str], list[list[int]]] = {}
    atom_shells: dict[int, dict[str, Any]] = {}  # atom index -> {element, shells: {selector: rows}}
    for rule in plan_meta:
        for sh in rule["resolved"]["resolved_shells"]:
            rows = [rm_pos[g] for g in range(sh["global_index_start"], sh["global_index_stop"])]
            atom = atom_shells.setdefault(sh["atom_index"], {"element": sh["element"], "shells": {}})
            atom["shells"][sh["shell"]] = rows
            shells.setdefault((sh["element"], sh["shell"]), [])
            if rows not in shells[(sh["element"], sh["shell"])]:
                shells[(sh["element"], sh["shell"])].append(rows)

    shell_check = _check_shell_energies(h_obj, s_obj, rm, atom_shells, free_atom_levels, deeph_dir)

    max_err = 0.0
    max_diff = -math.inf
    per_k = []
    coupling: dict[tuple[str, str], float] = dict.fromkeys(shells, 0.0)
    shell_energy: dict[tuple[str, str], float] = {}
    in_window: dict[tuple[str, str], bool] = dict.fromkeys(shells, False)
    index_shift = True
    s_rr_min = math.inf
    for k in ks if failure is None else []:
        Hk = h_obj._dense_k(k)
        Sk = s_obj._dense_k(k)
        e_full, c_full = scipy.linalg.eigh(Hk, Sk)
        entry: dict[str, Any] = {"k": [float(x) for x in k]}
        if n_rm == 0:
            e_kept_full = e_full
            e_red = e_full
        else:
            S_rr = Sk[np.ix_(rm, rm)]
            s_rr_eig = float(np.linalg.eigvalsh(S_rr)[0])
            s_rr_min = min(s_rr_min, s_rr_eig)
            if s_rr_eig < MIN_S_RR_EIGENVALUE:
                failure = f"S_rr has an eigenvalue {s_rr_eig:.2e} < {MIN_S_RR_EIGENVALUE:g} at k = {list(k)}"
                entry["s_rr_min_eigenvalue"] = s_rr_eig
                per_k.append(entry)
                break
            Tk, _, _ = build_elimination_tk(Sk[None], rm)
            Hr, Sr = apply_tk_projection(Hk[None], Sk[None], Tk)
            e_red = scipy.linalg.eigh(Hr[0], Sr[0], eigvals_only=True)
            # Mulliken weight of every full state on the removed orbitals
            weight = np.real(np.sum(np.conj(c_full[rm, :]) * (Sk[rm, :] @ c_full), axis=0))
            order = np.argsort(-weight, kind="stable")
            removed_states = np.sort(order[:n_rm])
            index_shift = index_shift and bool(np.array_equal(removed_states, np.arange(n_rm)))
            kept_mask = np.ones(len(e_full), dtype=bool)
            kept_mask[removed_states] = False
            e_kept_full = e_full[kept_mask]
            entry["removed_weight_min"] = float(weight[removed_states].min())
            entry["kept_weight_max"] = float(weight[kept_mask].max()) if kept_mask.any() else 0.0
            entry["s_rr_min_eigenvalue"] = s_rr_eig

            # coupling left by the reduction, per removed shell
            H_rr = Hk[np.ix_(rm, rm)]
            W = Hk[np.ix_(rm, keep)] - H_rr @ np.linalg.solve(S_rr, Sk[np.ix_(rm, keep)])
            e_window = float(np.mean(e_kept_full[:n_window])) if n_window else float(e_full[-1])
            for key, atoms_rows in shells.items():
                for rows in atoms_rows:
                    e_shell = float(
                        np.mean(scipy.linalg.eigh(H_rr[np.ix_(rows, rows)], S_rr[np.ix_(rows, rows)],
                                                  eigvals_only=True))
                    )
                    shell_energy[key] = e_shell
                    gap = e_window - e_shell
                    if gap < 1e-3:  # the shell lies in the window: no perturbative estimate, rank it first
                        in_window[key] = True
                        gap = 1e-3
                    coupling[key] = max(coupling[key], float(np.sum(np.abs(W[rows]) ** 2)) / gap)

        diff = e_red[:n_window] - e_kept_full[:n_window]
        err = float(np.max(np.abs(diff))) * 1000.0 if n_window else 0.0
        entry["max_abs_error_meV"] = err
        entry["max_signed_error_meV"] = float(np.max(diff)) * 1000.0 if n_window else 0.0
        per_k.append(entry)
        max_err = max(max_err, err)
        max_diff = max(max_diff, entry["max_signed_error_meV"])

    passed = failure is None and max_err <= tolerance_meV
    return {
        "deeph_dir": str(deeph_dir),
        "hamiltonian": h_kind,  # HAMILTONIAN_H0 or HAMILTONIAN_H
        "hamiltonian_file": h_file.name,
        "elements": sorted(set(elements)),
        "n_orbitals": nb,
        "n_removed": n_rm,
        "occupation": occupation,
        "n_occupied_bands": n_occ,
        "n_window": n_window,
        "tolerance_meV": tolerance_meV,
        "max_abs_error_meV": max_err,
        # interlacing: e_reduced <= e_full for the pairs, so this is <= 0 up to round-off when the
        # removed states are the lowest ones
        "max_signed_error_meV": None if max_diff == -math.inf else max_diff,
        "index_shift_matching": index_shift,
        "s_rr_min_eigenvalue": None if s_rr_min == math.inf else s_rr_min,
        "passed": passed,
        "failure": failure,
        "shell_energy_check": shell_check,
        "kpoints": per_k,
        "shell_coupling_eV": [
            {"element": el, "shell": sel, "coupling_eV": coupling[(el, sel)], "energy_eV": shell_energy.get((el, sel)),
             # the shell's energy is not below the window's mean: coupling_eV only ranks it (gap clamped to 1 meV)
             "in_window": in_window[(el, sel)]}
            for el, sel in sorted(shells)
        ],
    }


# --- the loop -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AutoRemovalPlanResult:
    """The plan (removal-plan JSON payload), the report, and the files they were written to (if any)."""

    removal_plan: dict[str, Any]
    report: dict[str, Any]
    plan_path: Path | None = None
    report_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "removal_plan": self.removal_plan,
            "report": self.report,
            "plan_path": None if self.plan_path is None else str(self.plan_path),
            "report_path": None if self.report_path is None else str(self.report_path),
        }


def _structure_inputs(structure: Mapping[str, Any] | Sequence[Any]) -> tuple[str, Path, Path]:
    if isinstance(structure, Mapping):
        return str(structure["name"]), Path(structure["aims_dir"]), Path(structure["deeph_dir"])
    name, aims_dir, deeph_dir = structure
    return str(name), Path(aims_dir), Path(deeph_dir)


def auto_removal_plan(
    structures: Sequence[Mapping[str, Any] | Sequence[Any]],
    tier: str | float = "core",
    tolerance_meV: float = DEFAULT_TOLERANCE_MEV,
    window_factor: float = DEFAULT_WINDOW_FACTOR,
    n_kpoints: int = DEFAULT_N_KPOINTS,
    kpoints: Sequence[Sequence[float]] | None = None,
    output_dir: str | Path | None = None,
    require_h0: bool = False,
    elements: Iterable[str] | None = None,
) -> AutoRemovalPlanResult:
    """
    Propose a stage-1 (Schur) removal plan, check it on H0 (or the SCF H) and drop shells until every structure
    passes.

    ``structures``: the representative structures, each ``{"name", "aims_dir", "deeph_dir"}`` (or a tuple in that
    order): ``aims_dir`` holds the run's ``aims.out``, ``basis-indices.out`` and ``geometry.in`` (or their
    ``.gz``), ``deeph_dir`` its DeepH conversion (H0 or else the SCF H, see :func:`check_removal_plan`).
    Free-atom levels and basis shells of an element must agree between the structures that contain it (the plan is per element and
    the same for the whole dataset). ``elements``, when given, must all be covered by the structures.

    Loop: while a structure fails, among the shallowest removed shell of every element of a failing structure,
    the one with the largest coupling estimate (worst over the failing structures) is dropped from the plan, and
    the check is repeated. An empty plan is exact, so the loop always ends.

    ``output_dir``: write ``removal_plan_schur.json`` and ``auto_removal_plan_report.json`` there.
    """
    if not structures:
        raise ValueError("auto_removal_plan needs at least one structure")
    cutoff = resolve_tier_cutoff(tier)
    inputs = [_structure_inputs(s) for s in structures]

    levels: dict[str, list[FreeAtomLevel]] = {}
    basis: dict[str, list[BasisShell]] = {}
    source: dict[str, str] = {}
    structure_elements: dict[str, list[str]] = {}
    for name, aims_dir, deeph_dir in inputs:
        with open(deeph_dir / DEEPX_INFO_FILENAME, encoding="utf-8") as f:
            info = json.load(f)
        if info.get("spinful"):
            raise NotImplementedError(f"{deeph_dir} is spinful, which the projection does not support")
        eom = info["elements_orbital_map"]
        s_levels = parse_aims_free_atom_levels(aims_dir / "aims.out")
        s_basis = parse_aims_basis_shells(aims_dir / "basis-indices.out", aims_dir / "geometry.in", eom)
        structure_elements[name] = sorted(s_basis)
        for el, shells in s_basis.items():
            if el not in s_levels:
                raise ValueError(f"{aims_dir / 'aims.out'}: no free-atom levels for {el}")
            if el not in basis:
                basis[el], levels[el], source[el] = shells, s_levels[el], name
                continue
            if shells != basis[el]:
                raise ValueError(
                    f"the basis of {el} differs between {source[el]} and {name}: the plan is per element, so every "
                    "structure must use the same species settings"
                )
            ref = levels[el]
            same = len(ref) == len(s_levels[el]) and all(
                (a.n, a.l) == (b.n, b.l) and abs(a.occupation - b.occupation) < 1e-6
                and abs(a.energy_eV - b.energy_eV) < 1e-3
                for a, b in zip(ref, s_levels[el], strict=True)
            )
            if not same:
                raise ValueError(f"the free-atom levels of {el} differ between {source[el]} and {name}")
    if elements is not None:
        missing = sorted(set(elements) - set(basis))
        if missing:
            raise ValueError(f"no representative structure contains {missing}")

    removed, table = propose_removal_plan(levels, basis, tier)
    proposed = {el: [c.selector for c in cands] for el, cands in removed.items()}
    tier_desc = f"tier {tier!r} ({cutoff:g} eV)" if isinstance(tier, str) else f"cutoff {cutoff:g} eV"
    logger.info(f"[auto plan] {tier_desc}, proposed: {proposed or 'nothing'}; checking on {[n for n, _, _ in inputs]}")

    iterations: list[dict[str, Any]] = []
    while True:
        payload = removal_plan_payload(removed)
        free_atom_levels = {(c.element, c.selector): (c.energy_eV, c.depth_eV) for cands in removed.values()
                            for c in cands}
        checks = {
            name: check_removal_plan(
                deeph_dir, payload, tolerance_meV=tolerance_meV, window_factor=window_factor,
                n_kpoints=n_kpoints, kpoints=kpoints, require_h0=require_h0, free_atom_levels=free_atom_levels,
            )
            for name, _, deeph_dir in inputs
        }
        iteration: dict[str, Any] = {
            "plan": {el: [c.selector for c in cands] for el, cands in removed.items()},
            "max_abs_error_meV": {name: c["max_abs_error_meV"] for name, c in checks.items()},
            "failures": {name: c["failure"] for name, c in checks.items() if c["failure"]},
            "checks": checks,
        }
        iterations.append(iteration)
        failing = [name for name, c in checks.items() if not c["passed"]]
        logger.info(f"[auto plan] iteration {len(iterations)}: " + ", ".join(
            f"{name} FAIL ({c['failure']})" if c["failure"]
            else f"{name} {c['max_abs_error_meV']:.2f} meV{'' if c['passed'] else ' FAIL'}"
            for name, c in checks.items()
        ))
        if not failing:
            break
        options = []
        for el in sorted({el for name in failing for el in structure_elements[name]}):
            if not removed.get(el):
                continue
            shell = removed[el][-1]  # the shallowest removed shell of the element
            entries = [sc for name in failing for sc in checks[name]["shell_coupling_eV"]
                       if sc["element"] == el and sc["shell"] == shell.selector]
            score = max((sc["coupling_eV"] for sc in entries), default=0.0)
            options.append((score, -shell.depth_eV, el, shell, any(sc["in_window"] for sc in entries)))
        if not options:  # cannot happen: a structure with nothing removed is exact
            raise RuntimeError(f"[auto plan] {failing} fail with nothing left to drop")
        score, _, el, shell, shell_in_window = max(options, key=lambda o: (o[0], o[1], o[2]))
        removed[el] = removed[el][:-1]
        if not removed[el]:
            del removed[el]
        iteration["dropped"] = {"element": el, "shell": shell.selector, "level": shell.level, "coupling_eV": score,
                                "in_window": shell_in_window,
                                "options": [{"element": o[2], "shell": o[3].selector, "level": o[3].level,
                                             "coupling_eV": o[0], "in_window": o[4]} for o in options]}
        logger.info(f"[auto plan] dropping {el} {shell.level} ({shell.selector}), "
                    + ("in the window" if shell_in_window else f"coupling {score:.3g} eV"))

    final = iterations[-1]
    comment = [
        "Stage 1 (Schur) removal plan written by hamilflow.projection.auto_plan.auto_removal_plan.",
        (
            f"Proposed from the FHI-aims free-atom levels: fully occupied shells more than {cutoff:g} eV below the "
            f"free atom's highest occupied level ({tier_desc}), selected through their atomic basis functions."
        ),
        "Checked on the Hamiltonian of "
        + ", ".join(f"{n} ({final['checks'][n]['hamiltonian']})" for n, _, _ in inputs)
        + ": max |e_reduced - e_full| = "
        + ", ".join(f"{n} {e:.3f} meV" for n, e in final["max_abs_error_meV"].items())
        + f" (tolerance {tolerance_meV:g} meV, window: surviving occupied bands + {window_factor:g}x as many "
        "conduction bands).",
        f"{len(iterations) - 1} shell(s) dropped after failed checks; see the report for every step.",
        "Selectors count the shells of each l in the basis (FHI-aims order): they are not principal quantum numbers.",
    ]
    payload = removal_plan_payload(removed, comment)
    report = {
        "tier": tier,
        "cutoff_eV": cutoff,
        "tier_cutoffs_eV": dict(TIER_CUTOFFS_EV),
        "tolerance_meV": tolerance_meV,
        "window_factor": window_factor,
        "n_kpoints": n_kpoints,
        "kpoints": None if kpoints is None else [list(map(float, k)) for k in kpoints],
        "representatives": [{"name": n, "aims_dir": str(a), "deeph_dir": str(d), "elements": structure_elements[n],
                             "hamiltonian": iterations[0]["checks"][n]["hamiltonian"]} for n, a, d in inputs],
        # on-site energies of the proposed shells against their free-atom levels (first iteration)
        "shell_energy_check": {n: iterations[0]["checks"][n]["shell_energy_check"] for n, _, _ in inputs},
        "basis_source": source,
        "candidates": [c.to_dict() for c in table],
        "basis_shells": {el: [asdict(s) for s in shells] for el, shells in sorted(basis.items())},
        "proposed": proposed,
        "final": {el: [c.selector for c in cands] for el, cands in removed.items()},
        "iterations": iterations,
    }

    plan_path = report_path = None
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        plan_path = out / PLAN_FILENAME
        report_path = out / REPORT_FILENAME
        plan_path.write_text(json.dumps(payload, indent=2) + "\n")
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        logger.info(f"[auto plan] wrote {plan_path} and {report_path}")
    return AutoRemovalPlanResult(payload, report, plan_path, report_path)
