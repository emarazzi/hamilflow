"""
Automatic stage-1 removal plan (``hamilflow.projection.auto_plan``).

Parsers run on trimmed real FHI-aims outputs (``data/auto_plan``: the MoS2 H0 run of projections_benchmark, tight
basis, and the free-atom tables of its Al, hBN, SiC and SiO2 runs). The check and the loop run on the synthetic
Mo1S2-like structure of conftest.py, with fake FHI-aims files describing its basis.
"""

import gzip
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from hamilflow._constants import DEEPX_HAMILTONIAN0_FILENAME
from hamilflow.projection.auto_plan import (
    HAMILTONIAN_H,
    HAMILTONIAN_H0,
    PLAN_FILENAME,
    REPORT_FILENAME,
    TIER_CUTOFFS_EV,
    BasisShell,
    FreeAtomLevel,
    auto_removal_plan,
    check_kpoints,
    check_removal_plan,
    parse_aims_basis_shells,
    parse_aims_free_atom_levels,
    propose_removal_plan,
    removal_plan_payload,
    resolve_tier_cutoff,
    select_representatives,
    usable_hamiltonian,
)
from hamilflow.projection.io import zero_h5_entries
from hamilflow.projection.removal import coerce_removal_plan, resolve_indices_from_rules

DATA = Path(__file__).parent / "data" / "auto_plan"
MOS2 = DATA / "MoS2"
# info.json of the MoS2 conversion (tight basis)
MOS2_ORBITAL_MAP = {"Mo": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 4], "S": [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4]}

# The hand-written plans of projections_benchmark/plans, per element
CORE_ONLY = {
    "B": ["1s"], "C": ["1s"], "N": ["1s"], "O": ["1s"],
    "Al": ["1s", "2s", "1p"], "Si": ["1s", "2s", "1p"], "S": ["1s", "2s", "1p"],
    "Mo": ["1s", "2s", "3s", "1p", "2p", "1d"],
}
SEMICORE = {**CORE_ONLY, "Mo": ["1s", "2s", "3s", "4s", "1p", "2p", "3p", "1d"]}


# --- parsers ------------------------------------------------------------------------------------------------------


def test_free_atom_levels_of_mos2():
    levels = parse_aims_free_atom_levels(MOS2 / "aims.out")
    assert set(levels) == {"Mo", "S"}
    mo = {lv.label: lv for lv in levels["Mo"]}
    assert list(mo) == ["1s", "2s", "3s", "4s", "5s", "2p", "3p", "4p", "3d", "4d"]
    assert mo["4p"].energy_eV == pytest.approx(-38.3174)
    assert mo["4p"].fully_occupied and mo["3d"].fully_occupied
    assert not mo["5s"].fully_occupied and not mo["4d"].fully_occupied
    # the later "List of free ionic orbitals" and "atomic basis orbitals" tables are not free-atom levels
    assert [lv.label for lv in levels["S"]] == ["1s", "2s", "3s", "2p", "3p"]


def test_free_atom_levels_of_several_runs_keep_the_first_table_of_each_species():
    levels = parse_aims_free_atom_levels(DATA / "free_atoms_aims.out")
    assert set(levels) == {"Al", "N", "B", "C", "Si", "O"}
    assert [lv.occupation for lv in levels["B"]] == [2.0, 2.0, 1.0]


def test_gzipped_outputs_are_read(tmp_path):
    for name in ("aims.out", "basis-indices.out", "geometry.in"):
        with open(MOS2 / name, "rb") as fi, gzip.open(tmp_path / f"{name}.gz", "wb") as fo:
            shutil.copyfileobj(fi, fo)
    assert parse_aims_free_atom_levels(tmp_path / "aims.out") == parse_aims_free_atom_levels(MOS2 / "aims.out")
    assert parse_aims_basis_shells(tmp_path / "basis-indices.out", tmp_path / "geometry.in") == (
        parse_aims_basis_shells(MOS2 / "basis-indices.out", MOS2 / "geometry.in")
    )


def test_missing_free_atom_table_is_an_error(tmp_path):
    (tmp_path / "aims.out").write_text("nothing here\n")
    with pytest.raises(ValueError, match="List of occupied orbitals"):
        parse_aims_free_atom_levels(tmp_path / "aims.out")


def test_basis_shells_follow_the_aims_order_with_the_ionic_5s_before_the_atomic_5s():
    shells = parse_aims_basis_shells(MOS2 / "basis-indices.out", MOS2 / "geometry.in", MOS2_ORBITAL_MAP)
    mo_s = [(s.basis_type, s.label, s.selector) for s in shells["Mo"] if s.l == 0]
    assert mo_s == [
        ("atomic", "1s", "1s"), ("atomic", "2s", "2s"), ("atomic", "3s", "3s"), ("atomic", "4s", "4s"),
        ("ionic", "5s", "5s"), ("atomic", "5s", "6s"),
    ]
    mo_p = [(s.basis_type, s.label, s.selector) for s in shells["Mo"] if s.l == 1]
    assert mo_p == [("atomic", "2p", "1p"), ("atomic", "3p", "2p"), ("atomic", "4p", "3p"), ("ionic", "5p", "4p")]
    # S: the ionic 3s comes before the atomic 3s too
    s_s = [(s.basis_type, s.label, s.selector) for s in shells["S"] if s.l == 0]
    assert s_s == [("atomic", "1s", "1s"), ("atomic", "2s", "2s"), ("ionic", "3s", "3s"), ("atomic", "3s", "4s")]
    assert [s.l for s in shells["S"]] == MOS2_ORBITAL_MAP["S"]


def test_basis_that_does_not_match_the_converted_data_is_rejected():
    wrong = {**MOS2_ORBITAL_MAP, "S": MOS2_ORBITAL_MAP["S"][:-1]}
    with pytest.raises(ValueError, match="do not match elements_orbital_map"):
        parse_aims_basis_shells(MOS2 / "basis-indices.out", MOS2 / "geometry.in", wrong)


# --- proposal -----------------------------------------------------------------------------------------------------


def _mos2_proposal(tier):
    levels = parse_aims_free_atom_levels(MOS2 / "aims.out")
    shells = parse_aims_basis_shells(MOS2 / "basis-indices.out", MOS2 / "geometry.in", MOS2_ORBITAL_MAP)
    return propose_removal_plan(levels, shells, tier)


@pytest.mark.parametrize(("tier", "expected"), [("core", CORE_ONLY), ("semicore", SEMICORE)])
def test_tiers_reproduce_the_hand_written_mos2_plans(tier, expected):
    removed, _ = _mos2_proposal(tier)
    assert {el: sorted(c.selector for c in cands) for el, cands in removed.items()} == {
        el: sorted(expected[el]) for el in ("Mo", "S")
    }


def _atomic_basis(levels):
    """An atomic shell for every free-atom level (selectors counted per l in energy order, as in aims)."""
    shells = {}
    for el, el_levels in levels.items():
        counts = {}
        shells[el] = []
        for lv in sorted(el_levels, key=lambda lv: (lv.l, lv.n)):
            counts[lv.l] = counts.get(lv.l, 0) + 1
            shells[el].append(BasisShell("atomic", lv.n, lv.l, f"{counts[lv.l]}{'spdf'[lv.l]}"))
    return shells


@pytest.mark.parametrize(("tier", "expected"), [("core", CORE_ONLY), ("semicore", SEMICORE)])
def test_tiers_on_the_other_benchmark_elements(tier, expected):
    levels = parse_aims_free_atom_levels(DATA / "free_atoms_aims.out")
    removed, _ = propose_removal_plan(levels, _atomic_basis(levels), tier)
    assert {el: sorted(c.selector for c in cands) for el, cands in removed.items()} == {
        el: sorted(expected[el]) for el in levels
    }


def test_partially_occupied_shells_are_never_removed():
    levels = {"X": [FreeAtomLevel(1, 0, 2.0, -500.0), FreeAtomLevel(2, 1, 5.0, -300.0), FreeAtomLevel(2, 0, 1.0, -1.0)]}
    removed, table = propose_removal_plan(levels, _atomic_basis(levels), 10.0)
    assert [c.level for c in removed["X"]] == ["1s"]
    assert {c.level: c.reason for c in table}["2p"] == "partially occupied"


def test_a_level_without_an_atomic_basis_function_is_not_removed():
    levels = {"X": [FreeAtomLevel(1, 0, 2.0, -500.0), FreeAtomLevel(2, 0, 1.0, -1.0)]}
    basis = {"X": [BasisShell("hydro", 1, 0, "1s"), BasisShell("atomic", 2, 0, "2s")]}
    removed, table = propose_removal_plan(levels, basis, "core")
    assert removed == {}
    assert table[0].reason == "no atomic basis function"


def test_cutoff_is_a_tier_or_a_number():
    assert resolve_tier_cutoff("core") == TIER_CUTOFFS_EV["core"]
    assert resolve_tier_cutoff(30) == 30.0
    for bad in ("valence", -1.0, 0, True):
        with pytest.raises((ValueError, TypeError)):
            resolve_tier_cutoff(bad)


def test_core_preset_lies_between_mo_4s_and_al_2p():
    """The benchmark's constraint on the "core" cutoff (see TIER_CUTOFFS_EV)."""
    levels = parse_aims_free_atom_levels(DATA / "free_atoms_aims.out") | parse_aims_free_atom_levels(MOS2 / "aims.out")

    def depth(el, label):
        homo = max(lv.energy_eV for lv in levels[el] if lv.occupation > 0)
        return homo - next(lv.energy_eV for lv in levels[el] if lv.label == label)

    assert depth("Mo", "4s") < TIER_CUTOFFS_EV["core"] < depth("Al", "2p")
    assert depth("O", "2s") < TIER_CUTOFFS_EV["semicore"] < depth("Mo", "4p")


def test_payload_is_an_ordinary_removal_plan():
    removed, _ = _mos2_proposal("semicore")
    payload = removal_plan_payload(removed, ["made by a test"])
    assert payload["_comment"] == ["made by a test"]
    assert [rule["target_elements"] for rule in payload["rules"]] == [["Mo"], ["S"]]
    assert payload["rules"][0]["remove_shells"] == ["1s", "2s", "3s", "4s", "1p", "2p", "3p", "1d"]
    rm, _ = resolve_indices_from_rules(["Mo", "S", "S"], MOS2_ORBITAL_MAP, coerce_removal_plan(payload))
    n_mo = 4 * 1 + 3 * 3 + 5  # Mo 1s-4s, 2p-4p, 3d
    n_s = 2 * 1 + 3  # S 1s 2s 2p
    assert len(rm) == n_mo + 2 * n_s
    # json round trip, as the flow and the files do
    assert coerce_removal_plan(json.loads(json.dumps(payload))) == coerce_removal_plan(payload)


# --- representatives ----------------------------------------------------------------------------------------------


BENCHMARK_ELEMENTS = {
    "Al": {"Al"}, "hBN": {"B", "N"}, "MoS2": {"Mo", "S"}, "MoS2_AA": {"Mo", "S"}, "MoS2_AB": {"Mo", "S"},
    "Si": {"Si"}, "SiC": {"Si", "C"}, "SiO2": {"Si", "O"},
}
BENCHMARK_ATOMS = {"Al": 1, "hBN": 2, "MoS2": 3, "MoS2_AA": 6, "MoS2_AB": 6, "Si": 2, "SiC": 2, "SiO2": 9}


def test_representatives_are_a_small_set_cover():
    chosen = select_representatives(BENCHMARK_ELEMENTS, BENCHMARK_ATOMS)
    assert chosen == ["SiC", "hBN", "MoS2", "Al", "SiO2"]
    assert set().union(*(BENCHMARK_ELEMENTS[n] for n in chosen)) == set().union(*BENCHMARK_ELEMENTS.values())


def test_representatives_prefer_the_smaller_cell():
    assert select_representatives({"big": {"Si"}, "small": {"Si"}}, {"big": 8, "small": 2}) == ["small"]


def test_representatives_override_must_cover_every_element():
    assert select_representatives(BENCHMARK_ELEMENTS, BENCHMARK_ATOMS, ["SiO2", "SiC", "hBN", "MoS2_AA", "Al"]) == [
        "SiO2", "SiC", "hBN", "MoS2_AA", "Al",
    ]
    with pytest.raises(ValueError, match=r"do not contain \['Al'\]"):
        select_representatives(BENCHMARK_ELEMENTS, BENCHMARK_ATOMS, ["SiO2", "SiC", "hBN", "MoS2"])
    with pytest.raises(ValueError, match="not among the structures"):
        select_representatives(BENCHMARK_ELEMENTS, BENCHMARK_ATOMS, ["nope"])


# --- check and loop on the synthetic structure --------------------------------------------------------------------

MO_CORE_PLAN = {"rules": [{"target_elements": ["Mo"], "remove_shells": ["1s"]}]}
CORE_LEVEL = -20000.0
S_CORE_LEVEL = -30000.0
MO_S, S_S = [0], [4, 5]  # orbital indices: Mo s, and the s of both S atoms


def deep_coupled(structure, orbitals, level, scale=300.0, occupation=None):
    """
    Rewrite the structure's hamiltonian.h5 so that ``orbitals`` sit at ``level`` (on site, R = 0) and couple to
    everything else ``scale`` times more strongly than in the random fixture (rows and columns scaled alike, so
    H(-R) = H(R)^dagger still holds): a deep but coupled "core" shell.
    """
    H = structure.H_R.copy()
    diagonal = H[:, orbitals, orbitals].copy()
    H[:, orbitals, :] *= scale
    H[:, :, orbitals] *= scale
    H[:, orbitals, orbitals] = diagonal
    i0 = int(np.nonzero((structure.Rs == 0).all(axis=1))[0][0])
    H[i0, orbitals, orbitals] = level
    structure.write_hamiltonian(H, structure.path / "hamiltonian.h5")
    if occupation is not None:
        info = json.loads((structure.path / "info.json").read_text())
        info["occupation"] = occupation
        (structure.path / "info.json").write_text(json.dumps(info))
    return structure


def test_check_kpoints_are_gamma_and_points_of_the_grid():
    ks = check_kpoints((3, 3, 1), 4)
    np.testing.assert_array_equal(ks[0], [0, 0, 0])
    assert len(ks) == 4 and len({tuple(k) for k in ks}) == 4
    assert np.all((ks * 3) % 1 == 0)
    assert len(check_kpoints((1, 1, 1), 4)) == 1


def test_removing_an_exactly_decoupled_core_level_has_no_error(make_synthetic_structure):
    structure = make_synthetic_structure(core_level=-20000.0)
    check = check_removal_plan(structure.path, MO_CORE_PLAN)
    assert check["passed"] and check["n_removed"] == 1
    assert check["max_abs_error_meV"] < 1e-6
    assert check["index_shift_matching"]
    (coupling,) = check["shell_coupling_eV"]
    assert coupling["element"] == "Mo" and coupling["shell"] == "1s" and coupling["coupling_eV"] < 1e-20
    assert coupling["energy_eV"] == pytest.approx(-20000.0)


def test_matching_finds_the_removed_state_when_it_is_not_the_lowest(make_synthetic_structure):
    """A decoupled orbital above the window: band i + N_removed would be wrong, the removed weight is not."""
    structure = make_synthetic_structure(core_level=50.0)
    check = check_removal_plan(structure.path, MO_CORE_PLAN)
    assert check["max_abs_error_meV"] < 1e-6
    assert not check["index_shift_matching"]


def test_a_coupled_shell_fails(make_synthetic_structure):
    structure = deep_coupled(make_synthetic_structure(), MO_S, CORE_LEVEL)
    check = check_removal_plan(structure.path, MO_CORE_PLAN, kpoints=[[0, 0, 0], [0.5, 0.25, 0]])
    assert not check["passed"]
    assert check["max_abs_error_meV"] > 10
    assert len(check["kpoints"]) == 2
    assert check["shell_coupling_eV"][0]["coupling_eV"] > 0


def test_window_counts_the_surviving_occupied_bands(make_synthetic_structure):
    structure = make_synthetic_structure(core_level=-20000.0)
    # occupation 6: 3 occupied bands, 1 removed -> 2 valence + 2 conduction (factor 1), 1 + 1 with factor 0.5
    assert check_removal_plan(structure.path, MO_CORE_PLAN)["n_window"] == 4
    assert check_removal_plan(structure.path, MO_CORE_PLAN, window_factor=0.5)["n_window"] == 3
    assert check_removal_plan(structure.path, {"rules": []})["n_window"] == 6  # 3 + 3


def test_check_uses_h0_first_then_the_scf_h_and_never_a_placeholder(make_synthetic_structure):
    structure = make_synthetic_structure(core_level=-20000.0)
    # no H0: the SCF H in hamiltonian.h5
    check = check_removal_plan(structure.path, MO_CORE_PLAN)
    assert (check["hamiltonian"], check["hamiltonian_file"]) == (HAMILTONIAN_H, "hamiltonian.h5")
    with pytest.raises(FileNotFoundError, match="hamiltonian0.h5"):
        check_removal_plan(structure.path, MO_CORE_PLAN, require_h0=True)

    # a conversion with H0: hamiltonian.h5 is Delta H, which alone is wrong (here the coupled perturbation)
    structure.write_hamiltonian(structure.H_R, structure.path / DEEPX_HAMILTONIAN0_FILENAME)
    structure.write_hamiltonian(structure.perturbation(), structure.path / "hamiltonian.h5")
    check = check_removal_plan(structure.path, MO_CORE_PLAN)
    assert (check["hamiltonian"], check["hamiltonian_file"]) == (HAMILTONIAN_H0, DEEPX_HAMILTONIAN0_FILENAME)
    assert check["passed"] and check["max_abs_error_meV"] < 1e-6

    # an overlap-only conversion: H0 next to a zero placeholder; without H0 the placeholder is refused
    zero_h5_entries(structure.path / "hamiltonian.h5")
    assert check_removal_plan(structure.path, MO_CORE_PLAN, require_h0=True)["hamiltonian"] == HAMILTONIAN_H0
    (structure.path / DEEPX_HAMILTONIAN0_FILENAME).unlink()
    with pytest.raises(ValueError, match="all zeros"):
        check_removal_plan(structure.path, MO_CORE_PLAN)


def test_spinful_data_is_refused(make_synthetic_structure, tmp_path, fake_aims_run):
    structure = make_synthetic_structure(spinful=True, core_level=-20000.0)
    with pytest.raises(NotImplementedError, match="spinful"):
        check_removal_plan(structure.path, MO_CORE_PLAN)
    with pytest.raises(NotImplementedError, match="spinful"):
        auto_removal_plan([("s", fake_aims_run(tmp_path / "aims"), structure.path)])


def test_auto_plan_keeps_a_decoupled_core_and_writes_plan_and_report(make_synthetic_structure, tmp_path, fake_aims_run):
    structure = make_synthetic_structure(core_level=-20000.0)
    aims_dir = fake_aims_run(tmp_path / "aims")
    result = auto_removal_plan([{"name": "s", "aims_dir": aims_dir, "deeph_dir": structure.path}],
                               tier="semicore", output_dir=tmp_path / "out")
    assert [rule["remove_shells"] for rule in result.removal_plan["rules"]] == [["1s"]]
    assert result.plan_path == tmp_path / "out" / PLAN_FILENAME
    assert json.loads(result.plan_path.read_text()) == result.removal_plan
    report = json.loads((tmp_path / "out" / REPORT_FILENAME).read_text())
    assert report["proposed"] == report["final"] == {"Mo": ["1s"]}
    assert len(report["iterations"]) == 1 and "dropped" not in report["iterations"][0]
    assert {c["level"]: c["removed"] for c in report["candidates"] if c["element"] == "Mo"} == {"1s": True, "2p": False}


def test_auto_plan_drops_a_coupled_shell(make_synthetic_structure, tmp_path, fake_aims_run):
    structure = deep_coupled(make_synthetic_structure(), MO_S, CORE_LEVEL)
    result = auto_removal_plan([("s", fake_aims_run(tmp_path / "aims"), structure.path)], tier="core")
    assert result.removal_plan["rules"] == []
    first, last = result.report["iterations"]
    assert not first["checks"]["s"]["passed"] and last["checks"]["s"]["passed"]
    assert first["dropped"]["element"] == "Mo" and first["dropped"]["shell"] == "1s"
    assert result.report["proposed"] == {"Mo": ["1s"]} and result.report["final"] == {}
    assert last["max_abs_error_meV"]["s"] == 0.0


def test_a_looser_tolerance_keeps_the_coupled_shell(make_synthetic_structure, tmp_path, fake_aims_run):
    structure = deep_coupled(make_synthetic_structure(), MO_S, CORE_LEVEL)
    result = auto_removal_plan([("s", fake_aims_run(tmp_path / "aims"), structure.path)], tolerance_meV=1e9)
    assert result.report["final"] == {"Mo": ["1s"]}


def test_auto_plan_checks_that_the_elements_are_covered(make_synthetic_structure, tmp_path, fake_aims_run):
    structure = make_synthetic_structure(core_level=-20000.0)
    with pytest.raises(ValueError, match=r"no representative structure contains \['O'\]"):
        auto_removal_plan([("s", fake_aims_run(tmp_path / "aims"), structure.path)], elements=["Mo", "S", "O"])


def test_auto_plan_refuses_different_bases_of_an_element(make_synthetic_structure, tmp_path, fake_aims_run):
    first = make_synthetic_structure("a", core_level=-20000.0)
    second = make_synthetic_structure("b", core_level=-20000.0)
    other = fake_aims_run(tmp_path / "aims_b")
    text = (other / "basis-indices.out").read_text()
    (other / "basis-indices.out").write_text(text.replace("1 atomic     1   1   0   0", "1 hydro      1   1   0   0"))
    with pytest.raises(ValueError, match="the basis of Mo differs"):
        auto_removal_plan([("a", fake_aims_run(tmp_path / "aims_a"), first.path), ("b", other, second.path)])


# --- round 2: drop ranking, S_rr guard, odd electron count, on-site sanity check ---------------------------------

TWO_CORES_AIMS_OUT = """
  Species: Mo

  List of occupied orbitals and eigenvalues:
    n    l              occ      energy [Ha]    energy [eV]
    1    0           2.0000      -735.000000    -20000.0000
    2    1           2.0000        -0.183750        -5.0000


  Species: S

  List of occupied orbitals and eigenvalues:
    n    l              occ      energy [Ha]    energy [eV]
    1    0           2.0000     -1102.500000    -30000.0000
    2    1           1.0000        -0.183750        -5.0000

"""


def test_drop_follows_the_coupling_not_the_depth(make_synthetic_structure, tmp_path, fake_aims_run):
    """
    Mo 1s (decoupled) is the shallower removed shell, S 1s (deeper, strongly coupled) the one with the largest W:
    the rule drops S 1s, where dropping the shallowest shell would have dropped Mo 1s.
    """
    structure = make_synthetic_structure(core_level=CORE_LEVEL)
    deep_coupled(structure, S_S, S_CORE_LEVEL, occupation=8)
    aims = fake_aims_run(tmp_path / "aims")
    (aims / "aims.out").write_text(TWO_CORES_AIMS_OUT)
    result = auto_removal_plan([("s", aims, structure.path)], tier="core")
    report = result.report
    assert report["proposed"] == {"Mo": ["1s"], "S": ["1s"]}
    first = report["iterations"][0]
    options = {o["element"]: o for o in first["dropped"]["options"]}
    assert options["S"]["coupling_eV"] > options["Mo"]["coupling_eV"]
    depths = {c["element"]: c["depth_eV"] for c in report["candidates"] if c["removed"]}
    assert depths["Mo"] < depths["S"]
    assert first["dropped"]["element"] == "S"
    assert report["final"] == {"Mo": ["1s"]}
    assert report["iterations"][-1]["checks"]["s"]["max_abs_error_meV"] < 1e-6


def test_s_rr_guard_fails_the_check_and_says_why(make_synthetic_structure, tmp_path, fake_aims_run, monkeypatch,
                                               caplog):
    from hamilflow.projection import auto_plan

    structure = make_synthetic_structure(core_level=CORE_LEVEL)
    monkeypatch.setattr(auto_plan, "MIN_S_RR_EIGENVALUE", 10.0)  # every S_rr is "ill-conditioned"
    check = check_removal_plan(structure.path, MO_CORE_PLAN)
    assert not check["passed"] and "S_rr has an eigenvalue" in check["failure"]
    with caplog.at_level("INFO", logger="hamilflow.projection.auto_plan"):
        result = auto_removal_plan([("s", fake_aims_run(tmp_path / "aims"), structure.path)])
    first = result.report["iterations"][0]
    assert "S_rr" in first["failures"]["s"] and first["dropped"]["shell"] == "1s"
    assert result.report["final"] == {}
    assert "s FAIL (S_rr has an eigenvalue" in caplog.text


@pytest.mark.parametrize(("occupation", "n_window"), [(5, 4), (7, 5), (6.5, 5)])
def test_window_rounds_an_odd_electron_count_up(make_synthetic_structure, occupation, n_window):
    structure = make_synthetic_structure(core_level=CORE_LEVEL)
    info = json.loads((structure.path / "info.json").read_text())
    info["occupation"] = occupation
    (structure.path / "info.json").write_text(json.dumps(info))
    check = check_removal_plan(structure.path, MO_CORE_PLAN)
    # ceil(occupation / 2) occupied bands, 1 removed, as many conduction bands, at most the 5 kept orbitals
    assert check["n_occupied_bands"] == math.ceil(occupation / 2)
    assert check["n_window"] == n_window


def test_delta_h_without_h0_is_refused_by_the_on_site_check(make_synthetic_structure, tmp_path, fake_aims_run):
    """A Delta H converted without its hamiltonian0.h5: the Mo 1s on-site energy is far from its free-atom level."""
    structure = make_synthetic_structure(core_level=CORE_LEVEL)
    structure.write_hamiltonian(structure.perturbation(), structure.path / "hamiltonian.h5")
    with pytest.raises(ValueError, match="Delta H"):
        auto_removal_plan([("s", fake_aims_run(tmp_path / "aims"), structure.path)])


def test_on_site_check_is_reported(make_synthetic_structure, tmp_path, fake_aims_run):
    structure = make_synthetic_structure(core_level=CORE_LEVEL)
    report = auto_removal_plan([("s", fake_aims_run(tmp_path / "aims"), structure.path)]).report
    (entry,) = report["shell_energy_check"]["s"]
    assert entry["element"] == "Mo" and entry["shell"] == "1s" and entry["ok"] and entry["sets_shift"]
    assert entry["difference_eV"] == pytest.approx(0.0, abs=1e-6)
    assert entry["atom_shift_eV"] == pytest.approx(0.0, abs=1e-6)
    assert entry["threshold_eV"] == pytest.approx(0.1 * 19995.0)


def test_usable_hamiltonian_without_loading(make_synthetic_structure):
    structure = make_synthetic_structure(core_level=CORE_LEVEL)
    assert usable_hamiltonian(structure.path) == HAMILTONIAN_H
    zero_h5_entries(structure.path / "hamiltonian.h5")
    with pytest.raises(ValueError, match="zero placeholder"):
        usable_hamiltonian(structure.path)
    structure.write_hamiltonian(structure.H_R, structure.path / DEEPX_HAMILTONIAN0_FILENAME)
    assert usable_hamiltonian(structure.path) == HAMILTONIAN_H0


BENCHMARK = Path.home() / "Desktop/work/DeepH/projections_benchmark/h0_delta"


@pytest.mark.slow
@pytest.mark.skipif(not (BENCHMARK / "deeph_h0" / "MoS2").is_dir(), reason="projections_benchmark not available")
def test_benchmark_mos2_h0(tmp_path):
    """The real MoS2 H0 (tight basis): "core" keeps the Mo 4s/4p, "semicore" drops the Mo 4p after the check."""
    rep = [("MoS2", BENCHMARK / "aims_h0" / "MoS2", BENCHMARK / "deeph_h0" / "MoS2")]
    core = auto_removal_plan(rep, tier="core").report
    assert {el: sorted(v) for el, v in core["final"].items()} == {el: sorted(CORE_ONLY[el]) for el in ("Mo", "S")}
    assert core["iterations"][0]["max_abs_error_meV"]["MoS2"] < 1.0
    semicore = auto_removal_plan(rep, tier="semicore").report
    first = semicore["iterations"][0]
    assert first["max_abs_error_meV"]["MoS2"] > 10 and first["dropped"]["level"] == "4p"
    assert semicore["iterations"][-1]["max_abs_error_meV"]["MoS2"] < 10


MO_S_AND_P_PLAN = {"rules": [{"target_elements": ["Mo"], "remove_shells": ["1s", "1p"]}]}
MO_P = [1, 2, 3]


def _set_mo_core_levels(structure, s_level, p_level, image_hopping=0.0):
    """
    Mo s and p at the given (H, S) energies (H = level x S within each shell, also between the Mo images),
    plus ``image_hopping`` on the Mo s - Mo s blocks of R != 0.
    """
    H = structure.H_R.copy()
    for orbitals, level in ((MO_S, s_level), (MO_P, p_level)):
        block = np.ix_(orbitals, orbitals)
        for iR, R in enumerate(structure.Rs):
            H[iR][block] = level * structure.S_R[iR][block] + (image_hopping if orbitals is MO_S and R.any() else 0)
    structure.write_hamiltonian(H, structure.path / "hamiltonian.h5")
    info = json.loads((structure.path / "info.json").read_text())
    info["occupation"] = 10  # the 4 removed orbitals are occupied
    (structure.path / "info.json").write_text(json.dumps(info))


# free-atom levels (energy, depth below the HOMO) of the two removed Mo shells
MO_LEVELS = {("Mo", "1s"): (-20000.0, 19995.0), ("Mo", "1p"): (-19000.0, 18995.0)}


def test_a_uniform_scf_shift_of_an_atom_passes(make_synthetic_structure):
    """All removed shells of the atom 8 eV above their free-atom levels (beyond the 5 eV floor): one shift."""
    structure = make_synthetic_structure()
    _set_mo_core_levels(structure, -20000.0 + 8.0, -19000.0 + 8.0)
    check = check_removal_plan(structure.path, MO_S_AND_P_PLAN, free_atom_levels=MO_LEVELS)
    deepest, other = check["shell_energy_check"]
    assert (deepest["shell"], other["shell"]) == ("1s", "1p") and deepest["sets_shift"] and not other["sets_shift"]
    assert deepest["atom_shift_eV"] == pytest.approx(8.0) == other["atom_shift_eV"]
    assert other["difference_eV"] == pytest.approx(0.0, abs=1e-6) and other["ok"]


def test_swapped_shells_are_refused_after_the_shift(make_synthetic_structure):
    """Selectors swapped (s and p levels exchanged): the shift (+1000 eV) is within 10 % of the 1s depth, but the
    other shell is then 2000 eV off."""
    structure = make_synthetic_structure()
    _set_mo_core_levels(structure, -19000.0, -20000.0)
    with pytest.raises(ValueError, match=r"Mo 1p: .*after the atom's shift -2000.00 eV"):
        check_removal_plan(structure.path, MO_S_AND_P_PLAN, free_atom_levels=MO_LEVELS)


def test_delta_h_is_refused_by_the_shift_of_the_deepest_shell(make_synthetic_structure):
    structure = make_synthetic_structure()
    _set_mo_core_levels(structure, 0.5, -0.3)  # Delta H: the core levels near 0
    with pytest.raises(ValueError, match=r"Mo 1s: .*\(shift \+20000.50 eV, limit 1999.50 eV\)"):
        check_removal_plan(structure.path, MO_S_AND_P_PLAN, free_atom_levels=MO_LEVELS)


SHALLOW_LEVELS = {("Mo", "1s"): (-50.0, 45.0), ("Mo", "1p"): (-30.0, 25.0)}  # e.g. Li 1s under "semicore"


def test_a_shallow_deepest_shell_gets_the_floor(make_synthetic_structure):
    """0.1 x 45 eV = 4.5 eV, but the 5 eV floor applies: a 4.9 eV SCF shift passes."""
    structure = make_synthetic_structure()
    _set_mo_core_levels(structure, -50.0 + 4.9, -30.0 + 4.9)
    deepest, _ = check_removal_plan(structure.path, MO_S_AND_P_PLAN, free_atom_levels=SHALLOW_LEVELS)[
        "shell_energy_check"]
    assert deepest["sets_shift"] and deepest["ok"] and deepest["threshold_eV"] == 5.0
    assert deepest["atom_shift_eV"] == pytest.approx(4.9)


def test_a_shallow_delta_h_is_still_refused(make_synthetic_structure):
    structure = make_synthetic_structure()
    _set_mo_core_levels(structure, 0.5, -0.3)
    with pytest.raises(ValueError, match=r"Mo 1s: .*\(shift \+50.50 eV, limit 5.00 eV\)"):
        check_removal_plan(structure.path, MO_S_AND_P_PLAN, free_atom_levels=SHALLOW_LEVELS)



# --- round 3 stress-test fixes: valence shells, n_val <= 0, shells in the window ---------------------------------

def test_a_valence_shell_far_from_its_free_atom_level_is_not_refused(make_synthetic_structure):
    """1p 6 eV below the HOMO, on site 12 eV off (neighbours' potential): reported, not enforced."""
    structure = make_synthetic_structure()
    _set_mo_core_levels(structure, -20000.0, -10.0 + 12.0)
    levels = {("Mo", "1s"): (-20000.0, 19995.0), ("Mo", "1p"): (-10.0, 6.0)}
    deepest, valence = check_removal_plan(structure.path, MO_S_AND_P_PLAN, free_atom_levels=levels)[
        "shell_energy_check"]
    assert deepest["ok"] is True and valence["ok"] is None
    assert valence["difference_eV"] == pytest.approx(12.0)


def test_an_atom_with_only_shallow_removed_shells_is_not_enforced(make_synthetic_structure):
    structure = make_synthetic_structure()
    _set_mo_core_levels(structure, 0.5, -0.3)  # 20 eV off the 1s level, but the 1s is only 15 eV deep
    levels = {("Mo", "1s"): (-20.0, 15.0), ("Mo", "1p"): (-10.0, 6.0)}
    check = check_removal_plan(structure.path, MO_S_AND_P_PLAN, free_atom_levels=levels)
    assert [e["ok"] for e in check["shell_energy_check"]] == [None, None]


def test_on_site_check_ignores_the_periodic_images(make_synthetic_structure):
    """The check reads the R = 0 block: a large coupling to the atom's own images does not move the level."""
    structure = make_synthetic_structure()
    _set_mo_core_levels(structure, -20000.0, -19000.0, image_hopping=500.0)  # moves the level at Gamma by keV
    (entry, _) = check_removal_plan(structure.path, MO_S_AND_P_PLAN, free_atom_levels=MO_LEVELS)[
        "shell_energy_check"]
    assert entry["atom_shift_eV"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(("plan", "n_removed"), [(MO_CORE_PLAN, 1), (MO_S_AND_P_PLAN, 4)], ids=["n_val=0", "n_val<0"])
def test_no_valence_band_left_fails_the_check(make_synthetic_structure, plan, n_removed):
    structure = make_synthetic_structure(core_level=CORE_LEVEL)
    info = json.loads((structure.path / "info.json").read_text())
    info["occupation"] = 2  # one occupied band
    (structure.path / "info.json").write_text(json.dumps(info))
    check = check_removal_plan(structure.path, plan)
    assert not check["passed"] and check["n_removed"] == n_removed and check["n_window"] == 0
    assert "no valence band is left" in check["failure"]


def test_no_valence_band_left_makes_the_loop_drop(make_synthetic_structure, tmp_path, fake_aims_run):
    structure = make_synthetic_structure(core_level=CORE_LEVEL)
    info = json.loads((structure.path / "info.json").read_text())
    info["occupation"] = 2
    (structure.path / "info.json").write_text(json.dumps(info))
    report = auto_removal_plan([("s", fake_aims_run(tmp_path / "aims"), structure.path)]).report
    first = report["iterations"][0]
    assert "no valence band" in first["failures"]["s"] and first["dropped"]["shell"] == "1s"
    assert report["final"] == {}


SHALLOW_S_AIMS_OUT = """
  Species: Mo

  List of occupied orbitals and eigenvalues:
    n    l              occ      energy [Ha]    energy [eV]
    1    0           2.0000        -0.734987       -20.0000
    2    1           2.0000        -0.183750        -5.0000


  Species: S

  List of occupied orbitals and eigenvalues:
    n    l              occ      energy [Ha]    energy [eV]
    1    0           1.0000        -0.183750        -5.0000

"""


def test_a_shell_in_the_window_is_logged_as_such(make_synthetic_structure, tmp_path, fake_aims_run, caplog):
    """A shallow candidate whose (H, S) energy is above the window: dropped first, 'in the window', no number."""
    structure = deep_coupled(make_synthetic_structure(), MO_S, 50.0, scale=1.0)
    aims = fake_aims_run(tmp_path / "aims")
    (aims / "aims.out").write_text(SHALLOW_S_AIMS_OUT)
    with caplog.at_level("INFO", logger="hamilflow.projection.auto_plan"):
        report = auto_removal_plan([("s", aims, structure.path)], tier=3.0).report
    first = report["iterations"][0]
    (coupling,) = first["checks"]["s"]["shell_coupling_eV"]
    assert coupling["in_window"] is True
    assert first["dropped"]["in_window"] is True and first["dropped"]["options"][0]["in_window"] is True
    assert "dropping Mo 1s (1s), in the window" in caplog.text
    assert report["shell_energy_check"]["s"][0]["ok"] is None  # 15 eV deep: not enforced
