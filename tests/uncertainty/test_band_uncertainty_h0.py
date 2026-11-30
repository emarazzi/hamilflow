"""
Band uncertainty of models trained on Delta H = H - H0 (``add_h0``): their folders hold Delta H and H0, and every
result must be that of the same ensemble stored as full H.
"""

import shutil

import numpy as np
import pytest
from deepx_dock.CONSTANT import DEEPX_HAMILTONIAN_FILENAME

from hamilflow._constants import DEEPX_HAMILTONIAN0_FILENAME
from hamilflow.uncertainty.band_uncertainty import BandUncertaintyCalculator

NAME = "tMoS2-001"
MESH = (2, 2, 1)
SCALE = 0.02
COMPARED = ("sigma_eV", "sigma_eV_avg_ham", "eigvals_avg_ham_eV", "member_deviation_eV")


def write_member(structure, folder, H_R, h0_R=None):
    """A model folder of `structure` holding H_R, or H_R - h0_R and h0_R."""
    folder.mkdir(parents=True)
    for path in structure.path.iterdir():
        if path.name != DEEPX_HAMILTONIAN_FILENAME:
            shutil.copy(path, folder / path.name)
    if h0_R is None:
        structure.write_hamiltonian(H_R, folder / DEEPX_HAMILTONIAN_FILENAME)
    else:
        structure.write_hamiltonian(H_R - h0_R, folder / DEEPX_HAMILTONIAN_FILENAME)
        structure.write_hamiltonian(h0_R, folder / DEEPX_HAMILTONIAN0_FILENAME)


@pytest.fixture
def ensembles(make_synthetic_structure, tmp_path):
    """The same 3 members stored as full H and as Delta H + H0, and a DFT folder of each kind."""
    structure = make_synthetic_structure("input")
    h0_R = 2.0 * structure.perturbation(seed=21)
    members = [structure.H_R + SCALE * structure.perturbation(seed=i) for i in range(3)]
    dirs = {"full": [], "delta": []}
    for i, H_R in enumerate(members):
        write_member(structure, tmp_path / "full" / f"model_{i}" / NAME, H_R)
        write_member(structure, tmp_path / "delta" / f"model_{i}" / NAME, H_R, h0_R)
        dirs["full"].append(tmp_path / "full" / f"model_{i}")
        dirs["delta"].append(tmp_path / "delta" / f"model_{i}")
    write_member(structure, tmp_path / "dft_full" / NAME, structure.H_R)
    write_member(structure, tmp_path / "dft_delta" / NAME, structure.H_R, h0_R)
    return dirs


def per_k(result, key):
    return np.array([e[key] for e in result["kpoints"].values()])


@pytest.mark.parametrize("method", ["exact", "projected"])
def test_add_h0_reproduces_the_full_hamiltonian_ensemble(ensembles, tmp_path, method):
    options = {"grid_mesh": MESH, "method": method}
    ref = BandUncertaintyCalculator(**options).compute(ensembles["full"], tmp_path / "avg_full", n_jobs=1)[NAME]
    res = BandUncertaintyCalculator(**options, add_h0=True).compute(ensembles["delta"], tmp_path / "avg_delta",
                                                                    n_jobs=1)[NAME]
    assert res["add_h0"] is True and "add_h0" not in ref
    for key in COMPARED:
        np.testing.assert_allclose(per_k(res, key), per_k(ref, key), atol=1e-9, err_msg=key)
    np.testing.assert_allclose(res["per_model_gap_eV"], ref["per_model_gap_eV"], atol=1e-9)
    np.testing.assert_allclose(res["per_model_rigid_shift_eV"], ref["per_model_rigid_shift_eV"], atol=1e-9)


def test_without_add_h0_delta_h_is_diagonalized_as_is(ensembles, tmp_path):
    ref = BandUncertaintyCalculator(grid_mesh=MESH).compute(ensembles["full"], tmp_path / "a", n_jobs=1)[NAME]
    res = BandUncertaintyCalculator(grid_mesh=MESH).compute(ensembles["delta"], tmp_path / "b", n_jobs=1)[NAME]
    assert np.abs(per_k(res, "eigvals_avg_ham_eV") - per_k(ref, "eigvals_avg_ham_eV")).max() > 1e-3


def test_add_h0_comparison_to_dft(ensembles, tmp_path):
    ref = BandUncertaintyCalculator(grid_mesh=MESH).compare_averaged_to_dft(
        ensembles["full"], tmp_path / "avg_full", tmp_path / "dft_full", n_jobs=1)[NAME]
    res = BandUncertaintyCalculator(grid_mesh=MESH, add_h0=True).compare_averaged_to_dft(
        ensembles["delta"], tmp_path / "avg_delta", tmp_path / "dft_delta", n_jobs=1)[NAME]
    for key in ("abs_err_eV",):
        np.testing.assert_allclose(per_k(res, key), per_k(ref, key), atol=1e-9)
    assert res["avg_vs_dft_rigid_shift_eV"] == pytest.approx(ref["avg_vs_dft_rigid_shift_eV"], abs=1e-9)


def test_add_h0_without_an_h0_file_is_an_error(ensembles, tmp_path):
    with pytest.raises(FileNotFoundError, match="add_h0"):
        BandUncertaintyCalculator(grid_mesh=MESH, add_h0=True).compute(ensembles["full"], tmp_path / "avg", n_jobs=1)


def test_dft_folder_with_h0_but_no_add_h0_is_warned_about(ensembles, tmp_path, caplog):
    """Its hamiltonian.h5 is probably Delta H. Member folders are not warned about: hamiltonian0.h5 is linked
    next to the predictions of any model."""
    with caplog.at_level("WARNING", logger="hamilflow.uncertainty.band_uncertainty"):
        BandUncertaintyCalculator(grid_mesh=MESH).compare_averaged_to_dft(
            ensembles["delta"], tmp_path / "avg", tmp_path / "dft_delta", n_jobs=1)
    warnings = [r.message for r in caplog.records if "probably Delta H" in r.message]
    assert len(warnings) == 1 and "dft_delta" in warnings[0]
    caplog.clear()
    with caplog.at_level("WARNING", logger="hamilflow.uncertainty.band_uncertainty"):
        BandUncertaintyCalculator(grid_mesh=MESH).compute(ensembles["delta"], tmp_path / "avg2", n_jobs=1)
        BandUncertaintyCalculator(grid_mesh=MESH).compare_averaged_to_dft(
            ensembles["delta"], tmp_path / "avg3", tmp_path / "dft_full", n_jobs=1)
    assert not [r for r in caplog.records if "probably Delta H" in r.message]


def test_aligned_hamiltonians_get_the_structures_h0_linked(ensembles, tmp_path):
    aligned = tmp_path / "aligned"
    BandUncertaintyCalculator(grid_mesh=MESH, add_h0=True, aligned_hamiltonian_dir=aligned).compute(
        ensembles["delta"], tmp_path / "avg", n_jobs=1)
    for i in range(3):
        link = aligned / f"model_{i + 1}" / NAME / DEEPX_HAMILTONIAN0_FILENAME
        assert link.is_symlink()
        assert link.resolve() == (ensembles["delta"][0] / NAME / DEEPX_HAMILTONIAN0_FILENAME).resolve()
    # without add_h0 nothing is linked
    BandUncertaintyCalculator(grid_mesh=MESH, aligned_hamiltonian_dir=tmp_path / "plain").compute(
        ensembles["full"], tmp_path / "avg_full", n_jobs=1)
    assert not (tmp_path / "plain" / "model_1" / NAME / DEEPX_HAMILTONIAN0_FILENAME).exists()
