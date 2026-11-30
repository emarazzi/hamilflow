"""Folder-wide band structures: every DeepH subfolder, any solver, against a direct diagonalization."""

import h5py
import numpy as np
import pytest
import scipy.linalg

from hamilflow.band_structures.batch import BandOptions, compute_band_structure, find_structure_dirs, main, run_folder
from hamilflow.sparse_hamiltonian import SparseHamiltonianObj
from hamilflow.sparse_hamiltonian.eigensolver import eigh_generalized, eigh_generalized_sparse

LABELS = [["GAMMA", "X"], ["Y", "GAMMA"]]


@pytest.fixture
def kpath_file(tmp_path_factory):
    """A path with its own points: the synthetic cell's SeeK-path labels depend on its exact shape."""
    import json

    f = tmp_path_factory.mktemp("kpath") / "path.json"
    f.write_text(json.dumps({"points": {"GAMMA": [0, 0, 0], "X": [0.5, 0, 0], "Y": [0, 0.5, 0.2]},
                             "path": "GAMMA-X|Y-GAMMA", "density": 10}))
    return str(f)


@pytest.fixture
def parent(tmp_path, make_synthetic_structure):
    for i, spinful in enumerate([False, True]):
        make_synthetic_structure(tmp_path / f"structure_{i}", spinful=spinful, seed=i)
    (tmp_path / "structure_junk").mkdir()  # no inputs: skipped
    (tmp_path / "notes.txt").write_text("not a folder")
    return tmp_path


def reference_bands(case_dir, kpoints):
    obj = SparseHamiltonianObj(case_dir)
    return np.stack([scipy.linalg.eigh(*obj.Sk_and_Hk(k)[::-1], eigvals_only=True) for k in kpoints], axis=1)


def read(path):
    with h5py.File(path, "r") as f:
        return {k: f[k][()] for k in ("band_data", "kpoints_frac_list", "fermi_energy_before_shift_eV",
                                      "hsk_symbol_list")}


def test_eigh_generalized_sparse_matches_dense(synthetic_structure):
    obj = SparseHamiltonianObj(synthetic_structure.path)
    for k in [(0, 0, 0), (0.13, 0.37, 0.0), (0.21, -0.44, 0.3)]:
        H, S = obj._sparse_k(np.array(k)), obj._s_obj._sparse_k(np.array(k))
        np.testing.assert_allclose(eigh_generalized_sparse(H, S, eigvals_only=True),
                                   eigh_generalized(H.toarray(), S.toarray(), eigvals_only=True), atol=1e-11)


def test_diag_sparse_assembly_matches_default(synthetic_structure):
    obj = SparseHamiltonianObj(synthetic_structure.path)
    ks = np.array([(0, 0, 0), (0.5, 0, 0), (0.21, -0.44, 0.3)])
    np.testing.assert_allclose(obj.diag(ks, n_jobs=2, sparse_assembly=True), obj.diag(ks, n_jobs=2), atol=1e-11)
    with pytest.raises(ValueError, match="sparse_assembly"):
        obj.diag(ks, sparse_assembly=True, sparse_calc=True)


def test_find_structure_dirs_skips_incomplete(parent):
    assert [d.name for d in find_structure_dirs(parent)] == ["structure_0", "structure_1"]


def test_run_folder_full_matches_direct_diagonalization(parent, kpath_file):
    results = run_folder(parent, BandOptions(kpath=kpath_file, solver="full", n_jobs=1))
    assert set(results) == {parent / "structure_0", parent / "structure_1"}
    assert all(err is None for err in results.values())
    for d in results:
        out = read(d / "band_data.h5")
        ref = reference_bands(d, out["kpoints_frac_list"])
        np.testing.assert_allclose(out["band_data"] + out["fermi_energy_before_shift_eV"], ref, atol=1e-10)
        assert [list(map(bytes.decode, s)) for s in out["hsk_symbol_list"]] == LABELS


def test_default_path_is_seekpath(parent):
    compute_band_structure(parent / "structure_0", BandOptions(solver="full", n_jobs=1))
    labels = {s.decode() for seg in read(parent / "structure_0" / "band_data.h5")["hsk_symbol_list"] for s in seg}
    assert "GAMMA" in labels and len(labels) > 2


def test_band_window_keeps_same_indices_at_every_k(parent, kpath_file):
    d = parent / "structure_0"
    full = compute_band_structure(d, BandOptions(kpath=kpath_file, solver="full", n_jobs=1)).band_data
    window = compute_band_structure(d, BandOptions(kpath=kpath_file, solver="full", n_jobs=1, num_band=3, emin=-1.0))
    start = int(np.nonzero(full.max(axis=1) >= -1.0)[0][0])
    start = min(start, full.shape[0] - 3)
    np.testing.assert_allclose(window.band_data + window.fermi_energy_before_shift,
                               full[start:start + 3] + window.fermi_energy_before_shift, atol=1e-12)


def test_sparse_solver_matches_full(parent, kpath_file):
    d = parent / "structure_1"
    full = compute_band_structure(d, BandOptions(kpath=kpath_file, solver="full", n_jobs=1))
    sparse = compute_band_structure(d, BandOptions(kpath=kpath_file, solver="sparse", n_jobs=1, num_band=4,
                                                   emin=-1e3, output_filename="sparse.h5"))
    ref = full.band_data + full.fermi_energy_before_shift
    got = sparse.band_data + sparse.fermi_energy_before_shift
    np.testing.assert_allclose(got, ref[:4], atol=1e-6)


def test_failure_in_one_structure_does_not_stop_the_others(parent, kpath_file):
    (parent / "structure_1" / "overlap.h5").write_bytes(b"corrupt")
    results = run_folder(parent, BandOptions(kpath=kpath_file, solver="full", n_jobs=1))
    assert results[parent / "structure_0"] is None
    assert results[parent / "structure_1"] is not None


def test_gpu_solver_without_gpu_raises(parent, monkeypatch, kpath_file):
    monkeypatch.setenv("HAMILFLOW_GPU", "0")
    from hamilflow.sparse_hamiltonian import dense_backend

    monkeypatch.setattr(dense_backend, "_gpu_cache", {})
    results = run_folder(parent, BandOptions(kpath=kpath_file, solver="gpu", n_jobs=1), pattern="structure_0")
    assert "no GPU backend" in results[parent / "structure_0"]


def test_cli_workers_and_skip_existing(parent, kpath_file):
    main([str(parent), "--kpath", kpath_file, "--solver", "full", "--workers", "2", "--n-jobs", "1"])
    out = parent / "structure_0" / "band_data.h5"
    mtime = out.stat().st_mtime_ns
    main([str(parent), "--kpath", kpath_file, "--solver", "full", "--skip-existing"])
    assert out.stat().st_mtime_ns == mtime
    assert (parent / "structure_1" / "band_data.h5").is_file()


@pytest.mark.gpu
def test_gpu_sparse_upload_matches_cpu(synthetic_structure, monkeypatch):
    """With a GPU and matrices above GPU_MIN_DIM the sparse matrices are densified on the device."""
    from hamilflow.sparse_hamiltonian import dense_backend

    monkeypatch.setattr("hamilflow.sparse_hamiltonian.eigensolver.get_backend",
                        lambda n: dense_backend.gpu_backend())
    obj = SparseHamiltonianObj(synthetic_structure.path)
    k = np.array([0.21, -0.44, 0.3])
    H, S = obj._sparse_k(k), obj._s_obj._sparse_k(k)
    ref = scipy.linalg.eigh(H.toarray(), S.toarray(), eigvals_only=True)
    np.testing.assert_allclose(eigh_generalized_sparse(H, S, eigvals_only=True), ref, atol=1e-10)
    vals, vecs = eigh_generalized_sparse(H, S)
    np.testing.assert_allclose(H.toarray() @ vecs, S.toarray() @ vecs * vals, atol=1e-10)


def test_joints_listed_once_breaks_kept(parent):
    """GAMMA-X-Y|GAMMA-Y: X joins two segments and is listed once; the break between Y and GAMMA keeps
    both points."""
    from hamilflow.band_structures.band_data_generator import SparseBandDataGenerator
    from hamilflow.band_structures.kpath import labels_kpath, structure_cell

    obj = SparseHamiltonianObj(parent / "structure_0")
    cell = structure_cell(obj.lattice, obj.frac_coords, obj.elements)
    points = {"GAMMA": [0, 0, 0], "X": [0.5, 0, 0], "Y": [0, 0.5, 0]}
    spell = labels_kpath(cell, "GAMMA-X-Y|GAMMA-Y", points=points)
    conf = {"k_list_spell": spell}
    raw = SparseBandDataGenerator(obj, conf)
    merged = SparseBandDataGenerator(obj, conf, merge_joints=True)

    assert merged.kpoints_quantity == raw.kpoints_quantity - 1  # only X merged, not the break Y|GAMMA
    assert sum(merged.k_path_density_list) == merged.kpoints_quantity
    assert len(merged.kpoints_distance_list) == merged.kpoints_quantity
    k = np.array(merged.kpoints_frac_list)
    consecutive_equal = [i for i in range(1, len(k)) if np.allclose(k[i], k[i - 1])]
    assert consecutive_equal == []
    # the break keeps both ends, at the same distance
    n0, n1 = merged.k_path_density_list[:2]
    np.testing.assert_allclose(k[n0 + n1 - 1], points["Y"])
    np.testing.assert_allclose(k[n0 + n1], points["GAMMA"])
    np.testing.assert_allclose(merged.hsk_distance_list, raw.hsk_distance_list)
    # remaining points and distances are those of the raw list, minus the duplicate
    drop = raw.k_path_density_list[0]
    np.testing.assert_allclose(k, np.delete(np.array(raw.kpoints_frac_list), drop, axis=0))
    np.testing.assert_allclose(merged.kpoints_distance_list, np.delete(raw.kpoints_distance_list, drop))


def test_band_data_with_canonical_orthogonalization(parent):
    from hamilflow.band_structures.band_data_generator import SparseBandDataGenerator
    from hamilflow.band_structures.kpath import labels_kpath, structure_cell
    from hamilflow.sparse_hamiltonian.ill_conditioned import canonical_orthogonalization_eig

    obj = SparseHamiltonianObj(parent / "structure_0")
    cell = structure_cell(obj.lattice, obj.frac_coords, obj.elements)
    points = {"GAMMA": [0, 0, 0], "X": [0.5, 0, 0]}
    gen = SparseBandDataGenerator(obj, {"k_list_spell": labels_kpath(cell, "GAMMA-X", points=points)})
    ks = np.array(gen.kpoints_frac_list)
    threshold = min(np.linalg.eigvalsh(obj.Sk_and_Hk(k)[0])[0] for k in ks) + 0.01
    gen.calc_band_data(n_jobs=1, ill_method="canonical", ill_threshold=threshold)
    expected = np.stack([canonical_orthogonalization_eig(*obj.Sk_and_Hk(k)[::-1], threshold)[0] for k in ks], axis=1)
    assert np.any(expected == 1e4)  # something is cut
    np.testing.assert_allclose(gen.band_data, expected - gen.fermi_energy_before_shift, atol=1e-9)


def test_add_h0_gives_the_bands_of_delta_h_plus_h0(tmp_path, make_synthetic_structure, kpath_file):
    import shutil

    from deepx_dock.CONSTANT import DEEPX_HAMILTONIAN_FILENAME

    from hamilflow._constants import DEEPX_HAMILTONIAN0_FILENAME

    full = make_synthetic_structure(tmp_path / "full")
    h0_R = 2.0 * full.perturbation(seed=4)
    delta = tmp_path / "delta"
    shutil.copytree(full.path, delta)
    full.write_hamiltonian(full.H_R - h0_R, delta / DEEPX_HAMILTONIAN_FILENAME)
    full.write_hamiltonian(h0_R, delta / DEEPX_HAMILTONIAN0_FILENAME)

    options = BandOptions(kpath=kpath_file, solver="full", n_jobs=1)
    ref = compute_band_structure(full.path, options).band_data
    with_h0 = compute_band_structure(delta, BandOptions(kpath=kpath_file, solver="full", n_jobs=1, add_h0=True))
    np.testing.assert_allclose(with_h0.band_data, ref, atol=1e-9)
    assert np.abs(compute_band_structure(delta, options).band_data - ref).max() > 1e-3
    with pytest.raises(FileNotFoundError, match="add_h0"):
        compute_band_structure(full.path, BandOptions(kpath=kpath_file, solver="full", n_jobs=1, add_h0=True))


def test_add_h0_skips_folders_without_h0_and_without_it_h0_is_warned_about(tmp_path, make_synthetic_structure,
                                                                           kpath_file, caplog):
    from hamilflow._constants import DEEPX_HAMILTONIAN0_FILENAME
    from hamilflow.band_structures.band_calculation import get_hamiltonian

    with_h0 = make_synthetic_structure(tmp_path / "structure_0")
    make_synthetic_structure(tmp_path / "structure_1", seed=1)
    with_h0.write_hamiltonian(0 * with_h0.H_R, with_h0.path / DEEPX_HAMILTONIAN0_FILENAME)

    with caplog.at_level("WARNING"):
        assert find_structure_dirs(tmp_path, extra_files=(DEEPX_HAMILTONIAN0_FILENAME,)) == [with_h0.path]
    assert any("structure_1" in r.message and DEEPX_HAMILTONIAN0_FILENAME in r.message for r in caplog.records)
    results = run_folder(tmp_path, BandOptions(kpath=kpath_file, solver="full", n_jobs=1, add_h0=True))
    assert list(results) == [with_h0.path] and results[with_h0.path] is None

    caplog.clear()
    with caplog.at_level("WARNING"):
        compute_band_structure(with_h0.path, BandOptions(kpath=kpath_file, solver="full", n_jobs=1))
        get_hamiltonian(with_h0.path)
    assert len([r for r in caplog.records if "probably" in r.message]) == 2


def test_h0_symlink_of_member_folders_is_not_warned_about(tmp_path, make_synthetic_structure, kpath_file, caplog):
    """link_ensemble_files links hamiltonian0.h5 next to the predictions of any model, also of models trained on H:
    a symlink says nothing about the Hamiltonian, a real file (converted or projected data) does."""
    from hamilflow._constants import DEEPX_HAMILTONIAN0_FILENAME
    from hamilflow.band_structures.band_calculation import get_hamiltonian

    source = make_synthetic_structure(tmp_path / "inputs")
    source.write_hamiltonian(0 * source.H_R, source.path / DEEPX_HAMILTONIAN0_FILENAME)
    member = make_synthetic_structure(tmp_path / "member")
    (member.path / DEEPX_HAMILTONIAN0_FILENAME).symlink_to(source.path / DEEPX_HAMILTONIAN0_FILENAME)

    for folder, n_expected in ((member.path, 0), (source.path, 2)):
        caplog.clear()
        with caplog.at_level("WARNING"):
            compute_band_structure(folder, BandOptions(kpath=kpath_file, solver="full", n_jobs=1))
            get_hamiltonian(folder)
        assert len([r for r in caplog.records if "probably Delta H" in r.message]) == n_expected, folder
