"""
Projection of a structure converted with H0: hamiltonian.h5 = Delta H = H - H0 and hamiltonian0.h5 = H0.

T(k) depends on S only and the k -> R transform is linear, so the projected Delta H plus the projected H0 must be
the projected H, for both reduction modes and through several stages.
"""

import shutil

import h5py
import numpy as np
import pytest
from deepx_dock.CONSTANT import DEEPX_HAMILTONIAN_FILENAME

from hamilflow._constants import DEEPX_HAMILTONIAN0_FILENAME
from hamilflow.projection import ProjectionConfig, run_projection

KGRID = (3, 3, 1)
REMOVE_P = [{"target_elements": ["Mo"], "remove_orbitals": ["p"]}]  # orbitals 1, 2, 3
REMOVE_S = [{"target_elements": ["Mo"], "remove_shells": ["1s"]}]  # orbital 0


def entries(path):
    with h5py.File(path, "r") as f:
        return f["entries"][:]


def layout(path):
    with h5py.File(path, "r") as f:
        return {key: f[key][:] for key in ("atom_pairs", "chunk_boundaries", "chunk_shapes")}


@pytest.fixture
def pair(make_synthetic_structure, tmp_path):
    """The structure as is (full H), and a copy holding Delta H = H - H0 and H0, with a random H0."""
    full = make_synthetic_structure("full")
    h0_R = 3.0 * full.perturbation(seed=11)
    delta = tmp_path / "delta"
    shutil.copytree(full.path, delta)
    full.write_hamiltonian(full.H_R - h0_R, delta / DEEPX_HAMILTONIAN_FILENAME)
    full.write_hamiltonian(h0_R, delta / DEEPX_HAMILTONIAN0_FILENAME)
    return full.path, delta


def project(input_dir, output_dir, plan=REMOVE_P, mode="schur", **kwargs):
    return run_projection(
        ProjectionConfig(input_dir, output_dir, kgrid=KGRID, reduction_mode=mode, n_workers=1, **kwargs), plan
    )


@pytest.mark.parametrize("mode", ["schur", "truncate"])
def test_projected_delta_h_plus_projected_h0_is_the_projected_h(pair, tmp_path, mode):
    full, delta = pair
    ref = project(full, tmp_path / "ref", mode=mode)
    res = project(delta, tmp_path / "out", mode=mode)
    assert res.hamiltonian0_path == tmp_path / "out" / DEEPX_HAMILTONIAN0_FILENAME
    assert res.metadata["has_h0"] is True and ref.metadata["has_h0"] is False
    assert ref.hamiltonian0_path is None and not (tmp_path / "ref" / DEEPX_HAMILTONIAN0_FILENAME).exists()
    h_ref = entries(ref.hamiltonian_path)
    np.testing.assert_allclose(entries(res.hamiltonian_path) + entries(res.hamiltonian0_path), h_ref,
                               atol=1e-12 * np.abs(h_ref).max())
    # H0 really is a separate, non-trivial part
    assert np.abs(entries(res.hamiltonian0_path)).max() > 0.1 * np.abs(h_ref).max()
    for key, value in layout(res.hamiltonian_path).items():
        np.testing.assert_array_equal(layout(res.hamiltonian0_path)[key], value)


@pytest.mark.parametrize("modes", [("schur", "truncate"), ("truncate", "schur"), ("schur", "schur")])
def test_two_stages_keep_the_sum(pair, tmp_path, modes):
    full, delta = pair
    first_mode, second_mode = modes
    ref1 = project(full, tmp_path / "ref1", mode=first_mode)
    ref = project(ref1.output_dir, tmp_path / "ref2", plan=REMOVE_S, mode=second_mode)
    first = project(delta, tmp_path / "out1", mode=first_mode)
    res = project(first.output_dir, tmp_path / "out2", plan=REMOVE_S, mode=second_mode)
    h_ref = entries(ref.hamiltonian_path)
    np.testing.assert_allclose(entries(res.hamiltonian_path) + entries(res.hamiltonian0_path), h_ref,
                               atol=1e-12 * np.abs(h_ref).max())


def test_several_hamiltonians_with_several_workers_match_one_worker(pair):
    """Workers fold their k-chunks into shared accumulators under per-R locks, for every matrix."""
    from hamilflow.projection.io import build_reduced_output_layout
    from hamilflow.projection.kspace import build_uniform_kmesh, stream_project_matrices_to_real_space
    from hamilflow.sparse_hamiltonian import SparseHamiltonianObj
    from hamilflow.sparse_hamiltonian.matrix_obj import SparseAOMatrixObj

    _, delta = pair
    obj = SparseHamiltonianObj(delta)
    h0 = SparseAOMatrixObj(delta, matrix_file_path=delta / DEEPX_HAMILTONIAN0_FILENAME, layout_from=obj)
    rm = [1, 2, 3]
    keep = [i for i in range(obj._mat_dim) if i not in rm]
    layout = build_reduced_output_layout(obj.Rijk_list, obj.atom_pairs, obj.atom_num_orbits_cumsum, keep)
    ks = build_uniform_kmesh(KGRID)
    runs = [
        stream_project_matrices_to_real_space(obj._s_obj, [obj, h0], ks, rm, "schur", obj.Rijk_list,
                                              layout.target_flat, layout.r_bounds, n_workers=n, k_chunk_size=c)
        for n, c in ((1, None), (4, 1), (3, 2))
    ]
    (h_ref, h0_ref), s_ref = runs[0]
    assert np.abs(h0_ref).max() > 0.1
    for (h, h0_acc), s in runs[1:]:
        np.testing.assert_allclose(h, h_ref, atol=1e-12)
        np.testing.assert_allclose(h0_acc, h0_ref, atol=1e-12)
        np.testing.assert_allclose(s, s_ref, atol=1e-12)
    # no Hamiltonian at all: the overlap alone
    hs, s_only = stream_project_matrices_to_real_space(obj._s_obj, [], ks, rm, "schur", obj.Rijk_list,
                                                       layout.target_flat, layout.r_bounds, n_workers=2)
    assert hs == []
    np.testing.assert_allclose(s_only, s_ref, atol=1e-12)


def test_h0_shares_the_destination_arrays_also_in_overlap_only_mode(pair, monkeypatch):
    """H0 reuses the layout of Delta H, or of S when Delta H is not loaded, instead of building its own."""
    from hamilflow.projection import core
    from hamilflow.sparse_hamiltonian.matrix_obj import SparseAOMatrixObj

    _, delta = pair
    built = []
    original = SparseAOMatrixObj._build_scatter_arrays

    def counting(self, *args, **kwargs):
        built.append(self.matrix_path.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SparseAOMatrixObj, "_build_scatter_arrays", counting)
    for overlap_only in (False, True):
        built.clear()
        core.run_projection(ProjectionConfig(delta, delta.parent / f"out_{overlap_only}", kgrid=KGRID, n_workers=1,
                                             overlap_only=overlap_only, write_dummy_hamiltonian=True), REMOVE_P)
        # one set of destination arrays for S, Delta H (when loaded) and H0
        assert len(built) == 1, (overlap_only, built)


def test_h0_is_projected_also_with_overlap_only(pair, tmp_path):
    _, delta = pair
    both = project(delta, tmp_path / "both")
    only = project(delta, tmp_path / "only", overlap_only=True, write_dummy_hamiltonian=True)
    np.testing.assert_allclose(entries(only.hamiltonian0_path), entries(both.hamiltonian0_path), atol=1e-12)
    assert not entries(only.hamiltonian_path).any()
    # overlap-only stages chain, carrying H0 along
    second = project(only.output_dir, tmp_path / "second", plan=REMOVE_S, mode="truncate", overlap_only=True)
    ref = project(both.output_dir, tmp_path / "ref", plan=REMOVE_S, mode="truncate")
    np.testing.assert_allclose(entries(second.hamiltonian0_path), entries(ref.hamiltonian0_path), atol=1e-12)


def test_project_h0_false_skips_h0_and_removes_a_stale_one(pair, tmp_path):
    _, delta = pair
    project(delta, tmp_path / "out")
    assert (tmp_path / "out" / DEEPX_HAMILTONIAN0_FILENAME).exists()
    res = project(delta, tmp_path / "out", project_h0=False)
    assert res.hamiltonian0_path is None and res.metadata["has_h0"] is False
    assert not (tmp_path / "out" / DEEPX_HAMILTONIAN0_FILENAME).exists()


def test_h0_with_another_block_layout_is_rejected(make_synthetic_structure, tmp_path):
    structure = make_synthetic_structure("a")
    other = make_synthetic_structure("b", seed=3)  # other random atom pairs and block order
    shutil.copy(other.path / DEEPX_HAMILTONIAN_FILENAME, structure.path / DEEPX_HAMILTONIAN0_FILENAME)
    with pytest.raises(ValueError, match="block layout"):
        project(structure.path, tmp_path / "out")
