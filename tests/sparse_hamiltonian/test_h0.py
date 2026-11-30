"""SparseHamiltonianObj(h0_file_path=...): a Delta H file plus its H0 file is the Hamiltonian H."""

import shutil

import numpy as np
import pytest
from deepx_dock.CONSTANT import DEEPX_HAMILTONIAN_FILENAME

from hamilflow._constants import DEEPX_HAMILTONIAN0_FILENAME
from hamilflow.sparse_hamiltonian import SparseHamiltonianObj

KPOINTS = [(0.0, 0.0, 0.0), (0.13, 0.37, 0.0), (0.21, -0.44, 0.3)]


@pytest.fixture
def delta_dir(synthetic_structure, tmp_path):
    """A copy of the structure holding Delta H = H - H0 and H0 (random, Hermitian, the layout of H)."""
    h0_R = 2.0 * synthetic_structure.perturbation(seed=5)
    folder = tmp_path / "delta"
    shutil.copytree(synthetic_structure.path, folder)
    synthetic_structure.write_hamiltonian(synthetic_structure.H_R - h0_R, folder / DEEPX_HAMILTONIAN_FILENAME)
    synthetic_structure.write_hamiltonian(h0_R, folder / DEEPX_HAMILTONIAN0_FILENAME)
    return folder


@pytest.mark.parametrize("k", KPOINTS)
def test_delta_h_plus_h0_is_h(synthetic_structure, delta_dir, k):
    obj = SparseHamiltonianObj(delta_dir, h0_file_path=delta_dir / DEEPX_HAMILTONIAN0_FILENAME)
    S_ref, H_ref = synthetic_structure.Sk_and_Hk(k)
    S, H = obj.Sk_and_Hk(k)
    np.testing.assert_allclose(H, H_ref, atol=1e-12 * np.abs(H_ref).max())
    np.testing.assert_allclose(S, S_ref, atol=1e-12)
    assert obj.h0_file_path == delta_dir / DEEPX_HAMILTONIAN0_FILENAME


def test_without_h0_the_file_is_read_as_is(synthetic_structure, delta_dir):
    obj = SparseHamiltonianObj(delta_dir)
    H_ref = synthetic_structure.Sk_and_Hk(KPOINTS[1])[1]
    assert np.abs(obj.Sk_and_Hk(KPOINTS[1])[1] - H_ref).max() > 1e-3
    assert obj.h0_file_path is None


def test_h0_does_not_leak_into_an_object_sharing_the_layout(synthetic_structure, delta_dir):
    """Members share block layouts (share_from); H0 added to one must not change the other."""
    with_h0 = SparseHamiltonianObj(delta_dir, h0_file_path=delta_dir / DEEPX_HAMILTONIAN0_FILENAME)
    plain = SparseHamiltonianObj(delta_dir, share_from=with_h0)
    assert plain._entry_row is with_h0._entry_row  # the layout really is shared
    again = SparseHamiltonianObj(delta_dir)
    np.testing.assert_array_equal(plain.Sk_and_Hk(KPOINTS[2])[1], again.Sk_and_Hk(KPOINTS[2])[1])


def test_h0_with_another_block_layout_is_rejected(make_synthetic_structure):
    structure = make_synthetic_structure("a")
    other = make_synthetic_structure("b", seed=3)
    with pytest.raises(ValueError, match="block layout"):
        SparseHamiltonianObj(structure.path, h0_file_path=other.path / DEEPX_HAMILTONIAN_FILENAME)


def test_h0_needs_the_hamiltonian_values(delta_dir):
    with pytest.raises(ValueError, match="load_hamiltonian"):
        SparseHamiltonianObj(delta_dir, load_hamiltonian=False, h0_file_path=delta_dir / DEEPX_HAMILTONIAN0_FILENAME)


def test_spinless_overlap_shares_the_hamiltonians_destination_arrays(synthetic_structure):
    """Spinless, S and H have the same destination arrays (one set is built); spinful, S is expanded to
    block_diag(S, S), so it has its own."""
    obj = SparseHamiltonianObj(synthetic_structure.path)
    assert obj.same_blocks(obj._s_obj) is not synthetic_structure.spinful
    assert (obj._s_obj._entry_row is obj._entry_row) is not synthetic_structure.spinful
    S_ref, H_ref = synthetic_structure.Sk_and_Hk(KPOINTS[2])
    S, H = obj.Sk_and_Hk(KPOINTS[2])
    np.testing.assert_allclose(S, S_ref, atol=1e-12)
    np.testing.assert_allclose(H, H_ref, atol=1e-12 * np.abs(H_ref).max())
