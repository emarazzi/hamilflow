from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import threadpoolctl
from deepx_dock.CONSTANT import DEEPX_OVERLAP_FILENAME
from scipy.sparse.linalg import eigsh

from ..cpus import available_cpu_count
from .eigensolver import eigh_generalized, eigh_generalized_sparse
from .ill_conditioned import (
    _tracking_linalg_failures,
    _warn_linalg_failures,
    eig_with_orbital_mask,
)
from .matrix_obj import SparseAOMatrixObj


class SparseHamiltonianObj(SparseAOMatrixObj):
    """
    Memory-efficient counterpart to ``deepx_dock``'s ``HamiltonianObj``.

    Drop-in for the subset of the ``HamiltonianObj`` API hamilflow actually
    uses: metadata attributes (``elements``, ``elements_orbital_map``,
    ``lattice``, ``frac_coords``, ``occupation``, ``spinful``,
    ``info_dir_path``, ``Rijk_list``, ``atom_pairs``, ``atom_num_orbits_cumsum``),
    plus ``Sk_and_Hk(ks)`` and ``diag(ks, ...)``. Never materializes a dense
    real-space ``HR``/``SR`` array — see ``SparseAOMatrixObj`` for why.

    ``self`` acts as the Hamiltonian's own sparse block set (mirroring how
    ``HamiltonianObj`` extends ``AOMatrixObj`` by construction with
    ``matrix_type="hamiltonian"``); the overlap's sparse block set is held
    separately as ``self._s_obj``.
    """

    def __init__(
        self,
        data_path,
        H_file_path=None,
        load_hamiltonian: bool = True,
        share_from: SparseHamiltonianObj | None = None,
        h0_file_path=None,
    ):
        """
        ``load_hamiltonian=False`` skips reading the Hamiltonian's (large)
        matrix values -- only its structure (``Rijk_list``/``atom_pairs``,
        needed to cross-validate against the overlap and required by
        downstream metadata/output code) is read. Use this for
        overlap-only workflows, where the Hamiltonian's values are never
        touched. ``Sk_and_Hk``/``diag`` are unavailable in that case (use
        ``get_Sk`` instead, which never needs the Hamiltonian at all).

        ``share_from``: an already loaded Hamiltonian of the same structure (e.g.
        another ensemble member, or the ensemble average). Its block layout is
        reused if it matches (see ``SparseAOMatrixObj``), and its overlap object
        is reused as is if ``overlap.h5`` resolves to the same file (members'
        overlaps are links to the same inference input); otherwise the overlap
        is loaded, again reusing the layout if it matches. Without
        ``share_from``, a spinless overlap reuses this Hamiltonian's layout.

        ``h0_file_path``: a ``hamiltonian0.h5`` (H0) to add to the loaded
        Hamiltonian, for a ``hamiltonian.h5`` that holds Delta H = H - H0 (a
        model trained on Delta H, or data converted with H0): the object then
        represents H = Delta H + H0. It must have the Hamiltonian's block layout
        (``SparseAOMatrixObj.add_matrix_file``). Never added implicitly: whether
        a Hamiltonian is Delta H is known to the caller, not to the folder.
        """
        if h0_file_path is not None and not load_hamiltonian:
            raise ValueError("h0_file_path needs the Hamiltonian's values (load_hamiltonian=True).")
        super().__init__(data_path, H_file_path, matrix_type="hamiltonian", load_matrix=load_hamiltonian,
                         layout_from=share_from)
        self.h0_file_path = None if h0_file_path is None else Path(h0_file_path)
        if self.h0_file_path is not None:
            self.add_matrix_file(self.h0_file_path)
        s_path = Path(data_path) / DEEPX_OVERLAP_FILENAME
        if share_from is not None and s_path.resolve() == Path(share_from._s_obj.matrix_path).resolve():
            s_obj = share_from._s_obj
        else:
            # Spinless, the overlap's destination arrays are the Hamiltonian's (``same_blocks``):
            # share them rather than build a second set.
            s_obj = SparseAOMatrixObj(data_path, matrix_type="overlap",
                                      layout_from=self if share_from is None else share_from._s_obj)
        self.assert_compatible(s_obj)
        self._s_obj = s_obj

    @property
    def HR(self):
        raise AttributeError(
            "SparseHamiltonianObj never materializes a dense real-space Hamiltonian "
            "(that's the point of this class). Use Sk_and_Hk(ks) or diag(ks) instead."
        )

    @property
    def SR(self):
        raise AttributeError(
            "SparseHamiltonianObj never materializes a dense real-space overlap matrix "
            "(that's the point of this class). Use Sk_and_Hk(ks) or diag(ks) instead."
        )

    def Sk_and_Hk(self, k):
        """
        Get overlap and Hamiltonian matrices at given k-point(s).

        Same contract as ``HamiltonianObj.Sk_and_Hk``: shape (3,) in / (Nb, Nb)
        out for a single k-point, (Nk, 3) in / (Nk, Nb, Nb) out for several.
        Callers should pass small batches — this still builds one dense
        (Nb, Nb) array per requested k-point, so requesting the whole k-mesh
        at once reproduces the same OOM this class exists to avoid.
        """
        k = np.asarray(k, dtype=np.float64)
        if k.ndim == 1:
            ks = k[None, :]
            squeeze = True
        else:
            ks = k
            squeeze = False

        Hk = np.stack([self._dense_k(kk) for kk in ks], axis=0)
        Sk = np.stack([self._s_obj._dense_k(kk) for kk in ks], axis=0)

        if squeeze:
            return Sk[0], Hk[0]
        return Sk, Hk

    def get_Sk(self, k):
        """
        Overlap matrix only, at given k-point(s) -- same shape contract as
        ``Sk_and_Hk`` but never touches the Hamiltonian's sparse blocks.
        For overlap-only workflows, calling ``Sk_and_Hk`` would build and
        immediately discard a dense Hk for every k-point for nothing.
        """
        k = np.asarray(k, dtype=np.float64)
        if k.ndim == 1:
            return self._s_obj._dense_k(k)
        return np.stack([self._s_obj._dense_k(kk) for kk in k], axis=0)

    def get_all_Sk(self, ks, n_jobs: int = -1, parallel_k: bool = True) -> list[np.ndarray]:
        """
        Overlap matrices for every k-point, gathered up front.

        Ported from ``HamiltonianObj.get_all_Sk`` with the same signature --
        needed by the orbital-removal ill-conditioning method, which requires
        every ``Sk`` before diagonalizing any k-point. Each ``Sk`` is still
        built on demand from the sparse blocks (``self._s_obj._dense_k``),
        one k-point at a time, so this never materializes a dense ``SR``.
        """
        if n_jobs < 0:
            n_jobs = available_cpu_count()

        n_blas_threads = 1 if parallel_k else n_jobs
        n_workers = n_jobs if parallel_k else 1
        with threadpoolctl.threadpool_limits(limits=n_blas_threads, user_api="blas"):
            if n_workers <= 1:
                return [self._s_obj._dense_k(k) for k in ks]
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                return list(ex.map(self._s_obj._dense_k, ks))

    def diag(
        self,
        ks,
        n_jobs: int = -1,
        parallel_k: bool = True,
        sparse_calc: bool = False,
        bands_only: bool = True,
        ill_handler=None,
        kept_orbitals: list[int] | None = None,
        sparse_assembly: bool = False,
        **kwargs,
    ):
        """
        Diagonalize the Hamiltonian at specified k-points.

        Ported from ``HamiltonianObj.diag`` with the same signature and
        semantics; the two differences are: (1) each k-point's dense Hk/Sk
        comes from the sparse blocks (``self._dense_k`` / ``self._s_obj._dense_k``)
        instead of a pre-materialized dense HR/SR, and (2) parallelism uses
        ``concurrent.futures.ThreadPoolExecutor`` directly (matching
        ``hamilflow.projection.kspace``) instead of ``deepx_dock.parallel.parallel_map``,
        to avoid depending on deepx_dock internals beyond ``AOMatrixObj``.
        ``process_k`` runs one k-point at a time, so this is safe regardless
        of how many k-points are requested.

        With ``sparse_calc=True`` (and no ``ill_handler``/``kept_orbitals``,
        which need dense matrices), Hk/Sk are built as scipy sparse matrices
        (``_sparse_k``) and handed to ``eigsh`` directly, so no dense
        (Nb, Nb) array is ever allocated -- with ``sigma`` in ``kwargs`` the
        shift-invert factorization is a sparse LU of ``Hk - sigma*Sk``.

        With ``bands_only=False`` it returns ``(vals, vecs)``, ``vals[j, k]`` the j-th eigenvalue
        at k-point k and ``vecs[:, j, k]`` its eigenvector. With ``ill_handler``/``kept_orbitals``
        the slots without an eigenpair (projected-out combinations or removed orbitals) hold
        ``fill_value`` in ``vals`` (sorted after the real eigenvalues, as the default 1e4 is) and a
        zero vector in ``vecs``.

        With ``sparse_assembly=True`` (full diagonalization, i.e. ``sparse_calc=False``, and no
        ``ill_handler``/``kept_orbitals``) Hk/Sk are built as scipy sparse matrices and solved with
        ``eigh_generalized_sparse``: on a GPU they are densified on the device only, so the host
        never holds a dense (Nb, Nb) array; on the CPU this is the same as the default path.
        """
        if sparse_assembly and (sparse_calc or ill_handler is not None or kept_orbitals is not None):
            raise ValueError("sparse_assembly=True is for the full diagonalization only: it cannot be combined "
                             "with sparse_calc, ill_handler or kept_orbitals.")
        if n_jobs < 0:
            n_jobs = available_cpu_count()
        if not hasattr(ks, "__len__"):  # e.g. a generator: counted below for the worker count
            ks = list(ks)

        def process_k(k):
            if sparse_assembly:
                Sk = self._s_obj._sparse_k(k)
                Hk = self._sparse_k(k)
                return eigh_generalized_sparse(Hk, Sk, eigvals_only=bands_only)
            if sparse_calc and ill_handler is None and kept_orbitals is None:
                Sk = self._s_obj._sparse_k(k).tocsc()
                Hk = self._sparse_k(k).tocsc()
            else:
                Sk = self._s_obj._dense_k(k)
                Hk = self._dense_k(k)

            if ill_handler is not None:
                return ill_handler.process_k(Hk, Sk, return_vecs=not bands_only)

            if kept_orbitals is not None:
                vals, vecs = eig_with_orbital_mask(Hk, Sk, kept_orbitals, return_vecs=not bands_only)
                return vals if bands_only else (vals, vecs)

            if sparse_calc:
                if bands_only:
                    vals = eigsh(Hk, M=Sk, return_eigenvectors=False, **kwargs)
                    return np.sort(vals)
                else:
                    vals, vecs = eigsh(Hk, M=Sk, **kwargs)
                    idx = np.argsort(vals)
                    return vals[idx], vecs[:, idx]
            else:
                if bands_only:
                    return eigh_generalized(Hk, Sk, eigvals_only=True)
                else:
                    return eigh_generalized(Hk, Sk)

        if parallel_k:
            # Don't assume n_jobs k-points will actually run concurrently --
            # with fewer k-points than n_jobs (e.g. a single k-point), pinning
            # BLAS to 1 thread would leave the rest of the machine idle. Split
            # the budget instead: enough workers for the k-points we have,
            # and whatever's left over goes to each worker's BLAS calls.
            n_workers = max(1, min(n_jobs, len(ks)))
            n_blas_threads = max(1, n_jobs // n_workers)
        else:
            n_workers = 1
            n_blas_threads = n_jobs
        # one warning for all the k-points whose ill-conditioning treatment hit a LinAlgError
        failed = {}
        process_ik = _tracking_linalg_failures(process_k, failed)
        with threadpoolctl.threadpool_limits(limits=n_blas_threads, user_api="blas"):
            if n_workers <= 1:
                results = [process_ik(i_k, k) for i_k, k in enumerate(ks)]
            else:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    results = list(ex.map(process_ik, itertools.count(), ks))
        _warn_linalg_failures(failed, len(results))

        if bands_only:
            return np.stack(results, axis=1)
        else:
            eigvals = np.stack([r[0] for r in results], axis=1)
            # ill_handler/kept_orbitals k-points can have fewer eigenvectors than eigenvalues: the
            # fill_value slots (sorted last) get zero columns, so vecs[:, j, k] pairs with vals[j, k]
            eigvecs = np.stack([v if v.shape[1] == len(e) else
                                np.hstack([v, np.zeros((len(v), len(e) - v.shape[1]), dtype=v.dtype)])
                                for e, v in results], axis=2)
            return eigvals, eigvecs
