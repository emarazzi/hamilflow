"""
H0 handling of the AIMS -> DeepH conversion job (``convert_aims_to_deeph_structure``).

deepx_dock's translator is replaced by a recorder that writes small DeepH files, so these tests check which
H0 options the job passes for each set of raw FHI-aims files, and what it does with the converted files.
The real translator runs in ``test_aims_pipeline.py``.
"""

import gzip

import h5py
import numpy as np
import pytest
from deepx_dock.CONSTANT import DEEPX_HAMILTONIAN_FILENAME, DEEPX_OVERLAP_FILENAME
from deepx_dock.convert.fhi_aims import aims_to_deeph

from hamilflow._constants import DEEPX_HAMILTONIAN0_FILENAME
from hamilflow.dft_workflows import jobs

NAME = "cell"
H_VALUES = np.array([1.0, -2.0, 3.0, 4.0])
H0_VALUES = np.array([0.5, 0.25, -1.0, 2.0])


def test_hamiltonian0_filename_is_deepx_docks():
    assert DEEPX_HAMILTONIAN0_FILENAME == aims_to_deeph.DEEPX_HAMILTONIAN0_FILENAME


def _write_h5(path, entries):
    with h5py.File(path, "w") as f:
        f["atom_pairs"] = np.array([[0, 0, 0, 0, 0]], dtype=np.int32)
        f["chunk_boundaries"] = np.array([0, len(entries)], dtype=np.int32)
        f["chunk_shapes"] = np.array([[2, 2]], dtype=np.int32)
        f["entries"] = entries


def _entries(path):
    with h5py.File(path, "r") as f:
        return f["entries"][:]


@pytest.fixture
def translator(monkeypatch):
    """Records the options of every call and writes S, H (minus H0 with minus_H0) and H0 (with export_H0)."""
    calls = []

    def fake(dir_name, aims_path, deeph_path, export_H=True, export_H0=False, export_rho=False, export_r=False,
             minus_H0=False):
        calls.append({"export_H": export_H, "export_H0": export_H0, "minus_H0": minus_H0,
                      "files": sorted(p.name for p in (aims_path / dir_name).iterdir())})
        out = deeph_path / dir_name
        out.mkdir(parents=True, exist_ok=True)
        _write_h5(out / DEEPX_OVERLAP_FILENAME, np.ones(4))
        _write_h5(out / DEEPX_HAMILTONIAN_FILENAME, H_VALUES - H0_VALUES if minus_H0 else H_VALUES)
        if export_H0:
            _write_h5(out / DEEPX_HAMILTONIAN0_FILENAME, H0_VALUES)
        return 0

    monkeypatch.setattr(jobs.PeriodicAimsDataTranslator, "transfer_one_aims_to_deeph", staticmethod(fake))
    return calls


def make_run(tmp_path, files, gz=()):
    """A collected run folder with empty raw files: `files` plain, `gz` gzipped."""
    run = tmp_path / "runs" / NAME
    run.mkdir(parents=True)
    for name in files:
        (run / name).write_text("x\n")
    for name in gz:
        with gzip.open(run / f"{name}.gz", "wt") as f:
            f.write("x\n")
    return run.parent


def convert(tmp_path, input_root, **kwargs):
    return jobs.convert_aims_to_deeph_structure.original(NAME, input_root, tmp_path / "deeph", **kwargs)


def test_a_run_without_h0_is_converted_as_before(tmp_path, translator):
    out = convert(tmp_path, make_run(tmp_path, ["rs_overlap.out", "rs_hamiltonian.out"]))
    assert translator[0]["export_H0"] is False and translator[0]["minus_H0"] is False
    assert out["has_h0"] is False
    assert not (tmp_path / "deeph" / NAME / DEEPX_HAMILTONIAN0_FILENAME).exists()


@pytest.mark.parametrize(
    "files",
    [
        ["rs_hamiltonian.out", "rs_hamiltonian0.out"],
        ["rs_hamiltonian_up.out", "rs_hamiltonian_dn.out", "rs_hamiltonian0_up.out", "rs_hamiltonian0_dn.out"],
    ],
    ids=["plain", "plain-spin"],
)
def test_a_run_with_h_and_h0_gives_delta_h_and_h0(tmp_path, translator, files):
    out = convert(tmp_path, make_run(tmp_path, ["rs_overlap.out", *files]))
    assert translator[0]["export_H"] is True
    assert translator[0]["export_H0"] is True and translator[0]["minus_H0"] is True
    assert out["has_h0"] is True
    folder = tmp_path / "deeph" / NAME
    np.testing.assert_array_equal(_entries(folder / DEEPX_HAMILTONIAN_FILENAME), H_VALUES - H0_VALUES)
    np.testing.assert_array_equal(_entries(folder / DEEPX_HAMILTONIAN0_FILENAME), H0_VALUES)


@pytest.mark.parametrize(
    "files",
    [
        ["rs_overlap.h5", "rs_hamiltonian.h5", "rs_hamiltonian0.h5"],
        ["rs_overlap.h5", "rs_hamiltonian_up.h5", "rs_hamiltonian_down.h5", "rs_hamiltonian0_up.h5",
         "rs_hamiltonian0_down.h5"],
    ],
    ids=["hdf5", "hdf5-spin"],
)
def test_hdf5_h0_is_rejected_before_deepx_dock_runs(tmp_path, translator, files):
    """deepx-dock 0.9.12 reads the HDF5 H0 with its plain-text reader (UnicodeDecodeError)."""
    with pytest.raises(ValueError, match="deepx-dock 0.9.12") as error:
        convert(tmp_path, make_run(tmp_path, files))
    assert "output_rs_matrices plain" in str(error.value) and "h0='off'" in str(error.value)
    assert translator == []


def test_hdf5_h0_run_converts_with_h0_off(tmp_path, translator):
    out = convert(tmp_path, make_run(tmp_path, ["rs_overlap.h5", "rs_hamiltonian.h5", "rs_hamiltonian0.h5"]),
                  h0="off")
    assert translator[0]["export_H0"] is False and out["has_h0"] is False


def test_hdf5_h0_reader_of_deepx_dock_is_still_broken(tmp_path):
    """Remove the HDF5 error of the conversion (H0_HDF5_UNSUPPORTED) once this fails, i.e. once deepx-dock
    reads the HDF5 H0 file with its HDF5 reader."""
    path = tmp_path / "rs_hamiltonian0.h5"
    with h5py.File(path, "w") as f:
        f["sparse_matrix"] = np.arange(4.0)
    with pytest.raises((UnicodeDecodeError, ValueError)):
        aims_to_deeph._read_ham0_hdf5(tmp_path, 4, spinful=False)


def test_stored_jobs_passing_minus_h0_false_still_run(tmp_path, translator):
    out = convert(tmp_path, make_run(tmp_path, ["rs_overlap.out", "rs_hamiltonian.out", "rs_hamiltonian0.out"]),
                  minus_H0=False)
    assert out["has_h0"] is True


def test_minus_h0_true_is_rejected_with_its_replacement(tmp_path, translator):
    with pytest.raises(ValueError, match="h0='auto'"):
        convert(tmp_path, make_run(tmp_path, ["rs_overlap.out", "rs_hamiltonian.out"]), minus_H0=True)
    assert translator == []


def test_gzipped_raw_files_are_restored_and_detected(tmp_path, translator):
    """After a first conversion the raw rs_* files are gzipped (_compress_raw): a second one must still work."""
    out = convert(tmp_path, make_run(tmp_path, ["control.in"], gz=["rs_overlap.out", "rs_hamiltonian.out",
                                                                   "rs_hamiltonian0.out"]))
    assert {"rs_overlap.out", "rs_hamiltonian.out", "rs_hamiltonian0.out"} <= set(translator[0]["files"])
    assert out["has_h0"] is True
    run = tmp_path / "runs" / NAME
    # compressed again after the conversion, no plain copy left
    assert (run / "rs_hamiltonian0.out.gz").exists() and not (run / "rs_hamiltonian0.out").exists()


def test_h0_without_h_is_an_error(tmp_path, translator):
    with pytest.raises(ValueError, match="no converged Hamiltonian"):
        convert(tmp_path, make_run(tmp_path, ["rs_overlap.out", "rs_hamiltonian0.out"]))
    assert translator == []


def test_h0_off_ignores_h0_and_removes_a_stale_hamiltonian0(tmp_path, translator):
    input_root = make_run(tmp_path, ["rs_overlap.out", "rs_hamiltonian.out", "rs_hamiltonian0.out"])
    convert(tmp_path, input_root)
    out = convert(tmp_path, input_root, h0="off")
    assert translator[1]["export_H0"] is False and translator[1]["minus_H0"] is False
    assert out["has_h0"] is False
    folder = tmp_path / "deeph" / NAME
    assert not (folder / DEEPX_HAMILTONIAN0_FILENAME).exists()
    np.testing.assert_array_equal(_entries(folder / DEEPX_HAMILTONIAN_FILENAME), H_VALUES)


def test_keep_h0_keeps_the_overlap_only_hamiltonian_as_h0(tmp_path, translator):
    out = convert(tmp_path, make_run(tmp_path, ["rs_overlap.out", "rs_hamiltonian.out"]),
                  dummy_hamiltonian=True, keep_h0=True)
    assert out["has_h0"] is True
    folder = tmp_path / "deeph" / NAME
    np.testing.assert_array_equal(_entries(folder / DEEPX_HAMILTONIAN0_FILENAME), H_VALUES)
    zero = _entries(folder / DEEPX_HAMILTONIAN_FILENAME)
    assert zero.shape == H_VALUES.shape and not zero.any()
    with h5py.File(folder / DEEPX_HAMILTONIAN_FILENAME, "r") as f, h5py.File(folder / DEEPX_HAMILTONIAN0_FILENAME) as g:
        for key in ("atom_pairs", "chunk_boundaries", "chunk_shapes"):
            np.testing.assert_array_equal(f[key][:], g[key][:])


def test_dummy_without_keep_h0_only_zeroes_the_hamiltonian(tmp_path, translator):
    out = convert(tmp_path, make_run(tmp_path, ["rs_overlap.out", "rs_hamiltonian.out"]), dummy_hamiltonian=True)
    assert out["has_h0"] is False
    assert not _entries(tmp_path / "deeph" / NAME / DEEPX_HAMILTONIAN_FILENAME).any()


@pytest.mark.parametrize("kwargs", [{"keep_h0": True}, {"h0": "always"}])
def test_invalid_h0_options_are_rejected(tmp_path, translator, kwargs):
    with pytest.raises(ValueError):
        convert(tmp_path, make_run(tmp_path, ["rs_overlap.out", "rs_hamiltonian.out"]), **kwargs)


def _ovl_only_flow_jobs(tmp_path, **flow_kwargs):
    from hamilflow.dft_workflows import ConvertAimsToDeephConfig, GenerateOvlOnlyAimsToProjectedDeephData
    from hamilflow.dft_workflows.flows_base import ProjectDeephInputsConfig

    run_dir = tmp_path / "old_run"
    run_dir.mkdir(exist_ok=True)
    flow = GenerateOvlOnlyAimsToProjectedDeephData(
        projection_config=ProjectDeephInputsConfig(output_root=tmp_path / "proj", removal_plan={"rules": []},
                                                   overlap_only=True, write_dummy_hamiltonian=True,
                                                   project_h0=False),
        source_run_dirs=[run_dir],
        aims_maker=None,  # collect-only: the runs exist
        collected_runs_root=tmp_path / "collected",
        aims_to_deeph_config=ConvertAimsToDeephConfig(output_dir=tmp_path / "deeph"),
        **flow_kwargs,
    )
    return {job.name.split("_")[0]: job for job, _ in flow.make().iterflow()}


@pytest.mark.parametrize("keep_h0", [True, False])
def test_overlap_only_flow_keep_h0_is_the_one_control_passed_to_the_conversion_job(tmp_path, keep_h0):
    kwargs = _ovl_only_flow_jobs(tmp_path, keep_h0=keep_h0)["convert"].function_kwargs
    assert kwargs["dummy_hamiltonian"] is True and kwargs["keep_h0"] is keep_h0 and kwargs["h0"] == "auto"


def test_overlap_only_flow_keeps_h0_by_default_and_passes_project_h0(tmp_path):
    jobs_by_kind = _ovl_only_flow_jobs(tmp_path)
    assert jobs_by_kind["convert"].function_kwargs["keep_h0"] is True
    assert jobs_by_kind["projection"].function_kwargs["project_h0"] is False


def test_conversion_config_validates_h0_and_has_no_public_keep_h0(tmp_path):
    from hamilflow.dft_workflows import ConvertAimsToDeephConfig

    with pytest.raises(ValueError, match="h0 must be"):
        ConvertAimsToDeephConfig(output_dir=tmp_path, h0="always")
    with pytest.raises(TypeError):
        ConvertAimsToDeephConfig(output_dir=tmp_path, keep_h0=True)


@pytest.mark.parametrize("output_rs_matrices", ["hdf5", "HDF5"])
def test_flow_with_hdf5_and_h0_fails_before_any_aims_run(tmp_path, output_rs_matrices):
    from hamilflow.dft_workflows import GenerateAimsDFTData

    (tmp_path / "POSCAR").write_text("x\n")
    with pytest.raises(ValueError, match="deepx-dock 0.9.12"):
        GenerateAimsDFTData(structures_path=tmp_path / "POSCAR",
                            aims_kwargs={"output_rs_matrices": output_rs_matrices, "output_rs_matrices_h0": ""})
    # plain with H0, and HDF5 without it, are fine
    GenerateAimsDFTData(structures_path=tmp_path / "POSCAR", aims_kwargs={"output_rs_matrices_h0": ""})
    GenerateAimsDFTData(structures_path=tmp_path / "POSCAR", aims_kwargs={"output_rs_matrices": "hdf5"})
