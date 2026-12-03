"""The graph job of the supervisor (built once before round 1's members), and the compatibility of the jobs
with what an earlier hamilflow stored in a jobflow-remote DB."""

import contextlib
import inspect
import json
import os
import signal
import sys
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hamilflow.training.dataset_split import write_kfold_splits
from hamilflow.training.supervisor import SupervisorConfig
from hamilflow.training.supervisor import graph as g

jobflow = pytest.importorskip("jobflow")
from hamilflow.training.supervisor import jobs

FAKE = Path(__file__).with_name("fake_deeph_train.py")
NAMES = [f"family{f}-{v:03d}" for f in range(2) for v in range(2)]
STAGES = [float(v) for v in np.repeat(np.array([1.0, 0.5, 0.499, 0.4985, 0.4984]) * 1e-3, 5)]
STAGE_SCALES = [float(v) for v in np.repeat(0.5 ** np.arange(5), 5)]
WORKERS = {"train_worker": "gpu", "supervise_worker": "login"}


def make_inputs(root, names=NAMES, depth=0):
    """``root/dft/<name>/{POSCAR, info.json, overlap.h5, hamiltonian.h5}`` (``depth`` extra folder levels)."""
    for name in names:
        folder = root / "dft" / Path(*["group"] * depth) / name
        folder.mkdir(parents=True)
        for f in ("POSCAR", "info.json", "overlap.h5", "hamiltonian.h5"):
            (folder / f).write_text(f"{name} {f}")
    return root


def overrides(inputs, **graph):
    return {"data": {"inputs_dir": str(inputs), "outputs_dir": "./outputs",
                     "graph": {"dataset_name": "set1", "graph_type": "HS", "storage_type": "memory", **graph}},
            "system": {"float_type": "tf32"},
            "process": {"train": {"scheduler": {"min_learning_rate_scale": 1e-7, "patience": 120, "cooldown": 50}}}}


def fake_cfg(tmp_path, spec=None, **kwargs):
    spec_path = tmp_path / "graph_spec.json"
    spec_path.write_text(json.dumps({"pidfile": str(tmp_path / "pid_{}"), **(spec or {})}))
    return SupervisorConfig(**{"train_command": [sys.executable, str(FAKE), "{toml}", str(spec_path)],
                               "poll_s": 0.05, "stop_grace": 0.5, "kill_grace": 0.3, "checkpoint_settle_s": 0.05,
                               **kwargs})


def builds(path) -> int:
    count = Path(f"{path}.builds")
    return int(count.read_text()) if count.exists() else 0


def published_by(path) -> str:
    """The token of the build whose ``.pt`` is published, checked against its manifest: the fake writes its
    private build folder (``.build-<token>``) into the graph, the manifest names the build that published it."""
    text = Path(path).read_text()
    assert text.startswith("fake graph, partial\nfake graph from ") and ".build-" in text  # complete
    token = text.rsplit(".build-", 1)[1].strip()
    assert json.loads(g.manifest_path(path).read_text())["build"]["token"] == token
    return token


@pytest.fixture
def cycle(tmp_path, monkeypatch):
    for var in ("SLURM_JOB_END_TIME", "SLURM_JOB_ID"):
        monkeypatch.delenv(var, raising=False)
    cycle_dir = tmp_path / "cycle1"
    write_kfold_splits(NAMES, 2, cycle_dir)
    yield cycle_dir
    for pidfile in tmp_path.glob("pid_*"):
        try:
            os.killpg(int(pidfile.read_text()), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, ValueError):
            pass


# ---------------------------------- the graph file and its manifest ----------------------------------


def test_graph_file_is_deeph_train_1_0_6s_name(tmp_path):
    assert g.graph_file(overrides(tmp_path)) == tmp_path / "graph" / "set1.train-HS.memory.pt"
    assert g.graph_file(overrides(tmp_path, storage_type="disk")).name == "set1.train-HS.disk.pt"
    assert g.manifest_path(tmp_path / "x.pt").name == "x.pt.hamilflow.json"


def test_a_relative_inputs_dir_is_refused(tmp_path):
    with pytest.raises(ValueError, match="absolute"):
        g.graph_file(overrides("inputs"))


def test_the_manifest_follows_the_data_and_the_settings(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    base = g.dataset_manifest(overrides(inputs))
    assert sorted(base["structures"]) == sorted(NAMES)
    assert set(base["structures"]["family0-000"]) == {"POSCAR", "info.json", "overlap.h5", "hamiltonian.h5"}
    assert base["settings"]["float_type"] == "fp32"  # tf32 trains on fp32 data
    assert g._difference(base, g.dataset_manifest(overrides(inputs))) is None
    # an added structure, a changed file, another setting
    make_inputs(inputs, ["family9-000"])
    assert "1 structures added" in g._difference(base, g.dataset_manifest(overrides(inputs)))
    (inputs / "dft" / "family0-000" / "overlap.h5").write_text("other, longer content")
    assert "1 structures changed" in g._difference(base, g.dataset_manifest(overrides(inputs)))
    assert "graph settings ['common_orbital_types']" in g._difference(
        base, {**base, "settings": {**base["settings"], "common_orbital_types": "s2p2d1"}})
    removed = {**base, "structures": {k: v for k, v in base["structures"].items() if k != "family0-001"}}
    assert "1 structures removed" in g._difference(base, removed)


def test_the_manifest_walks_data_dir_depth(tmp_path):
    inputs = make_inputs(tmp_path / "in", depth=1)
    deep = overrides(inputs)
    deep["data"]["dft"] = {"data_dir_depth": 1}
    assert sorted(g.dataset_manifest(deep)["structures"]) == sorted(f"group/{n}" for n in NAMES)


def test_check_graph_statuses(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    assert g.check_graph(ov)[0] == "missing"
    path = g.graph_file(ov)
    path.parent.mkdir()
    path.write_text("graph")
    assert g.check_graph(ov)[0] == "no_manifest"
    g.write_manifest(path, g.dataset_manifest(ov))
    assert g.check_graph(ov)[0] == "ok"
    make_inputs(inputs, ["family9-000"])
    status, message = g.check_graph(ov)
    assert status == "mismatch" and "1 structures added (e.g. family9-000)" in message
    assert "its own data.graph.dataset_name" in g.refusal(status, message)


def test_the_graph_toml_is_a_cpu_graph_only_run(tmp_path):
    toml = g.graph_build_toml({**overrides(tmp_path), "system": {"device": "gpu*1:0", "float_type": "fp64"}},
                              tmp_path / "work")
    with open(toml, "rb") as f:
        data = tomllib.load(f)
    assert (data["system"]["device"], data["system"]["float_type"]) == ("cpu", "fp64")
    assert data["data"]["graph"]["only_save_graph"] is True
    assert (data["data"]["graph"]["dataset_name"], data["data"]["outputs_dir"]) == ("set1", "./outputs")


# ---------------------------------- build_graph ----------------------------------


def test_build_graph_builds_once_and_records_the_manifest(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    cfg = fake_cfg(tmp_path)
    out = g.build_graph(cfg.train_command, ov, tmp_path / "work")
    path = g.graph_file(ov)
    assert out == {"graph_file": str(path), "built": True} and builds(path) == 1
    assert g.check_graph(ov)[0] == "ok"
    log = (tmp_path / "work" / "build_graph.out").read_text()
    assert "JAX_PLATFORMS=cpu device=cpu float_type=fp32" in log
    assert not g._lock_path(path).exists()
    # a second build (another cycle on the same data) leaves it alone
    assert g.build_graph(cfg.train_command, ov, tmp_path / "work")["built"] is False and builds(path) == 1


def test_build_graph_raises_when_the_trainer_writes_no_graph(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    with pytest.raises(RuntimeError, match="fake graph build failure"):
        g.build_graph(fake_cfg(tmp_path, {"graph_fails": True}).train_command, ov, tmp_path / "work")
    assert not g.manifest_path(g.graph_file(ov)).exists() and not g._lock_path(g.graph_file(ov)).exists()


def test_build_graph_accepts_exit_0_too(tmp_path):
    ov = overrides(make_inputs(tmp_path / "in"))
    out = g.build_graph(fake_cfg(tmp_path, {"graph_exit": 0}).train_command, ov, tmp_path / "work")
    assert out["built"] is True and g.check_graph(ov)[0] == "ok"


@pytest.mark.parametrize("spec", [{"graph_crash_after_write": True}, {"graph_exit": 2}])
def test_build_graph_raises_on_a_failure_after_the_graph_is_written(tmp_path, spec):
    """Exit 1 without deeph-train's "graph is saved" line, or another code: the file may be incomplete."""
    ov = overrides(make_inputs(tmp_path / "in"))
    with pytest.raises(RuntimeError, match=r"exited with [12] and wrote"):
        g.build_graph(fake_cfg(tmp_path, spec).train_command, ov, tmp_path / "work")
    path = g.graph_file(ov)
    assert not path.exists() and not g.manifest_path(path).exists()


def test_build_graph_ignores_a_saved_line_of_an_earlier_attempt(tmp_path):
    """build_graph.out is appended to: the "saved" line of an earlier run must not vouch for this one."""
    ov = overrides(make_inputs(tmp_path / "in"))
    work = tmp_path / "work"
    work.mkdir()
    path = g.graph_file(ov)
    # an earlier attempt's line, naming any build folder (the tokens differ): never this build's file
    (work / "build_graph.out").write_text(
        f"[done] This is an only-save-graph task, the graph is saved at `{path}`, and the program will exit.\n")
    with pytest.raises(RuntimeError, match="exited with 1 and wrote"):
        g.build_graph(fake_cfg(tmp_path, {"graph_crash_after_write": True}).train_command, ov, work)


@pytest.mark.parametrize("returncode, line, ok", [
    (1, "[done] This is an only-save-graph task, the graph is saved at `{b}`, and the program will exit.", True),
    (1, ("[done] This is an only-save-graph task, the graph is saved at `{b}` and `('{b}.part1-of-1.db',)`, "
         "and the program will exit."), True),  # disk mode, as logged by deeph-train 1.0.6
    (1, "[done] This is an only-save-graph task, the graph is saved at `{b}.other`, and ...", False),
    (1, "Traceback (most recent call last):", False),
    (0, "", True),
    (2, "[done] This is an only-save-graph task, the graph is saved at `{b}`", False),
])
def test_build_succeeded(tmp_path, returncode, line, ok):
    built = tmp_path / "set1.train-HS.memory.pt"
    built.write_text("graph")
    assert g._build_succeeded(returncode, "noise\n" + line.format(b=built) + "\n", built) is ok
    built.unlink()
    assert g._build_succeeded(returncode, line.format(b=built), built) is False  # no file, never a success


def test_build_graph_refuses_a_graph_of_other_data(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    cfg = fake_cfg(tmp_path)
    g.build_graph(cfg.train_command, ov, tmp_path / "work")
    make_inputs(inputs, ["family9-000"])
    with pytest.raises(ValueError, match="built from other data"):
        g.build_graph(cfg.train_command, ov, tmp_path / "work")


def test_the_lock_makes_a_second_builder_wait(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    lock = g._lock_path(g.graph_file(ov))
    lock.parent.mkdir(parents=True)
    lock.write_text("another build")
    timer = threading.Timer(0.3, lock.unlink)
    timer.start()
    start = time.monotonic()
    out = g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work", lock_wait_s=10, lock_poll_s=0.05)
    assert out["built"] and time.monotonic() - start >= 0.3
    lock.write_text("stuck")
    with pytest.raises(TimeoutError, match="held"):
        g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work", lock_wait_s=0.1, lock_poll_s=0.05)


# ---------------------------------- the maker and round 1 ----------------------------------


def test_round_1_starts_with_the_graph_job_on_its_own_worker(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    flow = jobs.TrainingSupervisorMaker(
        fake_cfg(tmp_path), overrides(inputs), 2, **WORKERS, resources_train={"gres": "gpu:1"},
        graph_worker="cpu", resources_graph={"partition": "cpu", "cpus_per_task": 16},
        exec_config_graph={"pre_run": "x"}).make(cycle)
    graph_job, train_1, train_2, _ = flow.jobs
    assert graph_job.name == "build_graph"
    assert graph_job.config.manager_config == {"worker": "cpu", "resources": {"partition": "cpu", "cpus_per_task": 16},
                                               "exec_config": {"pre_run": "x"}}
    for train in (train_1, train_2):
        assert train.function_kwargs["graph"].uuid == graph_job.uuid  # every member waits for the graph
    state = jobs.read_state(cycle)
    assert state["graph"]["build"] is True and state["graph"]["file"] == str(g.graph_file(overrides(inputs)))


def test_the_graph_job_defaults_to_the_train_worker_and_resources(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    flow = jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), overrides(inputs), 2, **WORKERS,
                                        resources_train={"gres": "gpu:1"}).make(cycle)
    assert flow.jobs[0].config.manager_config == {"worker": "gpu", "resources": {"gres": "gpu:1"}}


def test_no_graph_job_when_the_graph_matches_or_build_graph_is_off(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work")
    flow = jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), ov, 2, **WORKERS).make(cycle)
    assert [j.name for j in flow.jobs] == ["train_member_1_r1", "train_member_2_r1", "supervise_round_r1"]
    assert "graph" not in flow.jobs[0].function_kwargs
    other = tmp_path / "cycle_off"
    write_kfold_splits(NAMES, 2, other)
    off = jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), overrides(tmp_path / "nothing"), 2, **WORKERS,
                                       build_graph=False).make(other)
    assert len(off.jobs) == 3 and jobs.read_state(other)["graph"] == {"build": False}


@pytest.mark.parametrize("case", ["mismatch", "no_manifest"])
def test_make_refuses_a_graph_it_cannot_trust_and_writes_nothing(cycle, tmp_path, case):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work")
    if case == "mismatch":
        make_inputs(inputs, ["family9-000"])
    else:
        g.manifest_path(g.graph_file(ov)).unlink()
    with pytest.raises(ValueError, match="dataset_name"):
        jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), ov, 2, **WORKERS).make(cycle)
    assert not jobs.state_path(cycle).exists() and not (cycle / "train_1").exists()


def test_adopting_a_graph_without_manifest_records_the_current_data(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    path.parent.mkdir()
    path.write_text("built by hand")
    flow = jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), ov, 2, **WORKERS, adopt_existing_graph=True).make(cycle)
    assert len(flow.jobs) == 3 and g.check_graph(ov)[0] == "ok"


def test_make_refuses_missing_data(cycle, tmp_path):
    with pytest.raises(ValueError, match="no training data"):
        jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), overrides(tmp_path / "empty"), 2, **WORKERS).make(cycle)


def test_a_resubmitted_round_1_skips_a_graph_built_meanwhile(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), overrides(inputs), 2, **WORKERS).make(cycle)
    state = jobs.read_state(cycle)
    assert jobs.round_flow(cycle, 1, state, [1, 2]).jobs[0].name == "build_graph"
    g.build_graph(fake_cfg(tmp_path).train_command, overrides(inputs), tmp_path / "work")
    assert jobs.round_flow(cycle, 1, state, [1, 2]).jobs[0].name == "train_member_1_r1"
    assert jobs.round_flow(cycle, 2, state, [1, 2]).jobs[0].name == "train_member_1_r2"  # never after round 1


def test_end_to_end_the_graph_is_built_then_the_members_train(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    by_run = {f"train_{j}/outputs_r1": {"n_epochs": 60, "epoch_s": 0.01, "val": STAGES, "scale": STAGE_SCALES}
              for j in (1, 2)}
    cfg = fake_cfg(tmp_path, {"by_run": by_run})
    flow = jobs.TrainingSupervisorMaker(cfg, overrides(inputs), 2, **WORKERS).make(cycle)
    jobflow.run_locally(flow, ensure_success=True)
    path = g.graph_file(overrides(inputs))
    assert builds(path) == 1 and g.check_graph(overrides(inputs))[0] == "ok"
    state = jobs.read_state(cycle)
    assert state["status"] == "finished"
    assert [state["history"]["rounds"][0]["members"][j]["cause"] for j in ("1", "2")] == ["converged", "converged"]
    assert (cycle / jobs.GRAPH_BUILD_DIR / "build_graph.toml").exists()


# ---------------------------------- jobs stored by an earlier hamilflow ----------------------------------

# the kwargs master's round_flow passes (hamilflow 7872bd4): jobs already in a jobflow-remote DB carry exactly these
MASTER_TRAIN_KWARGS = ("cycle_dir", "fold", "round_", "cfg", "member_logs_before", "shared_overrides", "live_actions")
MASTER_SUPERVISE_KWARGS = ("cycle_dir", "round_", "exit_infos")


@pytest.mark.parametrize("job, kwargs", [(jobs.train_member_job, MASTER_TRAIN_KWARGS),
                                         (jobs.supervise_round_job, MASTER_SUPERVISE_KWARGS)])
def test_the_jobs_accept_exactly_masters_kwargs(job, kwargs):
    signature = inspect.signature(job.original)
    signature.bind(**dict.fromkeys(kwargs))  # raises if one is missing or a new one is required
    assert job.original.__module__ == "hamilflow.training.supervisor.jobs"


def test_a_train_job_stored_by_master_runs(cycle, tmp_path):
    """A round-2 train job as master stored it (its kwargs, its {"retune": "off"} live action, a cfg dict without
    the newer keys) runs with this code."""
    cfg = fake_cfg(tmp_path, {"n_epochs": 3})
    jobs.TrainingSupervisorMaker(cfg, overrides(make_inputs(tmp_path / "in")), 2, **WORKERS,
                                 build_graph=False).make(cycle)
    old_cfg = {k: v for k, v in cfg.to_dict().items() if k != "retune_quorum"}
    info = jobs.train_member_job.original(
        cycle_dir=str(cycle), fold=1, round_=1, cfg=old_cfg, member_logs_before=[],
        shared_overrides=jobs.read_state(cycle)["base_overrides"], live_actions={"retune": "off"})
    assert info["reason"] == "finished"


def test_a_state_written_by_master_builds_its_next_round(cycle, tmp_path):
    """No "graph" in state.json nor in its run_config: no graph job, the train jobs as before."""
    cfg = fake_cfg(tmp_path)
    jobs.TrainingSupervisorMaker(cfg, overrides(make_inputs(tmp_path / "in")), 2, **WORKERS,
                                 build_graph=False).make(cycle)
    state = jobs.read_state(cycle)
    state.pop("graph")
    state["run_config"].pop("graph")
    state["cfg"].pop("retune_quorum")
    for round_ in (1, 2):
        flow = jobs.round_flow(cycle, round_, state, [1, 2], {1: {"retune": "off"}})
        assert [j.name for j in flow.jobs][:2] == [f"train_member_1_r{round_}", f"train_member_2_r{round_}"]
        assert "graph" not in flow.jobs[0].function_kwargs


# ---------------------------------- round 2: locks, building, resources, moved data ----------------------------------

HOLD = """
import sys, time
from pathlib import Path
from hamilflow.training.supervisor import graph as g
with g._graph_lock(Path(sys.argv[1]), None, 0.05, 600.0, 0.1):
    Path(sys.argv[2]).write_text("held")
    time.sleep(60)
"""


def test_a_killed_builder_leaves_a_lock_the_next_build_takes_over(tmp_path):
    """SIGTERM (walltime, node failure) skips the holder's cleanup: same node, dead pid, so it is stale at once."""
    import subprocess
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    held = tmp_path / "held"
    proc = subprocess.Popen([sys.executable, "-c", HOLD, str(path), str(held)],
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    for _ in range(200):
        if held.exists():
            break
        time.sleep(0.05)
    assert held.exists() and g.check_graph(ov)[0] == "building"
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=10)
    lock = g._lock_path(path)
    assert lock.exists() and g.lock_holder(lock)["stale"]  # left behind, and recognised as dead
    out = g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work", lock_wait_s=5, lock_poll_s=0.05)
    assert out["built"] and not lock.exists() and g.check_graph(ov)[0] == "ok"


def test_a_lock_of_another_node_is_stale_once_its_heartbeat_stops(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    lock = g._lock_path(g.graph_file(ov))
    lock.parent.mkdir(parents=True)
    lock.write_text("othernode pid 123 since 2026-12-01 10:00:00\n")
    assert g.check_graph(ov)[0] == "building"  # fresh: someone builds it
    old = time.time() - 700
    os.utime(lock, (old, old))
    assert g.lock_holder(lock)["stale"] and g.check_graph(ov)[0] == "missing"
    assert g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work", lock_poll_s=0.05)["built"]


def test_a_live_holder_with_a_heartbeat_is_waited_for(tmp_path):
    """Another node's lock, touched every 0.1 s for longer than the staleness limit: the waiter keeps waiting."""
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    lock = g._lock_path(g.graph_file(ov))
    lock.parent.mkdir(parents=True)
    lock.write_text("othernode pid 123 since now\n")
    stop = threading.Event()

    def beat():
        end = time.monotonic() + 0.8
        while time.monotonic() < end and not stop.is_set():
            os.utime(lock)
            time.sleep(0.1)
        lock.unlink()

    thread = threading.Thread(target=beat)
    thread.start()
    start = time.monotonic()
    out = g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work", lock_poll_s=0.05, lock_stale_s=0.3)
    thread.join()
    assert out["built"] and time.monotonic() - start >= 0.7


def test_the_holder_touches_its_lock(tmp_path):
    lock_target = tmp_path / "x.pt"
    with g._graph_lock(lock_target, None, 0.05, 600.0, 0.05):
        lock = g._lock_path(lock_target)
        old = time.time() - 100
        os.utime(lock, (old, old))
        time.sleep(0.3)
        assert time.time() - lock.stat().st_mtime < 50
        assert lock.read_text().split()[1:3] == ["pid", str(os.getpid())]
    assert not lock.exists()


def test_make_adds_the_graph_job_while_another_build_runs(cycle, tmp_path):
    """A live lock: the graph file may be written already, its manifest not. Not "built by hand": the job is added,
    it will wait for the lock and find the graph ok."""
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    path.parent.mkdir()
    path.write_text("half done")
    g._lock_path(path).write_text("othernode pid 1 since now\n")
    with pytest.warns(UserWarning, match="alive: the graph job waits for it"):
        flow = jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), ov, 2, **WORKERS, graph_worker="cpu",
                                            resources_graph={"partition": "cpu"}).make(cycle)
    assert flow.jobs[0].name == "build_graph"
    # round_flow decides on the graph file AND its manifest: the file alone is not a finished build
    state = jobs.read_state(cycle)
    assert jobs.round_flow(cycle, 1, state, [1, 2]).jobs[0].name == "build_graph"
    g.write_manifest(path, g.dataset_manifest(ov))
    assert jobs.round_flow(cycle, 1, state, [1, 2]).jobs[0].name == "train_member_1_r1"


def test_a_graph_worker_needs_its_own_resources(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    with pytest.raises(ValueError, match="without resources_graph"):
        jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), overrides(inputs), 2, **WORKERS, graph_worker="cpu").make(cycle)
    assert not jobs.state_path(cycle).exists()


def test_without_graph_worker_and_resources_the_train_ones_are_used_with_a_warning(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    with pytest.warns(UserWarning, match="resources_graph not set"):
        flow = jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), overrides(inputs), 2, **WORKERS,
                                            resources_train={"gres": "gpu:1"}).make(cycle)
    assert flow.jobs[0].config.manager_config == {"worker": "gpu", "resources": {"gres": "gpu:1"}}


def test_the_same_data_through_a_symlink_or_copied_is_the_same_graph(tmp_path):
    import shutil
    inputs = make_inputs(tmp_path / "in")
    g.build_graph(fake_cfg(tmp_path).train_command, overrides(inputs), tmp_path / "work")
    link = tmp_path / "link"
    link.symlink_to(inputs)
    assert g.check_graph(overrides(link))[0] == "ok"
    copy = tmp_path / "copy"
    shutil.copytree(inputs, copy)  # copy2: sizes and modification times kept, as rsync -a
    assert g.check_graph(overrides(copy))[0] == "ok"


def test_the_manifest_skips_hidden_folders_and_files_the_graph_does_not_read(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    (inputs / "dft" / ".ipynb_checkpoints").mkdir()
    (inputs / "dft" / NAMES[0] / "density_matrix.h5").write_text("rho")
    hs = g.dataset_manifest(overrides(inputs))
    assert ".ipynb_checkpoints" not in hs["structures"]
    assert set(hs["structures"][NAMES[0]]) == {"POSCAR", "info.json", "overlap.h5", "hamiltonian.h5"}
    rho = g.dataset_manifest(overrides(inputs, graph_type="Rho"))["structures"][NAMES[0]]
    assert "density_matrix.h5" in rho and "hamiltonian.h5" not in rho
    assert "hamiltonian.h5" not in g.dataset_manifest(overrides(inputs, graph_type="S"))["structures"][NAMES[0]]


def test_the_manifest_compares_mtimes_to_the_second(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    f = inputs / "dft" / NAMES[0] / "overlap.h5"
    os.utime(f, ns=(1_700_000_000_100_000_000, 1_700_000_000_100_000_000))
    before = g.dataset_manifest(overrides(inputs))
    os.utime(f, ns=(1_700_000_000_900_000_000, 1_700_000_000_900_000_000))  # same second
    assert g._difference(before, g.dataset_manifest(overrides(inputs))) is None


# ---------------------------------- round 3: takeover races, interrupted builds, graph types ----------------------------------


def _stale_lock(lock, text="othernode pid 1 token dead since then"):
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(text + "\n")
    old = time.time() - 1000
    os.utime(lock, (old, old))
    return text


def test_a_delayed_second_taker_does_not_remove_the_first_takers_lock(tmp_path):
    """A and B both read the same stale lock; A takes it over and holds a fresh lock; B, late, must not move it."""
    lock = tmp_path / "x.pt.lock"
    stale = _stale_lock(lock)
    assert g._take_over(lock, stale, "aaaa")
    fresh = "thisnode pid 2 token aaaa since now"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, (fresh + "\n").encode())
    os.close(fd)
    inode = lock.stat().st_ino
    assert not g._take_over(lock, stale, "bbbb")  # B's snapshot is the stale text: what it moved is not
    assert lock.read_text().strip() == fresh and lock.stat().st_ino == inode  # A's lock, put back as it was
    assert not list(tmp_path.glob("*.stale.*"))


@pytest.mark.parametrize("attempt", range(5))
def test_many_waiters_on_a_stale_lock_let_exactly_one_in_at_a_time(tmp_path, attempt):
    graph_path = tmp_path / "x.pt"
    _stale_lock(g._lock_path(graph_path))
    inside, peak, entries = [0], [0], []
    guard = threading.Lock()
    start = threading.Barrier(6)

    def builder(n):
        start.wait()
        with g._graph_lock(graph_path, None, 0.01, 0.5, 0.05):
            with guard:
                inside[0] += 1
                peak[0] = max(peak[0], inside[0])
                entries.append(n)
            time.sleep(0.1)
            with guard:
                inside[0] -= 1

    threads = [threading.Thread(target=builder, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert peak[0] == 1 and sorted(entries) == list(range(6))
    assert not g._lock_path(graph_path).exists() and not list(tmp_path.glob("*.stale.*"))


def test_a_stalled_holder_taken_over_leaves_the_new_lock_alone(tmp_path, caplog):
    """Holder H's heartbeat stalls past the staleness limit; B takes over. H's release must not delete B's lock."""
    graph_path = tmp_path / "x.pt"
    lock = g._lock_path(graph_path)
    b_inside, h_done = threading.Event(), threading.Event()

    def holder_b():
        with g._graph_lock(graph_path, None, 0.02, 0.3, 0.05):
            b_inside.set()
            h_done.wait(10)
            assert lock.exists()  # still B's after H left
            time.sleep(0.05)

    with g._graph_lock(graph_path, None, 0.02, 0.3, 100.0) as h:  # no heartbeat within the test: it "stalls"
        old = time.time() - 10
        os.utime(lock, (old, old))  # same host, live pid: stale by age only
        b = threading.Thread(target=holder_b)
        b.start()
        assert b_inside.wait(10)
        assert not h.owned()
        b_token = g.lock_holder(lock)["token"]
    assert g.lock_holder(lock)["token"] == b_token  # H's release left B's lock alone
    assert "was taken over by another builder" in caplog.text
    h_done.set()
    b.join(timeout=10)
    assert not lock.exists()


def test_a_builder_that_lost_its_lock_writes_no_manifest(tmp_path):
    """Its build ran while another builder took the lock over: no manifest, and the other lock is left alone."""
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    lock = g._lock_path(path)
    script = tmp_path / "steal.py"
    script.write_text(f"""
from pathlib import Path
Path({str(lock)!r}).write_text("othernode pid 9 token zzzz since now\\n")
Path({str(path)!r}).write_text("graph")
""")
    with pytest.raises(RuntimeError, match="taken over"):
        g.build_graph([sys.executable, str(script), "{toml}"], ov, tmp_path / "work")
    assert not g.manifest_path(path).exists()
    assert "token zzzz" in lock.read_text()


def test_a_failing_heartbeat_is_logged_once(tmp_path, monkeypatch, caplog):
    def no_touch(*_):
        raise PermissionError("read-only")

    monkeypatch.setattr(g.os, "utime", no_touch)
    with g._graph_lock(tmp_path / "x.pt", None, 0.02, 600.0, 0.02):
        time.sleep(0.2)
    assert caplog.text.count("cannot touch the lock") == 1


def _interrupted(inputs, storage_type="memory"):
    """What a build killed after deeph-train wrote the graph, before the manifest, leaves: the graph file(s), the
    pending marker, and (killed: SIGTERM skips the release) a stale lock."""
    ov = overrides(inputs, storage_type=storage_type)
    path = g.graph_file(ov)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("half")
    if storage_type == "disk":
        prefix = path.name[: -len(".pt")]
        (path.parent / f"{prefix}.part1-of-1.db").mkdir()
        (path.parent / f"{prefix}.part1-of-1.db" / "data").write_text("rows")
        (path.parent / f"{prefix}.part1-of-1.info.pt").write_text("info")
    g.pending_path(path).write_text("othernode pid 1 token dead since then\n")
    _stale_lock(g._lock_path(path))
    return ov, path


@pytest.mark.parametrize("storage_type", ["memory", "disk"])
def test_an_interrupted_build_is_deleted_and_built_again(tmp_path, storage_type):
    inputs = make_inputs(tmp_path / "in")
    ov, path = _interrupted(inputs, storage_type)
    status, message = g.check_graph(ov)
    assert status == "interrupted" and "killed" in message
    out = g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work", lock_poll_s=0.05)
    assert out["built"] and builds(path) == 1
    token = published_by(path)
    parts = [p for p in path.parent.iterdir() if ".part1-of-1" in p.name]
    if storage_type == "disk":  # the old parts replaced by the new build's
        assert sorted(p.name for p in parts) == ["set1.train-HS.disk.part1-of-1.db", "set1.train-HS.disk.part1-of-1.info.pt"]
        assert token in (path.parent / "set1.train-HS.disk.part1-of-1.db" / "rows").read_text()
    else:
        assert not parts
    assert g.check_graph(ov)[0] == "ok" and not g.pending_path(path).exists()
    assert not list(path.parent.glob(".build-*"))


def test_make_rebuilds_an_interrupted_graph_and_never_offers_to_adopt_it(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov, _ = _interrupted(inputs)
    with pytest.warns(UserWarning, match="stale: the graph job takes it over.*killed before its manifest"):
        flow = jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), ov, 2, **WORKERS, adopt_existing_graph=True,
                                            graph_worker="cpu", resources_graph={"partition": "cpu"}).make(cycle)
    assert flow.jobs[0].name == "build_graph"
    assert not g.manifest_path(g.graph_file(ov)).exists()  # not adopted


def test_a_graph_without_manifest_next_to_a_stale_lock_is_refused_without_the_adopt_hint(cycle, tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    path.parent.mkdir()
    path.write_text("unknown")
    _stale_lock(g._lock_path(path))
    with pytest.raises(ValueError) as error:
        jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), ov, 2, **WORKERS, adopt_existing_graph=True).make(cycle)
    assert "stale lock" in str(error.value) and "adopt" not in str(error.value)
    # without the lock: a graph built by hand, adopting is offered
    g._lock_path(path).unlink()
    with pytest.raises(ValueError, match="adopt_existing_graph=True"):
        jobs.TrainingSupervisorMaker(fake_cfg(tmp_path), ov, 2, **WORKERS).make(cycle)


def test_graph_types_of_the_train_schema(tmp_path):
    from typing import get_args, get_type_hints

    from hamilflow.training.write_train_infer_toml import TrainGraphConfig
    assert set(g._TARGET_FILES) == set(get_args(get_type_hints(TrainGraphConfig)["graph_type"]))
    assert g.graph_inputs("Sap") == g.graph_inputs("S") == ("POSCAR", "info.json", "overlap.h5")
    with pytest.raises(ValueError, match="unknown data.graph.graph_type 'HSX'"):
        g.graph_inputs("HSX")


# ---------------------------------- round 4: private builds, ownership-checked publish ----------------------------------


def _wait_for(predicate, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _partial_in_a_build(graph_dir):
    return any(p.read_text().startswith("fake graph, partial") and "from" not in p.read_text()
               for p in graph_dir.glob(".build-*/graph/*.pt"))


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_two_overlapping_builders_publish_one_complete_graph_with_its_own_manifest(tmp_path):
    """A's heartbeat stalls (none within the test) during a slow build; B takes the lock over and publishes. A's
    own build then ends: it must publish nothing. The published .pt and the manifest are B's, the .pt complete."""
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    errors = []

    def builder_a():
        try:
            g.build_graph(fake_cfg(tmp_path / "a", {"graph_s": 1.5}).train_command, ov, tmp_path / "work_a",
                          lock_heartbeat_s=100.0, lock_poll_s=0.05)
        except RuntimeError as error:
            errors.append(str(error))

    (tmp_path / "a").mkdir()
    a = threading.Thread(target=builder_a)
    a.start()
    assert _wait_for(lambda: _partial_in_a_build(path.parent))
    (tmp_path / "b").mkdir()
    out = g.build_graph(fake_cfg(tmp_path / "b").train_command, ov, tmp_path / "work_b", lock_stale_s=0.5,
                        lock_poll_s=0.05)
    a.join(timeout=30)
    assert out["built"] and errors and "taken over" in errors[0]
    published_by(path)  # complete, and described by the manifest of the build that published it
    assert g.check_graph(ov)[0] == "ok"
    assert not list(path.parent.glob(".build-*")) and not g._lock_path(path).exists()


KILL_ME = """
import json, sys
from pathlib import Path
from hamilflow.training.supervisor import graph as g
g.build_graph(json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3])
"""


def test_a_build_killed_mid_deeph_publishes_nothing(tmp_path):
    import subprocess
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    cfg = fake_cfg(tmp_path, {"graph_s": 30.0})
    proc = subprocess.Popen([sys.executable, "-c", KILL_ME, json.dumps(cfg.train_command), json.dumps(ov),
                             str(tmp_path / "work")], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert _wait_for(lambda: _partial_in_a_build(path.parent))
    proc.kill()  # SIGKILL: no cleanup at all
    proc.wait(timeout=10)
    for pidfile in tmp_path.glob("pid_*"):  # deeph-train runs in its own process group: kill it too
        with contextlib.suppress(ProcessLookupError):
            os.killpg(int(pidfile.read_text()), signal.SIGKILL)
    assert not path.exists() and not g.manifest_path(path).exists() and not g.pending_path(path).exists()
    assert g.check_graph(ov)[0] == "missing"  # the dead holder's lock: same node, dead pid, stale at once
    assert len(list(path.parent.glob(".build-*"))) == 1  # its private folder, kept while not stale
    out = g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work", lock_stale_s=0.0, lock_poll_s=0.05)
    assert out["built"] and published_by(path) and not list(path.parent.glob(".build-*"))


def test_a_publish_killed_between_the_parts_and_the_pt_is_rebuilt(tmp_path, monkeypatch):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs, storage_type="disk")
    path = g.graph_file(ov)
    real_rename = os.rename

    def dies_at_the_pt(src, dst):
        if str(dst) == str(path):
            raise KeyboardInterrupt("killed")
        real_rename(src, dst)

    monkeypatch.setattr(g.os, "rename", dies_at_the_pt)
    with pytest.raises(KeyboardInterrupt):
        g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work")
    monkeypatch.setattr(g.os, "rename", real_rename)
    assert not path.exists() and (path.parent / "set1.train-HS.disk.part1-of-1.db").is_dir()  # parts, no .pt
    assert g.check_graph(ov)[0] == "missing"
    first_parts = (path.parent / "set1.train-HS.disk.part1-of-1.db" / "rows").read_text()
    assert g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work")["built"]
    token = published_by(path)
    rows = (path.parent / "set1.train-HS.disk.part1-of-1.db" / "rows").read_text()
    assert token in rows and rows != first_parts  # the stale parts replaced by this build's


def test_a_publish_killed_before_the_manifest_is_interrupted_and_rebuilt(tmp_path, monkeypatch):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)

    def killed(*_):
        raise KeyboardInterrupt("killed")

    monkeypatch.setattr(g, "write_manifest", killed)
    with pytest.raises(KeyboardInterrupt):
        g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work")
    monkeypatch.undo()
    assert path.exists() and g.pending_path(path).exists() and g.check_graph(ov)[0] == "interrupted"
    assert g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work")["built"]
    published_by(path)


def test_leftover_build_folders_are_cleaned_only_when_stale(tmp_path):
    graph_dir = tmp_path / "graph"
    graph_dir.mkdir()
    lock = graph_dir / "x.pt.lock"

    def build_folder(token):
        folder = graph_dir / f".build-{token}"
        (folder / "graph").mkdir(parents=True)
        (folder / ".owner").write_text(f"node pid 1 token {token} lock {lock} since then\n")
        return folder

    killed, alive = build_folder("aaaa"), build_folder("bbbb")
    assert g.clean_stale_builds(graph_dir, stale_s=600) == []  # both fresh
    old = time.time() - 1000
    for folder in (killed, alive):
        os.utime(folder / ".owner", (old, old))
    lock.write_text("othernode pid 2 token bbbb since then\n")  # bbbb's lock, alive (fresh)
    assert g.clean_stale_builds(graph_dir, stale_s=600) == [killed]
    assert alive.is_dir() and not killed.exists()


def test_no_busy_spin_while_another_waiter_takes_over(tmp_path):
    graph_path = tmp_path / "x.pt"
    lock = g._lock_path(graph_path)
    _stale_lock(lock)
    mutex = lock.with_name(f"{lock.name}.takeover")
    mutex.write_text("another waiter\n")  # it holds the takeover mutex
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) == 3:
            mutex.unlink()  # the other waiter gave up
        time.sleep(0.001)

    with g._graph_lock(graph_path, None, 30.0, 600.0, 100.0, sleep=sleep):
        pass
    assert len(sleeps) >= 3 and all(s == 1.0 for s in sleeps)  # min(poll_s, 1.0) per failed takeover


def test_the_deeph_run_of_a_holder_that_lost_its_lock_is_stopped(tmp_path):
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    errors, start = [], time.monotonic()

    def builder():
        try:
            g.build_graph(fake_cfg(tmp_path, {"graph_s": 60.0}).train_command, ov, tmp_path / "work",
                          lock_heartbeat_s=0.05)
        except RuntimeError as error:
            errors.append(str(error))

    thread = threading.Thread(target=builder)
    thread.start()
    assert _wait_for(lambda: _partial_in_a_build(path.parent))
    pid = int(next(tmp_path.glob("pid_*")).read_text())
    g._lock_path(path).write_text("othernode pid 7 token theirs since now\n")  # taken over
    thread.join(timeout=20)
    assert errors and "taken over" in errors[0] and time.monotonic() - start < 20
    assert _wait_for(lambda: not _alive(pid), 5)
    assert not path.exists() and not list(path.parent.glob(".build-*"))
    assert "token theirs" in g._lock_path(path).read_text()  # left alone


def test_no_manifest_when_the_lock_is_lost_during_the_publish(tmp_path, monkeypatch):
    """The lock is taken over between the publish's first check and its manifest: no manifest; what is in place
    (a .pt with the pending marker) is found as interrupted and built again."""
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    real_rename = os.rename

    def taken_over_at_the_pt(src, dst):
        if str(dst) == str(path):
            g._lock_path(path).write_text("othernode pid 7 token theirs since now\n")
        real_rename(src, dst)

    monkeypatch.setattr(g.os, "rename", taken_over_at_the_pt)
    with pytest.raises(RuntimeError, match="taken over during the publish"):
        g.build_graph(fake_cfg(tmp_path).train_command, ov, tmp_path / "work")
    monkeypatch.undo()
    assert path.exists() and not g.manifest_path(path).exists() and g.pending_path(path).exists()
    assert g._check_files(ov)[0] == "interrupted"
    assert "token theirs" in g._lock_path(path).read_text()  # left alone


def test_a_build_that_ignores_sigterm_is_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "STOP_GRACE_S", 0.1)
    inputs = make_inputs(tmp_path / "in")
    ov = overrides(inputs)
    path = g.graph_file(ov)
    errors = []

    def builder():
        try:
            g.build_graph(["bash", "-c", "trap '' TERM; sleep 60", "build", "{toml}"], ov, tmp_path / "work",
                          lock_heartbeat_s=0.05)
        except RuntimeError as error:
            errors.append(str(error))

    start = time.monotonic()
    thread = threading.Thread(target=builder)
    thread.start()
    assert _wait_for(lambda: list(path.parent.glob(".build-*")))
    time.sleep(0.3)  # bash is up, ignoring SIGTERM
    g._lock_path(path).write_text("othernode pid 7 token theirs since now\n")
    thread.join(timeout=20)
    assert not thread.is_alive() and time.monotonic() - start < 15
    assert errors and "taken over" in errors[0]
