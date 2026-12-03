"""The DeepH graph of a cycle's training data, built once before the members start.

The k members of round 1 start together; without a graph file each builds the graph of the same
``inputs_dir`` itself (``k`` x the CPU time, on GPU nodes, and ``k`` writers of the same cache file).
DeepH builds the graph on the CPU only (user guide 5.2) and skips the raw DFT data whenever the cached
graph exists, so one CPU job (``jobs.build_graph_job``) builds it first and the members reuse it.

The cache is ``<inputs_dir>/graph/<dataset_name>.train-<graph_type>.<storage_type>.pt`` (``graph_file``;
deeph-train 1.0.6 on the cluster, 2026-11-30: the user guide omits the ``train-`` prefix). DeepH reuses it
whatever the data under ``inputs_dir/dft`` is now, so a graph built from an older structure set (an AL cycle
that added structures under the same ``dataset_name``) would be trained on silently. Hence a manifest next
to it (``manifest_path``): the graph settings and, per structure, the size and modification time of its
input files (no hashing: production sets are thousands of 100 MB files, and both survive ``rsync -a``).
``check_graph`` compares the data with it; ``TrainingSupervisorMaker.make`` refuses a cycle whose graph
does not match, or has no manifest (unless told to adopt it).

Correctness comes from where the build runs and how it is published, not from the lock: deeph-train builds
in a private folder (``<inputs_dir>/graph/.build-<token>/``, its ``dft`` a symlink to the real one), and
``_publish`` moves the result into place only while this build still owns the lock, checked right before,
the ``.pt`` last (an atomic ``rename``), then the manifest. Two overlapping builds therefore never write the
same files, and a published ``.pt`` is always complete and described by its own build's manifest. A pending
marker (``pending_path``) spans the publish: a ``.pt`` with it and no manifest is from a killed publish, built
again, never adopted. The lock (``_graph_lock``: token, heartbeat, takeover of a stale lock by one waiter at a
time) only keeps two cycles from building the same graph twice; ``clean_stale_builds`` removes the private
folders of killed builds.
"""
import contextlib
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path

from ..write_train_infer_toml import (
    DftConfig,
    TrainGraphConfig,
    TrainSystemConfig,
    write_train_toml,
)
from .watchdog import clean_env

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
# the per-structure files a graph is built from, by graph type (those present are recorded)
_STRUCTURE_FILES = ("POSCAR", "info.json", "overlap.h5")
# the graph types of the train schema (data.graph.graph_type); S and Sap only read the overlap
_TARGET_FILES = {"H": ("hamiltonian.h5",), "HS": ("hamiltonian.h5",), "Rho": ("density_matrix.h5",), "S": (),
                 "Sap": ()}
# storage precision of the graph per training float type (tf32/bf16 train on fp32 data)
GRAPH_FLOAT = {"bf16": "fp32", "tf32": "fp32", "fp32": "fp32", "fp64": "fp64"}
GRAPH_TOML = "build_graph.toml"
# settings recorded in the manifest but not compared: the graph lives inside inputs_dir, so the same data
# reached through a symlink or copied elsewhere (rsync -a) is the same data
_NOT_COMPARED = ("inputs_dir",)
# the graph lock: its holder touches it every LOCK_HEARTBEAT_S while it builds; a lock not touched for
# LOCK_STALE_S (the holder was killed: walltime, node failure) is taken over
LOCK_HEARTBEAT_S = 60.0
LOCK_STALE_S = 600.0
# a build stopped (lock lost, or an error): SIGTERM, then SIGKILL after this long
STOP_GRACE_S = 30.0


def graph_settings(overrides: Mapping) -> dict:
    """What the graph depends on besides the data, from the train overrides (DeepH's defaults where unset).
    ``inputs_dir`` must be absolute: the members resolve a relative one from their fold folder, the graph
    job from its own."""
    data = overrides.get("data", {})
    graph = data.get("graph", {})
    inputs_dir = data.get("inputs_dir")
    if not inputs_dir or not Path(inputs_dir).is_absolute():
        raise ValueError(f"data.inputs_dir must be an absolute path to build the graph before the members, got "
                         f"{inputs_dir!r} (or set build_graph=False)")
    float_type = overrides.get("system", {}).get("float_type", TrainSystemConfig.float_type)
    return {
        "inputs_dir": str(Path(inputs_dir)),
        "dataset_name": graph.get("dataset_name", TrainGraphConfig.dataset_name),
        "graph_type": graph.get("graph_type", TrainGraphConfig.graph_type),
        "storage_type": graph.get("storage_type", TrainGraphConfig.storage_type),
        "common_orbital_types": graph.get("common_orbital_types", TrainGraphConfig.common_orbital_types),
        "data_dir_depth": int(data.get("dft", {}).get("data_dir_depth", DftConfig.data_dir_depth)),
        "float_type": GRAPH_FLOAT.get(float_type, float_type),
    }


def graph_file(overrides: Mapping) -> Path:
    """Where deeph-train caches the training graph: the one place that knows the name."""
    s = graph_settings(overrides)
    return Path(s["inputs_dir"]) / "graph" / f"{s['dataset_name']}.train-{s['graph_type']}.{s['storage_type']}.pt"


def manifest_path(graph_path) -> Path:
    return Path(f"{graph_path}.hamilflow.json")


def _lock_path(graph_path) -> Path:
    return Path(f"{graph_path}.lock")


def pending_path(graph_path) -> Path:
    """Written right before a publish, removed once its manifest is: a graph file with it is from a killed publish."""
    return Path(f"{graph_path}.hamilflow.pending")


def _graph_outputs(graph_path: Path) -> list[Path]:
    """What deeph-train writes for this graph: ``<name>.pt``, in disk mode also ``<name>.part*.db/`` and
    ``<name>.part*.info.pt`` (user guide 5.1), not hamilflow's files next to it (``<name>.pt.*``)."""
    prefix = graph_path.name[: -len(".pt")]
    return sorted(p for p in graph_path.parent.glob(f"{prefix}.*") if not p.name.startswith(f"{graph_path.name}."))


def _structure_dirs(dft_root: Path, depth: int) -> list[Path]:
    """The structure folders: ``dft/<name>`` at depth 0, ``dft/<t1>/.../<t_depth>/<name>`` deeper; hidden
    folders (``.ipynb_checkpoints``, ...) and what is below them are no structures."""
    return sorted(p for p in dft_root.glob("/".join(["*"] * (depth + 1)))
                  if p.is_dir() and not any(part.startswith(".") for part in p.relative_to(dft_root).parts))


def graph_inputs(graph_type: str) -> tuple[str, ...]:
    """The files of a structure a graph of ``graph_type`` is built from; raises on an unknown type."""
    if graph_type not in _TARGET_FILES:
        raise ValueError(f"unknown data.graph.graph_type {graph_type!r}, expected one of {sorted(_TARGET_FILES)}")
    return _STRUCTURE_FILES + _TARGET_FILES[graph_type]


def dataset_manifest(overrides: Mapping) -> dict:
    """The graph settings and, per structure (path relative to ``dft/``), ``[size, mtime]`` of each of its
    ``graph_inputs`` (mtime in whole seconds: some file systems keep no more). Raises if ``inputs_dir/dft``
    does not exist."""
    settings = graph_settings(overrides)
    dft_root = Path(settings["inputs_dir"]) / "dft"
    if not dft_root.is_dir():
        raise ValueError(f"{dft_root} does not exist: no training data to build the graph from")
    structures = {}
    for folder in _structure_dirs(dft_root, settings["data_dir_depth"]):
        files = {}
        for name in graph_inputs(settings["graph_type"]):
            try:
                st = (folder / name).stat()
            except FileNotFoundError:
                continue
            files[name] = [st.st_size, st.st_mtime_ns // 1_000_000_000]
        structures[folder.relative_to(dft_root).as_posix()] = files
    return {"version": MANIFEST_VERSION, "settings": settings, "structures": structures}


def _difference(recorded: Mapping, current: Mapping) -> str | None:
    """What changed between two manifests, in a few words; None if nothing. ``inputs_dir`` is not compared."""
    changes = []
    old_settings = {k: v for k, v in recorded.get("settings", {}).items() if k not in _NOT_COMPARED}
    new_settings = {k: v for k, v in current["settings"].items() if k not in _NOT_COMPARED}
    if old_settings != new_settings:
        keys = sorted(k for k in set(old_settings) | set(new_settings) if old_settings.get(k) != new_settings.get(k))
        changes.append(f"graph settings {keys}")
    old, new = recorded.get("structures", {}), current["structures"]
    added, removed = sorted(set(new) - set(old)), sorted(set(old) - set(new))
    changed = sorted(n for n in set(old) & set(new) if old[n] != new[n])
    for what, names in (("added", added), ("removed", removed), ("changed", changed)):
        if names:
            changes.append(f"{len(names)} structures {what} (e.g. {', '.join(names[:3])})")
    return "; ".join(changes) or None


def check_graph(overrides: Mapping, lock_stale_s: float = LOCK_STALE_S) -> tuple[str, str]:
    """``(status, message)``:

    - ``"building"``: a graph job holds the live lock (it may have written the graph file, not its manifest);
    - ``"missing"``: no graph file;
    - ``"interrupted"``: a graph file with the pending marker and no live lock: a publish killed before its
      manifest (round 1's graph job deletes it and builds again);
    - ``"ok"``: it matches its manifest; ``"mismatch"``: the data or the settings changed since it was built;
    - ``"no_manifest"``: a graph file with neither manifest nor marker: built by hand, or before hamilflow kept
      manifests."""
    path = graph_file(overrides)
    holder = lock_holder(_lock_path(path), lock_stale_s)
    if holder is not None and not holder["stale"]:
        return "building", f"{path} is being built ({holder['text']})"
    return _check_files(overrides)


def graph_ready(graph_path) -> bool:
    """The graph file and its manifest are both there: a finished build (``round_flow`` skips the job)."""
    return Path(graph_path).exists() and manifest_path(graph_path).is_file()


def _check_files(overrides: Mapping) -> tuple[str, str]:
    """``check_graph`` without the lock: the graph file against its manifest (or its pending marker)."""
    path = graph_file(overrides)
    if not path.exists():
        return "missing", f"no graph file {path}"
    manifest = manifest_path(path)
    if manifest.is_file():  # a manifest is written only after a complete build
        difference = _difference(json.loads(manifest.read_text()), dataset_manifest(overrides))
        if difference is None:
            return "ok", f"{path} matches the training data"
        return "mismatch", f"{path} was built from other data: {difference}"
    if pending_path(path).exists():
        marker = pending_path(path).read_text().strip()
        return "interrupted", f"{path} is left from a graph publish killed before its manifest ({marker})"
    return "no_manifest", (f"{path} exists without a manifest ({manifest.name}): hamilflow cannot tell which data "
                           "it was built from")


def refusal(status: str, message: str, offer_adopt: bool = True) -> str:
    """The error of a cycle whose existing graph cannot be trusted, with the ways out. Adopting is offered only
    for a graph without manifest (built by hand), never for one a killed build left behind."""
    adopt = " or, if you know it was built from this data, adopt it (adopt_existing_graph=True)" \
        if status == "no_manifest" and offer_adopt else ""
    return (f"{message}. DeepH would train on it as it is. Give this cycle its own data.graph.dataset_name (one "
            f"per AL cycle), or delete the graph file and its manifest to rebuild it{adopt}")


def write_manifest(graph_path, manifest: Mapping) -> Path:
    path = manifest_path(graph_path)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, path)
    return path


def graph_build_toml(overrides: Mapping, work_dir) -> Path:
    """``work_dir/build_graph.toml``: the shared train overrides as a graph-only, CPU run (DeepH user guide
    5.2: ``only_save_graph``, ``device = "cpu"``), the graph stored at the training's precision."""
    settings = graph_settings(overrides)
    data = {**overrides.get("data", {}), "outputs_dir": "./outputs"}
    data["graph"] = {**data.get("graph", {}), "only_save_graph": True}
    system = {**overrides.get("system", {}), "device": "cpu", "float_type": settings["float_type"]}
    graph_overrides = {**overrides, "data": data, "system": system}
    return write_train_toml(graph_overrides, work_dir, filename=GRAPH_TOML)


# ---------------------------------- the lock ----------------------------------


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # someone else's process: alive
        return True
    return True


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return None


def lock_holder(lock: Path, stale_s: float = LOCK_STALE_S) -> dict | None:
    """Who holds the graph lock: ``{"host", "pid", "token", "text", "stale"}``, None without a lock. Stale when
    not touched for ``stale_s`` (the holder's heartbeat stopped: it was killed), or when the holder ran on this
    host and its pid is gone. No flock: it is unreliable on network file systems, across nodes."""
    try:
        text = lock.read_text().strip()
        age = time.time() - lock.stat().st_mtime
    except FileNotFoundError:
        return None
    words = text.split()
    host = words[0] if words else ""
    fields = dict(zip(words[1::2], words[2::2], strict=False))
    try:
        pid = int(fields.get("pid", ""))
    except ValueError:
        pid = None
    stale = age > stale_s or (host == socket.gethostname() and pid is not None and not _pid_alive(pid))
    return {"host": host, "pid": pid, "token": fields.get("token"), "text": text or "?", "stale": stale}


_MUTEX_STALE_S = 60.0  # a takeover takes milliseconds: a mutex this old was left by a killed taker


def _take_over(lock: Path, stale_text: str, token: str) -> bool:
    """Move the stale lock read as ``stale_text`` out of the way; True if this waiter did. The caller then
    creates its own lock with ``O_EXCL`` like any waiter (whoever creates it first is the one holder).

    Only one waiter takes over at a time, under a short mutex (``<lock>.takeover``, ``O_EXCL``): a waiter that
    read the stale lock before another took it over must not move the new holder's lock. Under the mutex the
    lock is read again and moved only if it is still that stale lock: ``rename`` to a name of this waiter's,
    then a check that what was moved is the stale text (if the lock changed in the instant between the read
    and the rename, it is put back with ``link``, which never overwrites a newer lock)."""
    mutex = lock.with_name(f"{lock.name}.takeover")
    try:
        fd = os.open(mutex, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:  # another waiter is taking over; a mutex left by a killed taker is cleared
        with contextlib.suppress(FileNotFoundError):
            if time.time() - mutex.stat().st_mtime > _MUTEX_STALE_S:
                mutex.unlink(missing_ok=True)
        return False
    with os.fdopen(fd, "w") as f:
        f.write(f"{socket.gethostname()} pid {os.getpid()} token {token}\n")
    try:
        if _read(lock) != stale_text:  # released, or taken over already: not the stale lock any more
            return False
        aside = lock.with_name(f"{lock.name}.stale.{token}")
        try:
            os.rename(lock, aside)
        except FileNotFoundError:
            return False
        if _read(aside) == stale_text:
            aside.unlink(missing_ok=True)
            logger.warning(f"graph: took over the stale lock {lock} ({stale_text})")
            return True
        try:
            os.link(aside, lock)  # its holder's lock back, same file, same mtime
        except FileExistsError:
            logger.warning(f"graph: moved a live lock of {lock} aside and could not put it back (a new one exists): "
                           "its holder will find it lost and stop before writing a manifest")
        aside.unlink(missing_ok=True)
        return False
    finally:
        mutex.unlink(missing_ok=True)


class _LockHandle:
    """The lock as its holder sees it: ``owned()`` while the lock file still holds this holder's token. ``proc``:
    the deeph-train run of this holder, terminated by the heartbeat once the lock is lost (it would only waste
    CPU: what it builds is never published)."""

    def __init__(self, lock: Path, token: str):
        self.lock, self.token = lock, token
        self.proc: subprocess.Popen | None = None

    def owned(self) -> bool:
        text = _read(self.lock)
        return text is not None and f"token {self.token}" in text

    def stop_build(self) -> None:
        """SIGTERM to the build's process group, then, if it is still running after ``STOP_GRACE_S``, SIGKILL
        (a command that ignores SIGTERM must not hang the job), and reap it."""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            logger.warning(f"graph: the build (pid {proc.pid}) ignored SIGTERM for {STOP_GRACE_S:g} s: SIGKILL")
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=10)


@contextlib.contextmanager
def _graph_lock(graph_path: Path, wait_s: float | None, poll_s: float, stale_s: float, heartbeat_s: float,
                sleep=time.sleep):
    """One builder of a graph at a time, so that two cycles on the same data do not build it twice: an exclusively
    created lock file next to it, holding the holder's host, pid, a random token and the start time, touched every
    ``heartbeat_s`` by a background thread. Another builder waits while that heartbeat is alive, and takes a stale
    lock over (``lock_holder``: a holder killed by the walltime or a node failure leaves its lock behind) through
    ``_take_over``. The heartbeat and the release only touch the lock while it holds this holder's token; once
    the lock is lost, the heartbeat stops the holder's deeph-train. Correctness does not rest on the lock: see
    ``build_graph``. ``wait_s``: an optional safety cap on the wait (None: none). Yields a ``_LockHandle``."""
    lock = _lock_path(graph_path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(8)
    waited = 0.0
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            holder = lock_holder(lock, stale_s)
            if holder is None:  # released meanwhile
                continue
            if holder["stale"]:
                if _take_over(lock, holder["text"], token):
                    continue  # moved aside: create it now
                pause = min(poll_s, 1.0)  # another waiter is taking over: no busy spin
            else:
                if wait_s is not None and waited >= wait_s:
                    raise TimeoutError(f"{lock} is held ({holder['text']}) and alive for more than {wait_s:.0f} s: if "
                                       "no other graph build runs, delete it and rerun this job") from None
                pause = poll_s
            sleep(pause)
            waited += pause
    with os.fdopen(fd, "w") as f:
        f.write(f"{socket.gethostname()} pid {os.getpid()} token {token} since {time.strftime('%Y-%m-%d_%H:%M:%S')}\n")
    handle = _LockHandle(lock, token)
    done = threading.Event()

    def heartbeat():
        warned = False
        while not done.wait(heartbeat_s):
            if not handle.owned():
                if _read(lock) is not None:  # absent: a takeover in progress may put it back
                    logger.warning(f"graph: the lock {lock} was taken over (heartbeat stalled?): stopping this build")
                    handle.stop_build()
                    return
                continue
            try:
                os.utime(lock)
            except OSError as error:
                if not warned:
                    logger.warning(f"graph: cannot touch the lock {lock} ({error}): it may be taken over as stale")
                    warned = True

    beat = threading.Thread(target=heartbeat, name="graph-lock-heartbeat", daemon=True)
    beat.start()
    try:
        yield handle
    finally:
        done.set()
        beat.join(timeout=5)
        if handle.owned():
            lock.unlink(missing_ok=True)
        else:
            logger.warning(f"graph: the lock {lock} was taken over by another builder: left as it is")


# ---------------------------------- the build ----------------------------------

_BUILD_PREFIX = ".build-"
_OWNER = ".owner"
# deeph-train 1.0.6 ends a graph-only run with this line and then exits with code 1, not 0 (checked on the
# cluster, 2026-12-03, memory and disk mode): together with the graph file it marks a successful build.
_GRAPH_SAVED = "This is an only-save-graph task, the graph is saved at"


def _build_succeeded(returncode: int, output: str, built: Path) -> bool:
    """A graph-only run succeeded: exit 0, or exit 1 after deeph-train's own "graph is saved at `<built>`" line
    (its normal end). The line must name this build's file, so a line of an earlier run in the same log, or
    a crash after the message, is not taken for success: ``built`` must exist in either case."""
    if not built.exists():
        return False
    if returncode == 0:
        return True
    return returncode == 1 and any(_GRAPH_SAVED in line and f"`{built}`" in line for line in output.splitlines())


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def clean_stale_builds(graph_dir, stale_s: float = LOCK_STALE_S) -> list[Path]:
    """Delete the private build folders (``.build-<token>``) of killed builds: older than ``stale_s`` and not
    held by a live lock with their token (their ``.owner`` names the lock). Returns what was deleted."""
    graph_dir = Path(graph_dir)
    removed = []
    if not graph_dir.is_dir():
        return removed
    for folder in sorted(graph_dir.glob(f"{_BUILD_PREFIX}*")):
        owner = _read(folder / _OWNER) or ""
        words = owner.split()
        fields = dict(zip(words[1::2], words[2::2], strict=False))
        try:
            age = time.time() - (folder / _OWNER if (folder / _OWNER).exists() else folder).stat().st_mtime
        except FileNotFoundError:
            continue
        if age <= stale_s:
            continue
        lock = Path(fields["lock"]) if "lock" in fields else None
        holder = lock_holder(lock, stale_s) if lock is not None else None
        if holder is not None and not holder["stale"] and holder["token"] == fields.get("token"):
            continue  # a long build, alive
        logger.warning(f"graph: deleting {folder}, left by a killed build ({owner or 'no owner file'})")
        shutil.rmtree(folder, ignore_errors=True)
        removed.append(folder)
    return removed


def _publish(built: Path, path: Path, handle: _LockHandle, manifest: Mapping) -> None:
    """Move the build's outputs into place, only while the lock is still ours (checked right before). Order: the
    pending marker, the old manifest and outputs away (disk-mode ``.db`` folders included: ``rename`` cannot
    replace a non-empty folder), the disk-mode parts, the ``.pt`` LAST, then the manifest, then the marker away.
    ``rename`` within a file system is atomic, so a published ``.pt`` is always complete; a crash in between
    leaves parts without a ``.pt`` (missing: rebuilt) or a ``.pt`` with the marker and no manifest
    (interrupted: rebuilt, never adopted)."""
    if not handle.owned():
        raise RuntimeError(f"the lock {handle.lock} was taken over while this job built the graph (its heartbeat "
                           "stalled): its build is discarded, the new holder publishes its own")
    pending_path(path).write_text(f"{socket.gethostname()} pid {os.getpid()} token {handle.token} "
                                  f"since {time.strftime('%Y-%m-%d_%H:%M:%S')}\n")
    manifest_path(path).unlink(missing_ok=True)
    for old in _graph_outputs(path):
        _remove(old)
    parts = [p for p in _graph_outputs(built) if p.name != built.name]
    for part in parts:
        os.rename(part, path.parent / part.name)
    os.rename(built, path)
    if not handle.owned():  # lost during the publish: what is in place is found as missing or interrupted
        raise RuntimeError(f"the lock {handle.lock} was taken over during the publish: no manifest written, the "
                           "graph is built again")
    write_manifest(path, manifest)
    pending_path(path).unlink(missing_ok=True)


def build_graph(train_command, overrides: Mapping, work_dir, *, env: Mapping[str, str] | None = None,
                lock_wait_s: float | None = 48 * 3600.0, lock_poll_s: float = 30.0,
                lock_stale_s: float = LOCK_STALE_S, lock_heartbeat_s: float = LOCK_HEARTBEAT_S,
                sleep=time.sleep) -> dict:
    """Build the graph of ``overrides``' training data if it is missing; returns ``{"graph_file", "built"}``. A
    graph that matches its manifest is left alone (another cycle built it); one a killed build left is built
    again; one that does not match, or has no manifest (by hand), raises: the members would train on it.

    The build runs in a private folder ``<inputs_dir>/graph/.build-<token>/`` (its ``dft`` a symlink to the
    real one), never on the published files, and is published by ``_publish`` only while the lock is still
    ours. ``train_command`` (the supervisor's, ``{toml}`` replaced) runs from ``work_dir`` in its own process
    group, in the trainer's clean environment with ``JAX_PLATFORMS=cpu`` (no GPU: JAX's CUDA plugin would log a
    harmless cuInit error otherwise). The manifest records the data as it was when the build started.
    ``lock_wait_s`` only caps a wait for a live holder."""
    path = graph_file(overrides)
    graph_dir = path.parent
    graph_dir.mkdir(parents=True, exist_ok=True)
    clean_stale_builds(graph_dir, lock_stale_s)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    with _graph_lock(path, lock_wait_s, lock_poll_s, lock_stale_s, lock_heartbeat_s, sleep) as handle:
        status, message = _check_files(overrides)  # the lock is ours: only the files matter
        if status == "ok":
            pending_path(path).unlink(missing_ok=True)  # a publish killed after the manifest
            logger.info(f"graph: {message}, nothing to build")
            return {"graph_file": str(path), "built": False}
        if status not in ("missing", "interrupted"):
            raise ValueError(refusal(status, message))
        settings = graph_settings(overrides)
        manifest = {**dataset_manifest(overrides), "build": {
            "token": handle.token, "host": socket.gethostname(), "time": time.strftime("%Y-%m-%d_%H:%M:%S")}}
        tmp = graph_dir / f"{_BUILD_PREFIX}{handle.token}"
        try:
            tmp.mkdir()
            (tmp / _OWNER).write_text(f"{socket.gethostname()} pid {os.getpid()} token {handle.token} "
                                      f"lock {handle.lock} since {time.strftime('%Y-%m-%d_%H:%M:%S')}\n")
            (tmp / "dft").symlink_to(Path(settings["inputs_dir"]) / "dft", target_is_directory=True)
            tmp_overrides = {**overrides, "data": {**overrides.get("data", {}), "inputs_dir": str(tmp)}}
            toml = graph_build_toml(tmp_overrides, work_dir)
            built = graph_file(tmp_overrides)
            command = [part.replace("{toml}", str(toml)) for part in train_command]
            out_path = work_dir / "build_graph.out"
            logger.info(f"graph: building {path} ({len(manifest['structures'])} structures) in {tmp}: {command}")
            run_env = {**clean_env(env), "JAX_PLATFORMS": "cpu"}
            start = out_path.stat().st_size if out_path.exists() else 0  # earlier attempts' lines come before
            with open(out_path, "ab") as out:
                handle.proc = subprocess.Popen(command, cwd=work_dir, env=run_env, stdout=out,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    returncode = handle.proc.wait()
                finally:
                    handle.stop_build()  # never leave it running (an exception, a KeyboardInterrupt)
                    handle.proc = None
            if not handle.owned():
                raise RuntimeError(f"the lock {handle.lock} was taken over while this job built the graph (its "
                                   "heartbeat stalled): its build is discarded, the new holder publishes its own")
            with open(out_path, "rb") as log:
                log.seek(start)
                output = log.read().decode(errors="replace")
            if not _build_succeeded(returncode, output, built):
                tail = output.splitlines()[-20:]
                raise RuntimeError(f"the graph build exited with {returncode} and "
                                   f"{'wrote' if built.exists() else 'did not write'} {built}; last lines of "
                                   f"{out_path}:\n" + "\n".join(tail))
            _publish(built, path, handle, manifest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        logger.info(f"graph: built {path}, manifest {manifest_path(path).name}")
        return {"graph_file": str(path), "built": True}
