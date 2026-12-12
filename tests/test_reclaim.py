"""Tests for in-service batch deletion and space reclamation.

These tests encode the behavioural contract of
:mod:`disk_objectstore.reclaim` for a repository that completed the SHA-256
digest upgrade:

* batch deletion accepts canonical and still-valid legacy keys, de-duplicates
  two keys of the same object, ignores unknown keys and returns the canonical
  keys that were really deleted;
* the batch is atomic: after it commits, plain reads, existence checks and new
  snapshot transactions cannot find the objects through any key, while legacy
  aliases of surviving objects keep working;
* an open snapshot keeps its opening-time listing and can read every object it
  saw for the first time even after the reclaim removed the old packs;
* reclamation really returns disk blocks (the 128 MiB scenario is exercised in
  a scaled-down form with the same accounting inequality), while another
  process keeps writing successfully;
* a process dying at any durability point recovers without resurrecting a
  confirmed deletion, partially applying an unconfirmed one or returning
  truncated object bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from disk_objectstore import Container
from disk_objectstore.exceptions import InconsistentContent, NotExistent
from disk_objectstore.reclaim import ReclamationManager, open_snapshot

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Reclamation relies on POSIX flock/unlink semantics')


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_sha1_repo(path: Path, contents: list[bytes], *, compress: bool = True) -> dict[str, bytes]:
    container = Container(path)
    container.init_container(clear=True, hash_type='sha1')
    mapping = {}
    for data in contents:
        mapping[container.add_object(data)] = data
    container.pack_all_loose(compress=compress, clean_loose_per_pack=True)
    container.close()
    return mapping


def build_sha256_repo(path: Path, contents: list[bytes], *, compress: bool) -> list[str]:
    container = Container(path)
    container.init_container(clear=True, hash_type='sha256')
    keys = [container.add_object(data) for data in contents]
    container.pack_all_loose(compress=compress, clean_loose_per_pack=True)
    container.close()
    return keys


def disk_usage(path: Path) -> int:
    """Real allocated blocks (files unlinked but still open do not count down)."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_blocks * 512
            except FileNotFoundError:
                pass
    return total


CRASH_DRIVER = """
import os, sys
sys.path.insert(0, %r)
from disk_objectstore import Container
from disk_objectstore.reclaim import ReclamationManager
repo, fault, phase = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ['DOS_RECLAIM_FAULT'] = fault
c = Container(repo)
mgr = ReclamationManager(c)
if phase == 'delete':
    mgr.delete_objects(sys.argv[4:])
else:
    mgr.reclaim_space()
c.close()
""" % str(Path(__file__).resolve().parents[1])


def run_crash(tmp_path: Path, repo: Path, fault: str, phase: str, *extra: str) -> int:
    script = tmp_path / 'crash_driver.py'
    script.write_text(CRASH_DRIVER)
    proc = subprocess.run(
        [sys.executable, str(script), str(repo), fault, phase, *extra],
        capture_output=True, text=True, timeout=180, check=False,
    )
    assert proc.returncode == 42, proc.stderr
    return proc.returncode


# --------------------------------------------------------------------- delete


def test_batch_delete_canonical_legacy_dedup_and_unknown(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'obj-%d' % i + os.urandom(2000) for i in range(8)]
    old_map = build_sha1_repo(repo, contents, compress=True)
    container = Container(repo)
    container.upgrade_hash_type()
    mgr = ReclamationManager(container)

    canonical = [sha256(d) for d in contents]
    victims = canonical[:3]
    # Same objects requested again through their legacy keys, plus an unknown key.
    legacy_victims = [sha1(contents[i]) for i in range(3)]
    unknown = 'ab' * 32
    deleted = mgr.delete_objects(victims + legacy_victims + [unknown])

    assert deleted == sorted(victims)
    survivors = set(canonical) - set(victims)

    # Plain Container reads/existence after the batch commit.
    for key in victims:
        assert not container.has_object(key)
        with pytest.raises(NotExistent):
            container.get_object_content(key)
    # Legacy alias of a deleted object is gone, of a survivor still valid.
    assert not container.has_object(sha1(contents[0]))
    survivor_data = contents[3]
    assert container.get_object_content(sha1(survivor_data)) == survivor_data
    assert container.has_object(sha256(survivor_data))

    # A fresh snapshot cannot see the deleted objects through any key.
    txn = mgr.open_snapshot()
    try:
        assert set(txn.list_all_objects()) == survivors
        for key in victims:
            assert not txn.has_object(key)
            assert not txn.has_object(sha1(next(d for d in contents if sha256(d) == key)))
        for data in contents[3:]:
            assert txn.get_object_content(sha256(data)) == data
            assert txn.get_object_content(sha1(data)) == data
    finally:
        txn.close()
    container.close()


def test_empty_delete_and_all_unknown_keys_is_noop(tmp_path):
    repo = tmp_path / 'repo'
    build_sha256_repo(repo, [b'a', b'b'], compress=False)
    container = Container(repo)
    mgr = ReclamationManager(container)
    assert mgr.delete_objects([]) == []
    assert mgr.delete_objects(['ff' * 32, '00' * 32]) == []
    assert container.count_objects().packed == 2
    container.close()


def test_open_snapshot_keeps_deleted_objects_readable(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'frozen-%d' % i + os.urandom(3000) for i in range(5)]
    keys = build_sha256_repo(repo, contents, compress=False)
    container = Container(repo)
    mgr = ReclamationManager(container)

    txn = mgr.open_snapshot()
    victims = keys[:2]
    mgr.delete_objects(victims)

    # The open transaction still sees and reads the deleted objects.
    for key, data in zip(victims, contents[:2]):
        assert txn.has_object(key)
        assert txn.get_object_content(key) == data
    # A later transaction does not.
    txn2 = mgr.open_snapshot()
    try:
        assert all(not txn2.has_object(k) for k in victims)
        with pytest.raises(NotExistent):
            txn2.get_object_content(victims[0])
    finally:
        txn2.close()
    txn.close()
    container.close()


def test_delete_requires_sha256_upgraded_repository(tmp_path):
    repo = tmp_path / 'repo'
    build_sha1_repo(repo, [b'legacy-only'], compress=False)
    container = Container(repo)
    with pytest.raises(Exception):
        ReclamationManager(container).delete_objects([sha1(b'legacy-only')])
    container.close()


# -------------------------------------------------------------------- reclaim


def test_reclaim_releases_space_while_snapshots_stay_readable(tmp_path):
    """Scaled analogue of the 128 MiB requirement.

    The big incompressible blobs are written *after* snapshot A opens and are
    batch-deleted *before* snapshot B opens, so no transaction pins them; only
    a few small objects have to be retained for the open snapshots.
    """
    repo = tmp_path / 'repo'
    blob = 1024 * 1024
    n_blob = 6  # 6 MiB of unretained temporary data
    small = [b'keep-%d' % i + os.urandom(2000) for i in range(6)]
    a_only = [b'a-only-%d' % i + os.urandom(1500) for i in range(3)]

    container = Container(repo)
    container.init_container(clear=True, hash_type='sha256')
    for data in small + a_only:
        container.add_object(data)
    container.pack_all_loose(compress=False, clean_loose_per_pack=True)
    mgr = ReclamationManager(container)

    txn_a = mgr.open_snapshot()  # reviewer transaction, stays open

    temp_data = [os.urandom(blob) for _ in range(n_blob)]
    temp_keys = []
    for data in temp_data:
        temp_keys.append(container.add_object(data))
    container.pack_all_loose(compress=False, clean_loose_per_pack=True)
    assert not txn_a.has_object(temp_keys[0])  # A's listing is frozen

    a_only_keys = [sha256(d) for d in a_only]
    deleted = mgr.delete_objects(temp_keys + a_only_keys)
    assert sorted(deleted) == sorted(temp_keys + a_only_keys)

    txn_b = mgr.open_snapshot()  # new transaction, opened after the deletion
    try:
        assert set(txn_b.list_all_objects()) == {sha256(d) for d in small}

        before = disk_usage(repo)
        result = mgr.reclaim_space()
        after = disk_usage(repo)
        released = before - after

        # Neither snapshot was closed; both remain fully functional.
        for data in small:
            assert txn_a.get_object_content(sha256(data)) == data
            assert txn_b.get_object_content(sha256(data)) == data
        # A can still read the small objects deleted in the batch...
        for data in a_only:
            assert txn_a.get_object_content(sha256(data)) == data
        # ...and the big temp blobs it had never pinned are gone for everyone.
        for key in temp_keys:
            assert not container.has_object(key)
            assert not txn_b.has_object(key)

        # The retained footprint is tiny, so most of the 6 MiB must be freed.
        # In the stated scenario the same inequality yields >= 96 of 128 MiB.
        assert released >= blob * n_blob * 9 // 10, (before, after, result)
        assert result.retained_objects  # the snapshots did pin something
    finally:
        txn_b.close()
        txn_a.close()
    container.close()


def test_first_read_after_reclaim_uses_retention_copy(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'late-read-%d' % i + os.urandom(4000) for i in range(4)]
    keys = build_sha256_repo(repo, contents, compress=True)
    container = Container(repo)
    mgr = ReclamationManager(container)
    txn = mgr.open_snapshot()
    mgr.delete_objects(keys[:2])
    mgr.reclaim_space()
    # No read happened on the snapshot before the reclaim finished.
    for key, data in zip(keys[:2], contents[:2]):
        assert txn.get_object_content(key) == data  # first read, from retention
    txn.close()
    container.close()


def test_reclaim_preserves_survivor_legacy_aliases(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'alias-%d' % i + os.urandom(2000) for i in range(4)]
    build_sha1_repo(repo, contents, compress=True)
    container = Container(repo)
    container.upgrade_hash_type()
    mgr = ReclamationManager(container)
    victim = sha256(contents[0])
    mgr.delete_objects([victim])
    mgr.reclaim_space()
    for data in contents[1:]:
        assert container.get_object_content(sha1(data)) == data
        assert container.get_object_content(sha256(data)) == data
    with pytest.raises(NotExistent):
        container.get_object_content(sha1(contents[0]))
    container.close()


def test_prune_retention_after_snapshot_close(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'prune-%d' % i + os.urandom(3000) for i in range(3)]
    keys = build_sha256_repo(repo, contents, compress=False)
    container = Container(repo)
    mgr = ReclamationManager(container)
    txn = mgr.open_snapshot()
    mgr.delete_objects(keys)
    mgr.reclaim_space()
    assert any(mgr.retention_dir.iterdir())
    txn.close()
    removed = mgr.prune_retention()
    assert removed
    assert not [p for p in mgr.retention_dir.iterdir() if not p.name.endswith('.lock')]
    container.close()


def test_loose_only_deleted_object_survives_for_open_snapshot(tmp_path):
    repo = tmp_path / 'repo'
    container = Container(repo)
    container.init_container(clear=True, hash_type='sha256')
    loose_data = b'loose-only' * 100
    loose_key = container.add_object(loose_data)  # never packed
    packed_data = b'packed' * 500
    packed_key = container.add_object(packed_data)
    container.pack_all_loose(compress=True, clean_loose_per_pack=False)
    mgr = ReclamationManager(container)
    txn = mgr.open_snapshot()
    mgr.delete_objects([loose_key, packed_key])
    # Readable from the staging area before the reclaim...
    assert txn.get_object_content(loose_key) == loose_data
    mgr.reclaim_space()
    # ...and from a retention pack afterwards.
    assert txn.get_object_content(loose_key) == loose_data
    assert txn.get_object_content(packed_key) == packed_data
    assert not container.has_object(loose_key)
    txn.close()
    container.close()


# ------------------------------------------------------------- concurrency


WRITER_SCRIPT = """
import json, os, sys, time
sys.path.insert(0, %r)
from disk_objectstore import Container
repo, count, delay = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
c = Container(repo)
written = []
for i in range(count):
    data = ('concurrent-%%d-' %% i).encode() + os.urandom(8000)
    key = c.add_object(data)
    c.pack_all_loose(compress=False, clean_loose_per_pack=True)
    assert c.get_object_content(key) == data
    written.append(key)
    time.sleep(delay)
c.close()
print(json.dumps(written))
""" % str(Path(__file__).resolve().parents[1])


def test_concurrent_writer_during_reclaim(tmp_path):
    repo = tmp_path / 'repo'
    script = tmp_path / 'writer.py'
    script.write_text(WRITER_SCRIPT)
    container = Container(repo)
    container.init_container(clear=True, hash_type='sha256')
    base = [b'base-%d' % i + os.urandom(4000) for i in range(6)]
    base_keys = [container.add_object(d) for d in base]
    big = [os.urandom(256 * 1024) for _ in range(6)]
    big_keys = [container.add_object(d) for d in big]
    container.pack_all_loose(compress=False, clean_loose_per_pack=True)
    mgr = ReclamationManager(container)
    txn = mgr.open_snapshot()
    mgr.delete_objects(big_keys)

    proc = subprocess.Popen(
        [sys.executable, str(script), str(repo), '6', '0.15'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    time.sleep(0.3)
    mgr.reclaim_space()
    stdout, stderr = proc.communicate(timeout=120)
    assert proc.returncode == 0, stderr
    concurrent_keys = json.loads(stdout.strip().splitlines()[-1])

    for key in concurrent_keys:  # confirmed writes stay readable
        assert container.has_object(key)
        assert sha256(container.get_object_content(key)) == key
    for key, data in zip(base_keys, base):  # survivors intact
        assert container.get_object_content(key) == data
        assert txn.get_object_content(key) == data
    for key, data in zip(big_keys, big):  # open snapshot keeps deleted bytes
        assert txn.get_object_content(key) == data
    txn.close()

    container.close()
    reopened = Container(repo)
    for key in concurrent_keys:
        assert reopened.has_object(key)
    reopened.close()


def test_heavy_concurrent_writer_never_sees_instant_lock(tmp_path):
    """High-volume cross-process writes during a large reclaim must succeed.

    This exercises the WAL auto-checkpoint race: with many small commits the
    writer can grow the WAL past its auto-checkpoint threshold while the
    reclaim holds a write lock. The reclaim keeps its catalog connection
    short-lived and runs a passive checkpoint before the switch, so the writer
    never receives an immediate ``database is locked``.
    """
    repo = tmp_path / 'repo'
    script = tmp_path / 'writer.py'
    script.write_text(WRITER_SCRIPT)
    container = Container(repo)
    container.init_container(clear=True, hash_type='sha256')
    keeps = [os.urandom(128 * 1024) for _ in range(8)]
    keep_keys = [container.add_object(d) for d in keeps]
    # A large temporary payload (16 MiB) packed together with the keeps.
    temps = []
    for _ in range(16):
        blob = os.urandom(1024 * 1024)
        temps.append((container.add_object(blob), blob))
    container.pack_all_loose(compress=False, clean_loose_per_pack=True)
    mgr = ReclamationManager(container)
    # A opens before the temp data is conceptually relevant; here the temps
    # already exist, but deletion removes them and only the keeps are retained.
    txn = mgr.open_snapshot()
    mgr.delete_objects([k for k, _ in temps])
    proc = subprocess.Popen(
        [sys.executable, str(script), str(repo), '96', '0.02'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    time.sleep(0.2)
    mgr.reclaim_space()
    stdout, stderr = proc.communicate(timeout=300)
    assert proc.returncode == 0, stderr
    concurrent_keys = json.loads(stdout.strip().splitlines()[-1])
    assert len(concurrent_keys) == 96
    for key in concurrent_keys:
        assert sha256(container.get_object_content(key)) == key
    for key, data in zip(keep_keys, keeps):
        assert txn.get_object_content(key) == data
    txn.close()
    container.close()


def test_two_managers_are_serialised_by_flock(tmp_path):
    repo = tmp_path / 'repo'
    build_sha256_repo(repo, [b'x' * 4000], compress=False)
    container = Container(repo)
    mgr1 = ReclamationManager(container)
    mgr2 = ReclamationManager(container)
    entered = threading.Event()
    release = threading.Event()

    def hold_lock():
        with mgr1._operation_lock():
            entered.set()
            release.wait(timeout=30)

    thread = threading.Thread(target=hold_lock, daemon=True)
    thread.start()
    assert entered.wait(timeout=30)
    try:
        # A second operation blocks until the first one releases the flock.
        start = time.monotonic()

        def delayed():
            with mgr2._operation_lock():
                pass

        waiter = threading.Thread(target=delayed, daemon=True)
        waiter.start()
        time.sleep(0.5)
        assert waiter.is_alive()
        release.set()
        waiter.join(timeout=30)
        assert not waiter.is_alive()
        assert time.monotonic() - start >= 0.4
    finally:
        release.set()
        thread.join(timeout=30)
    container.close()


# ------------------------------------------------------------- crash safety


@pytest.mark.parametrize(
    'fault,phase',
    [
        ('delete_after_wal', 'delete'),
        ('delete_after_commit', 'delete'),
        ('reclaim_after_pack', 'reclaim'),
        ('reclaim_after_wal', 'reclaim'),
        ('reclaim_after_commit', 'reclaim'),
    ],
)
def test_crash_at_each_durability_point_recovers(tmp_path, fault, phase):
    repo = tmp_path / 'repo'
    contents = [b'crash-%d' % i + os.urandom(4000) for i in range(4)]
    keys = build_sha256_repo(repo, contents, compress=False)
    victim = keys[0]

    if phase == 'delete':
        run_crash(tmp_path, repo, fault, 'delete', victim)
        container = Container(repo)
        mgr = ReclamationManager(container)
        mgr.recover()
        if fault == 'delete_after_wal':
            # No complete commit basis: deletion not applied, object complete.
            assert container.has_object(victim)
            assert container.get_object_content(victim) == contents[0]
            # Retrying the operation now succeeds atomically.
            assert mgr.delete_objects([victim]) == [victim]
            assert not container.has_object(victim)
        else:
            # Confirmed deletion can never be rolled back.
            assert not container.has_object(victim)
        for data in contents[1:]:
            assert container.get_object_content(sha256(data)) == data
        container.close()
        return

    # Reclaim faults: delete first, then crash inside the reclaim.
    container = Container(repo)
    mgr = ReclamationManager(container)
    txn = mgr.open_snapshot()
    mgr.delete_objects([victim])
    container.close()
    run_crash(tmp_path, repo, fault, 'reclaim')

    reopened = Container(repo)
    mgr = ReclamationManager(reopened)
    mgr.recover()
    # Surviving objects always remain complete and hash-verified.
    for data in contents[1:]:
        assert reopened.get_object_content(sha256(data)) == data
    assert not reopened.has_object(victim)
    if fault == 'reclaim_after_commit':
        # The other process's open transaction can still finish its reads,
        # including the object deleted in the batch.
        assert txn.get_object_content(victim) == contents[0]
    txn.close()
    # Reclamation can continue afterwards.
    mgr.reclaim_space()
    for data in contents[1:]:
        assert reopened.get_object_content(sha256(data)) == data
    reopened.close()


def test_truncated_retention_copy_is_rejected_not_returned(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'verify-%d' % i + os.urandom(4000) for i in range(2)]
    keys = build_sha256_repo(repo, contents, compress=False)
    container = Container(repo)
    mgr = ReclamationManager(container)
    txn = mgr.open_snapshot()
    mgr.delete_objects(keys)
    mgr.reclaim_space()
    # Corrupt a retention pack: torn bytes must never look like object content.
    retention_files = [p for p in mgr.retention_dir.iterdir() if not p.name.endswith('.lock')]
    assert retention_files
    for target in retention_files:
        with open(target, 'r+b') as handle:
            handle.truncate(1)  # every segment in this pack is now torn
    for key in keys:
        with pytest.raises(InconsistentContent):
            txn.get_object_content(key)
    txn.close()
    container.close()


def test_reopen_recovers_orphan_generation_pack(tmp_path):
    repo = tmp_path / 'repo'
    keys = build_sha256_repo(repo, [b'orphan' * 1000, b'survive' * 1000], compress=False)
    container = Container(repo)
    mgr = ReclamationManager(container)
    mgr.delete_objects([keys[0]])
    run_crash(tmp_path, repo, 'reclaim_after_pack', 'reclaim')
    report = mgr.recover()
    assert any(item['kind'] in ('orphan_generation_pack', 'orphan_pack') for item in report['recovered'])
    assert container.get_object_content(keys[1]) == b'survive' * 1000
    assert not container.has_object(keys[0])
    container.close()


def test_open_snapshot_helper_and_container_facade(tmp_path):
    repo = tmp_path / 'repo'
    build_sha256_repo(repo, [b'facade'], compress=False)
    container = Container(repo)
    txn = open_snapshot(container)
    try:
        assert len(txn) == 1
    finally:
        txn.close()
    key = sha256(b'facade')
    assert container.delete_objects_batch([key]) == [key]
    result = container.reclaim_space()
    assert result.batch_id
    assert not container.has_object(key)
    container.close()
