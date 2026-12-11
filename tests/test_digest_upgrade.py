"""Tests for the SHA-1 -> SHA-256 digest upgrade and snapshot read transactions.

These tests encode the behavioural contract of the upgrade entry point added
to :class:`disk_objectstore.Container`:

* every object becomes readable by its full-content SHA-256 key while the
  original SHA-1 key keeps resolving to the same bytes (also after reopen);
* listing switches atomically from SHA-1 keys to one SHA-256 key per object;
* writes after the upgrade return SHA-256 keys and never gain a SHA-1 key;
* :class:`~disk_objectstore.digest_upgrade.ReadTransaction` pins a complete
  point-in-time listing and stays valid while other processes write/pack and
  while the upgrade completes;
* a torn upgrade WAL record or an unindexed truncated pack tail is recovered
  safely and the upgrade can be resumed.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from disk_objectstore import Container, ReadTransaction, upgrade_container
from disk_objectstore.digest_upgrade import WAL_FILENAME, UpgradeWAL
from disk_objectstore.exceptions import NotExistent

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Linux/POSIX upgrade tests')


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_sha1_repo(
    path: Path, contents: list[bytes], *, compress: bool = True, clean: bool = True, prefix_len: int = 2
) -> dict[str, bytes]:
    container = Container(path)
    container.init_container(clear=True, hash_type='sha1', loose_prefix_len=prefix_len)
    mapping: dict[str, bytes] = {}
    for data in contents:
        key = container.add_object(data)
        assert key == sha1(data)
        mapping[key] = data
    container.pack_all_loose(compress=compress, clean_loose_per_pack=clean)
    container.close()
    return mapping


WORKER_SCRIPT = """
import json, sys
from disk_objectstore import Container
repo, content_path = sys.argv[1], sys.argv[2]
clean = '--clean' in sys.argv
content = open(content_path, 'rb').read()
c = Container(repo)
key = c.add_object(content)
c.pack_all_loose(compress=False, clean_loose_per_pack=clean)
assert c.get_object_content(key) == content
counts = c.count_objects()
c.close()
print(json.dumps({'key': key, 'loose': counts['loose']}))
"""

UPGRADE_SCRIPT = """
import json, sys
from disk_objectstore import Container
c = Container(sys.argv[1])
res = c.upgrade_hash_type()
print(json.dumps({'count': len(res), 'already': res.already_upgraded, 'mapping': dict(res)}))
c.close()
"""


def write_helper(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body, encoding='utf-8')
    return path


def run_worker(tmp_path: Path, repo: Path, content: bytes, *, clean: bool = True) -> dict:
    script = write_helper(tmp_path, 'worker.py', WORKER_SCRIPT)
    content_path = tmp_path / 'new-content.bin'
    content_path.write_bytes(content)
    proc = subprocess.run(
        [sys.executable, str(script), str(repo), str(content_path), *(['--clean'] if clean else [])],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_upgrade_subprocess(tmp_path: Path, repo: Path) -> dict:
    script = write_helper(tmp_path, 'upgrade.py', UPGRADE_SCRIPT)
    proc = subprocess.run(
        [sys.executable, str(script), str(repo)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_upgrade_basic_aliases_streaming_and_batch(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'hello', b'x' * 100_000, os.urandom(4096), b'', b'compressible-' + b'q' * 8000]
    old_map = build_sha1_repo(repo, contents, compress=True, clean=True)

    container = Container(repo)
    assert all(len(k) == 40 for k in container.list_all_objects())
    result = container.upgrade_hash_type()
    container.close()

    assert len(result) == len(contents)
    reopened = Container(repo)
    listing = set(reopened.list_all_objects())
    expected = {sha256(data) for data in contents}
    assert listing == expected
    assert all(len(k) == 64 for k in listing)

    for old_key, data in old_map.items():
        new_key = sha256(data)
        assert result[old_key] == new_key
        assert reopened.has_object(old_key)
        assert reopened.has_object(new_key)
        assert reopened.get_object_content(old_key) == data
        assert reopened.get_object_content(new_key) == data
        # Streaming read in chunks.
        with reopened.get_object_stream(old_key) as stream:
            chunks = []
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                chunks.append(chunk)
            assert b''.join(chunks) == data
        assert reopened.get_object_meta(old_key).size == len(data)

    # Batch read of the two keys of the same object returns both requested keys.
    old_key = next(iter(old_map))
    data = old_map[old_key]
    new_key = sha256(data)
    batch = reopened.get_objects_content([old_key, new_key])
    assert set(batch) == {old_key, new_key}
    assert batch[old_key] == data and batch[new_key] == data
    assert reopened.has_objects([old_key, new_key, '0' * 40]) == [True, True, False]
    reopened.close()

    # Durable across another reopen.
    again = Container(repo)
    assert again.get_object_content(old_key) == data
    again.close()


def test_upgrade_with_flat_loose_prefix_and_loose_only_objects(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'flat-loose-one', b'flat-loose-two' + os.urandom(100)]
    old_map = build_sha1_repo(repo, contents, compress=False, clean=False, prefix_len=0)
    # The setup packed them but kept loose copies; add one loose-only object.
    loose_only = b'only-ever-loose'
    container = Container(repo)
    assert container.add_object(loose_only) == sha1(loose_only)
    container.close()

    result = upgrade_container(repo)
    assert result[sha1(loose_only)] == sha256(loose_only)

    reopened = Container(repo)
    expected = {sha256(d) for d in contents + [loose_only]}
    assert set(reopened.list_all_objects()) == expected
    for old_key, data in list(old_map.items()) + [(sha1(loose_only), loose_only)]:
        assert reopened.get_object_content(old_key) == data
        assert reopened.get_object_content(sha256(data)) == data
    reopened.close()


def test_post_upgrade_writes_return_sha256_and_have_no_sha1(tmp_path):
    repo = tmp_path / 'repo'
    data = b'pre-existing-content' * 50
    old_map = build_sha1_repo(repo, [data], compress=False)
    old_key = next(iter(old_map))

    container = Container(repo)
    container.upgrade_hash_type()
    # Re-writing content that existed before upgrade is the same canonical object.
    assert container.add_object(data) == sha256(data)
    # First write after upgrade: SHA-256 key only.
    fresh = b'brand-new-after-upgrade-' + os.urandom(500)
    fresh_key = container.add_object(fresh)
    assert fresh_key == sha256(fresh)
    assert container.has_object(fresh_key)
    assert not container.has_object(sha1(fresh))
    metas = dict(container.get_objects_meta([sha1(fresh), fresh_key], skip_if_missing=False))
    assert metas[sha1(fresh)].type.name == 'MISSING'
    assert metas[fresh_key].type is not None
    container.close()

    reopened = Container(repo)
    assert reopened.get_object_content(fresh_key) == fresh
    assert not reopened.has_object(sha1(fresh))
    assert reopened.get_object_content(old_key) == data
    reopened.close()


def test_reviewer_transactions_see_frozen_point_in_time(tmp_path):
    repo = tmp_path / 'repo'
    rng = random.Random(2024)
    old_contents = [b'reviewer-old-%d-' % i + bytes(rng.randrange(256) for _ in range(3000)) for i in range(10)]
    old_contents.append(b'')
    old_map = build_sha1_repo(repo, old_contents, compress=True, clean=True)
    old_keys = set(old_map)

    main = Container(repo)
    ready = threading.Event()
    release = threading.Event()
    outcome: dict = {}

    def callback(action, value):
        if action == 'init':
            ready.set()
            assert release.wait(timeout=60)

    def run_upgrade_thread():
        upg = Container(repo)
        try:
            outcome['result'] = upg.upgrade_hash_type(callback=callback, settle_rounds=2, settle_interval=0.05)
        except BaseException as exc:
            outcome['error'] = repr(exc)
        finally:
            upg.close()

    thread = threading.Thread(target=run_upgrade_thread, daemon=True)
    thread.start()
    assert ready.wait(timeout=60)

    # Transaction 1: before the new object is written.
    txn1 = main.read_transaction()
    assert set(txn1.list_all_objects()) == old_keys

    # Another process writes + packs the new object during the upgrade.
    new_content = b'reviewer-new-' + os.urandom(12000)
    new_old_key = sha1(new_content)
    worker = run_worker(tmp_path, repo, new_content, clean=True)
    assert worker['key'] == new_old_key
    assert worker['loose'] == 0

    # Transaction 2: after the write, before the upgrade commits.
    txn2 = main.read_transaction()
    assert set(txn2.list_all_objects()) == old_keys | {new_old_key}
    assert txn2.era == 'sha1'

    release.set()
    thread.join(timeout=120)
    assert not thread.is_alive()
    assert 'error' not in outcome, outcome.get('error')
    result = outcome['result']
    assert result[new_old_key] == sha256(new_content)

    # Deferred reads after pack + upgrade finished; transactions never closed.
    assert txn1.has_object(new_old_key) is False
    with pytest.raises(NotExistent):
        txn1.get_object_content(new_old_key)
    assert set(txn1.list_all_objects()) == old_keys
    for old_key, data in list(old_map.items())[:3]:
        assert txn1.get_object_content(old_key) == data

    assert txn2.has_object(new_old_key) is True
    assert txn2.get_object_content(new_old_key) == new_content
    with txn2.get_object_stream(new_old_key) as stream:
        assert stream.read() == new_content
    assert set(txn2.list_all_objects()) == old_keys | {new_old_key}
    # Batch streaming through the transaction returns the requested key; each
    # stream is read while iterating (same lifecycle as Container's API).
    seen_batch = []
    with txn2.get_objects_stream_and_meta([new_old_key]) as triplets:
        for key, stream, _meta in triplets:
            seen_batch.append(key)
            assert stream.read() == new_content
    assert seen_batch == [new_old_key]

    txn1.close()
    txn2.close()
    main.close()

    final = Container(repo)
    expected = {sha256(d) for d in old_contents + [new_content]}
    assert set(final.list_all_objects()) == expected
    assert final.get_object_content(new_old_key) == new_content
    final.close()


def test_read_transaction_context_manager_and_missing(tmp_path):
    repo = tmp_path / 'repo'
    data = b'txn-context-data' * 100
    old_map = build_sha1_repo(repo, [data], compress=False)
    old_key = next(iter(old_map))

    container = Container(repo)
    container.upgrade_hash_type()
    with container.read_transaction() as txn:
        assert isinstance(txn, ReadTransaction)
        assert txn.era == 'sha256'
        assert txn.get_object_content(sha256(data)) == data
        assert txn.has_object(sha256(data))
        assert not txn.has_object(sha1(data))  # new-era snapshot lists canonical only
        with pytest.raises(NotExistent):
            txn.get_object_content(old_key)
        contents = txn.get_objects_content([sha256(data), 'a' * 64], skip_if_missing=False)
        assert contents[sha256(data)] == data and contents['a' * 64] is None
    container.close()


def test_torn_wal_tail_is_ignored_and_recovery_commits(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'wal-' + bytes([i]) * 2000 for i in range(6)]
    build_sha1_repo(repo, contents, compress=False, clean=True)

    container = Container(repo)
    container.upgrade_hash_type()
    container.close()

    wal_path = repo / WAL_FILENAME
    valid_len = wal_path.stat().st_size
    with open(wal_path, 'ab') as handle:
        handle.write(b'DUW1\x02\x00\x00\x00\x10{"kind":"commit')  # truncated frame
    records, end, torn = UpgradeWAL(wal_path).read_records()
    assert torn and end == valid_len and records

    container = Container(repo)
    report = container.recover_upgrade()
    assert report.status == 'committed' and report.wal_tail_truncated
    assert UpgradeWAL(wal_path).read_records()[2] is False
    assert set(container.list_all_objects()) == {sha256(d) for d in contents}
    container.close()


def test_truncated_pack_tail_not_readable_and_packing_continues(tmp_path):
    repo = tmp_path / 'repo'
    contents = [b'pack-tail-%d-' % i + os.urandom(2000) for i in range(6)]
    old_map = build_sha1_repo(repo, contents, compress=False, clean=True)

    # Complete the upgrade first so the repository is in the SHA-256 era.
    upgraded = Container(repo)
    upgraded.upgrade_hash_type()
    upgraded.close()

    pack_path = repo / 'packs' / '0'
    indexed_end = pack_path.stat().st_size
    with open(pack_path, 'ab') as handle:
        handle.write(b'PARTIAL-UNINDEXED-TAIL' * 50)
        handle.flush()
        os.fsync(handle.fileno())

    container = Container(repo)
    report = container.recover_upgrade()
    assert report.status == 'committed'
    assert 0 in report.pack_tails_repaired
    assert pack_path.stat().st_size == indexed_end
    for old_key, data in old_map.items():
        assert container.get_object_content(old_key) == data
        assert container.get_object_content(sha256(data)) == data
    new_data = b'after-repair-' + os.urandom(3000)
    new_key = container.add_object(new_data)
    assert new_key == sha256(new_data)  # repo is already SHA-256
    container.pack_all_loose(clean_loose_per_pack=True)
    assert container.get_object_content(new_key) == new_data
    container.close()


def test_killed_upgrade_recovers_and_completes(tmp_path):
    repo = tmp_path / 'repo'
    rng = random.Random(5)
    contents = [bytes(rng.randrange(256) for _ in range(15000)) for _ in range(40)]
    old_map = build_sha1_repo(repo, contents, compress=False, clean=True)

    script = write_helper(tmp_path, 'kill_upgrade.py', UPGRADE_SCRIPT)
    proc = subprocess.Popen(
        [sys.executable, str(script), str(repo)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.15)
    if proc.poll() is None:
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=10)
    else:
        proc.communicate(timeout=60)

    container = Container(repo)
    for old_key, data in list(old_map.items())[:4]:
        assert container.get_object_content(old_key) == data
    report = container.recover_upgrade()
    assert report.status in ('old', 'committed')
    if report.status == 'old':
        assert set(container.list_all_objects()) == set(old_map)
    container.close()

    payload = run_upgrade_subprocess(tmp_path, repo)
    assert len(payload['mapping']) >= len(contents)
    reopened = Container(repo)
    assert set(reopened.list_all_objects()) == {sha256(d) for d in contents}
    for old_key, data in old_map.items():
        assert reopened.get_object_content(old_key) == data
    reopened.close()
