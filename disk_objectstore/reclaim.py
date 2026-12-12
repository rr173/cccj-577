"""In-service batch deletion and space reclamation for a SHA-256-upgraded
:class:`~disk_objectstore.Container`.

The regular :meth:`Container.delete_objects` only performs a *soft* delete of
packed objects (the SQLite row is removed but the bytes keep occupying pack
files) and :meth:`Container.repack` requires exclusive access to the
repository.  This module instead provides operations that run while reviewer
processes keep read transactions open:

* :meth:`ReclamationManager.delete_objects` -- an atomic batch deletion that
  accepts both canonical SHA-256 keys and the still-valid legacy (e.g. SHA-1)
  keys.  Two keys pointing at the same object delete it exactly once and keys
  that do not exist never affect the other objects.  The deletion becomes
  visible as one transaction; afterwards the object (under any of its keys) is
  invisible to plain reads, existence checks and freshly opened transactions.

* :meth:`ReclamationManager.reclaim_space` -- rebuilds the pack files so that
  bytes deleted from the listing are actually returned to the file system,
  *without* invalidating read transactions that are still open.  Objects still
  pinned by an open snapshot are copied into dedicated retention packs first,
  so the old packs can be unlinked (releasing their disk blocks) while the
  snapshot keeps returning the full content.

* :class:`SnapshotReadTransaction` / :func:`open_snapshot` -- a read
  transaction that materialises its listing at open time (both canonical
  keys and the legacy aliases valid at that moment) and whose pinned object
  set is registered in a small on-disk state database.  The reclaimer consults
  that database, so a transaction living in another process is honoured.

Crash safety
------------

Every batch mutation is made durable in this order: (1) new data files are
written, flushed and ``fsync``-ed; (2) a framed, CRC-checked WAL entry
containing the full intent is appended and fsynced; (3) the authoritative
atomic SQLite commit is performed.  On reopening, recovery trusts only
*complete* commit bases: a torn WAL tail is discarded and a batch without a
complete basis is never applied partially.  Confirmed deletions can never come
back and surviving objects always keep at least one complete, hash-verified
copy.  Content returned to any reader is verified against the SHA-256 key, so
truncated/torn bytes can never be mistaken for an object.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sqlite3
import struct
import time
import uuid
import zlib
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .exceptions import InconsistentContent, ModificationNotAllowed, NotExistent
from .utils import PackedObjectReader, get_hash_cls

if TYPE_CHECKING:
    from .container import Container

#: Name of the sub-folder (inside the container) holding all reclamation data.
RECLAIM_DIRNAME = 'reclaim'
#: Name of the state database (snapshot registry, retained locations, journal).
STATE_DB_FILENAME = 'reclaim-state.db'
#: Name of the framed write-ahead log.
WAL_FILENAME = 'reclaim.wal'
#: Name of the advisory lock serialising delete/reclaim operations.
LOCK_FILENAME = 'reclaim.lock'
#: Sub-folder holding the retention packs built by the reclaimer.
RETENTION_DIRNAME = 'retention'
#: Sub-folder holding the new-generation packs built by the reclaimer.  These
#: use negative pack ids in a dedicated directory so they can never collide
#: with a pack that a concurrent Container writer creates under ``packs/``.
GENERATION_DIRNAME = 'generation'
#: Sub-folder holding temporary, crash-recoverable staging files.
TEMP_DIRNAME = 'tmp'
#: Sub-folder holding materialised snapshot manifests.
SNAPSHOTS_DIRNAME = 'snapshots'

#: WAL frame magic ("Disk Objectstore Reclaim WAL" version 1).
_WAL_MAGIC = b'DOR1'
_WAL_RECORD_DELETE = 1
_WAL_RECORD_RECLAIM = 2
_WAL_RECORD_SNAPSHOT = 3

#: Prefix of reclamation pack ids (negative so they can never collide with the
#: non-negative pack ids used by the Container, nor with its repack id ``-1``).
#: Generation packs occupy ``[-2999, -2000)`` and retention packs
#: ``[-1000 ...]`` downward, keeping two disjoint negative ranges.
_RETENTION_PACK_ID_START = -1000
_GENERATION_PACK_ID_START = -2000
_GENERATION_PACK_ID_FLOOR = -2999

#: SQLite busy timeout (seconds) for all auxiliary connections.
_DB_BUSY_TIMEOUT = 30.0

#: Environment variable that, when set to a fault name, makes the process
#: ``os._exit`` at the corresponding crash point (used by the test-suite).
_FAULT_ENV_VAR = 'DOS_RECLAIM_FAULT'

# Known fault-injection points (documented for tests; see ``_maybe_fault``).
_FAULTS = frozenset(
    {
        'delete_after_wal',  # WAL durable, catalog commit not done
        'delete_after_commit',  # commit durable, post-commit cleanup not done
        'reclaim_after_pack',  # retention pack written, nothing committed
        'reclaim_after_wal',  # reclaim WAL durable, catalog commit not done
        'reclaim_after_commit',  # catalog switched, old packs not yet unlinked
    }
)


def _maybe_fault(name: str) -> None:
    """Crash on purpose when the matching fault was requested via env var.

    ``os._exit`` bypasses Python finalisers and emulates a hard process kill;
    the next process opening the container runs recovery.
    """
    if name not in _FAULTS:  # defensive: keep the documented set authoritative
        return
    if os.environ.get(_FAULT_ENV_VAR) == name:
        os._exit(42)  # pragma: no cover - only exercised in subprocess tests


def _fsync_dir(path: Path) -> None:
    """Fsync a directory so that unlinks/renames inside it are durable."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _durable_write(path: Path, data: bytes) -> None:
    """Write ``data`` to a fresh file, fsync it, then atomically rename it."""
    tmp = path.with_name(path.name + f'.tmp-{uuid.uuid4().hex}')
    with open(tmp, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


class ReclaimWAL:
    """Framed, CRC-checked append-only log for delete/reclaim batches.

    Frame layout (big-endian)::

        magic(4)=b'DOR1' | type(1) | payload_len(4) | payload(JSON) | crc32(4)

    A process killed while appending may leave a truncated or corrupt tail;
    :meth:`read_records` stops at the first invalid frame and reports how many
    bytes are valid, so the tail can be discarded.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append_record(self, record_type: int, payload: dict[str, Any]) -> None:
        payload_bytes = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
        header = struct.pack('>BI', record_type, len(payload_bytes))
        crc = zlib.crc32(header + payload_bytes) & 0xFFFFFFFF
        frame = _WAL_MAGIC + header + payload_bytes + struct.pack('>I', crc)
        with open(self.path, 'ab') as handle:
            handle.write(frame)
            handle.flush()
            os.fsync(handle.fileno())
            _fsync_dir(self.path.parent)

    def read_records(self) -> tuple[list[dict[str, Any]], int, bool]:
        """Return ``(records, valid_end_offset, tail_torn)``."""
        records: list[dict[str, Any]] = []
        if not self.path.exists():
            return records, 0, False
        data = self.path.read_bytes()
        offset = 0
        valid_end = 0
        tail_torn = False
        while offset < len(data):
            if len(data) - offset < len(_WAL_MAGIC) + 5:
                tail_torn = True
                break
            if data[offset : offset + 4] != _WAL_MAGIC:
                tail_torn = True
                break
            record_type = data[offset + 4]
            (payload_len,) = struct.unpack('>I', data[offset + 5 : offset + 9])
            frame_total = 9 + payload_len + 4
            if len(data) - offset < frame_total:
                tail_torn = True
                break
            payload = data[offset + 9 : offset + 9 + payload_len]
            (stored_crc,) = struct.unpack('>I', data[offset + 9 + payload_len : offset + frame_total])
            actual_crc = zlib.crc32(data[offset + 4 : offset + 9 + payload_len]) & 0xFFFFFFFF
            if stored_crc != actual_crc:
                tail_torn = True
                break
            try:
                record = json.loads(payload.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError):
                tail_torn = True
                break
            record['_type'] = record_type
            records.append(record)
            offset += frame_total
            valid_end = offset
        return records, valid_end, tail_torn

    def truncate_to_valid(self, valid_end: int) -> None:
        with open(self.path, 'r+b') as handle:
            handle.truncate(valid_end)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_dir(self.path.parent)


def _connect_state_db(path: Path, *, create: bool = False) -> sqlite3.Connection:
    """Open a connection to the reclamation state database (WAL mode)."""
    if not create and not path.exists():
        raise FileNotFoundError(f'Reclaim state DB does not exist: {path}')
    conn = sqlite3.connect(str(path), timeout=_DB_BUSY_TIMEOUT, isolation_level=None)
    conn.execute(f'PRAGMA busy_timeout = {int(_DB_BUSY_TIMEOUT * 1000)}')
    conn.execute('PRAGMA journal_mode=wal')
    conn.execute('PRAGMA foreign_keys=ON')
    if create:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS snapshot (
                snapshot_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                manifest_path TEXT NOT NULL
            );
            -- One row per object pinned by a given snapshot.
            CREATE TABLE IF NOT EXISTS snapshot_key (
                snapshot_id TEXT NOT NULL,
                canonical_key TEXT NOT NULL,
                PRIMARY KEY (snapshot_id, canonical_key),
                FOREIGN KEY(snapshot_id) REFERENCES snapshot(snapshot_id)
            );
            CREATE INDEX IF NOT EXISTS ix_snapshot_key_key ON snapshot_key(canonical_key);
            -- Authoritative, crash-safe record of completed batch operations.
            CREATE TABLE IF NOT EXISTS batch_journal (
                batch_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                created_at REAL NOT NULL,
                payload TEXT NOT NULL
            );
            -- Physical location record for a copy held in a retention pack.
            CREATE TABLE IF NOT EXISTS retained_object (
                canonical_key TEXT PRIMARY KEY,
                pack_id INTEGER NOT NULL,
                offset INTEGER NOT NULL,
                length INTEGER NOT NULL,
                compressed INTEGER NOT NULL,
                size INTEGER NOT NULL
            );
            -- Reclaim batches that committed (catalog switched) but whose old
            -- physical files may still need unlinking after a crash.
            CREATE TABLE IF NOT EXISTS pending_cleanup (
                batch_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                payload TEXT NOT NULL
            );
            """
        )
    return conn


class SnapshotReadTransaction:
    """Point-in-time read transaction whose listing is frozen at open time.

    The transaction mirrors the read API of :class:`~disk_objectstore.Container`
    (``has_object``/``has_objects``, ``get_object_content``/``get_object_stream``,
    ``get_object_meta``, ``list_all_objects``, ...) and is registered in the
    on-disk reclamation state database together with the canonical keys it
    pins, so an in-service reclaim in another process keeps a complete copy of
    every object this transaction may read -- even if the read happens for the
    first time only after the old packs have been removed.

    Both canonical SHA-256 keys and legacy alias keys visible at open time are
    accepted; after a deletion, the deleted object is unreachable through any
    of them in a transaction opened afterwards, while still reachable inside a
    transaction that was already open.
    """

    def __init__(self, manager: ReclamationManager, snapshot_id: str | None = None) -> None:
        self._manager = manager
        self._container = manager.container
        self._closed = False
        self.snapshot_id = snapshot_id or uuid.uuid4().hex
        # Hold the reclamation operation lock across capture *and* registry
        # insertion so a reclaim cannot start in between and miss the keys
        # pinned by this snapshot.
        manager._ensure_initialised()
        lock_fd = os.open(str(manager.lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        self._lock_fd = lock_fd
        try:
            self._capture_and_register(manager)
        except BaseException:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
            self._lock_fd = None
            raise

    def _capture_and_register(self, manager: ReclamationManager) -> None:
        # Capture the point-in-time catalog with one SQLite snapshot.
        index_path = self._container._get_pack_index_path()
        conn = sqlite3.connect(f'file:{index_path}?mode=rw', uri=True, timeout=_DB_BUSY_TIMEOUT, isolation_level=None)
        try:
            conn.execute('BEGIN')
            rows = conn.execute(
                'SELECT hashkey, pack_id, offset, length, compressed, size FROM db_object'
            ).fetchall()
            alias_rows = conn.execute(
                'SELECT old_hashkey, canonical_hashkey FROM digest_alias'
            ).fetchall()
        finally:
            conn.close()

        self._objects: dict[str, dict[str, Any]] = {}
        for hashkey, pack_id, offset, length, compressed, size in rows:
            self._objects[str(hashkey)] = {
                'pack_id': int(pack_id),
                'offset': int(offset),
                'length': int(length),
                'compressed': bool(compressed),
                'size': int(size),
            }
        # Loose-only objects (no indexed row) are part of the listing too.
        old_to_new = {str(old): str(new) for old, new in alias_rows}
        for loose_key in self._container._list_loose():
            canonical = old_to_new.get(loose_key, loose_key)
            if canonical not in self._objects:
                self._objects[canonical] = {'loose': True, 'loose_key': loose_key, 'size': None}

        # Alias maps as of the snapshot.
        self._old_to_new: dict[str, str] = dict(old_to_new)
        self._new_to_old: dict[str, str] = {new: old for old, new in old_to_new.items()}
        self._canonical_keys: frozenset[str] = frozenset(self._objects)
        # Everything the caller may pass to a read method of this snapshot.
        self._visible_keys: frozenset[str] = self._canonical_keys | frozenset(self._old_to_new)
        self._key_set = self._visible_keys

        # Materialise the manifest and register the snapshot durably.
        manifest = {
            'snapshot_id': self.snapshot_id,
            'created_at': time.time(),
            'objects': {key: self._objects[key] for key in sorted(self._objects)},
            'old_to_new': self._old_to_new,
        }
        manifest_path = manager.snapshots_dir / f'{self.snapshot_id}.json'
        _durable_write(manifest_path, json.dumps(manifest, sort_keys=True).encode('utf-8'))

        state = _connect_state_db(manager.state_db_path, create=True)
        try:
            state.execute('BEGIN')
            state.execute(
                'INSERT INTO snapshot(snapshot_id, created_at, manifest_path) VALUES(?, ?, ?)',
                (self.snapshot_id, manifest['created_at'], str(manifest_path)),
            )
            state.executemany(
                'INSERT INTO snapshot_key(snapshot_id, canonical_key) VALUES(?, ?)',
                [(self.snapshot_id, key) for key in sorted(self._canonical_keys)],
            )
            wal = ReclaimWAL(manager.wal_path)
            wal.append_record(
                _WAL_RECORD_SNAPSHOT,
                {'snapshot_id': self.snapshot_id, 'keys': sorted(self._canonical_keys)},
            )
            state.execute('COMMIT')
        except BaseException:
            state.execute('ROLLBACK')
            raise
        finally:
            state.close()
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._lock_fd = None

    # ------------------------------------------------------------ listing
    @property
    def keys(self) -> tuple[str, ...]:
        """Canonical keys of the objects visible in the frozen listing."""
        return tuple(sorted(self._canonical_keys))

    def __len__(self) -> int:
        return len(self._canonical_keys)

    def list_all_objects(self) -> Iterator[str]:
        """Iterate over the canonical keys frozen at open time."""
        yield from sorted(self._canonical_keys)

    def list_objects(self) -> tuple[str, ...]:
        return tuple(sorted(self._canonical_keys))

    def has_object(self, hashkey: str) -> bool:
        """Return whether ``hashkey`` (canonical or legacy alias) was visible."""
        return hashkey in self._visible_keys

    def has_objects(self, hashkeys: Sequence[str]) -> list[bool]:
        return [key in self._visible_keys for key in hashkeys]

    def close(self) -> None:
        """Deregister the snapshot; its pinned objects may then be reclaimed."""
        if self._closed:
            return
        self._closed = True
        if not self._manager.state_db_path.exists():
            return
        state = _connect_state_db(self._manager.state_db_path)
        try:
            state.execute('BEGIN')
            state.execute('DELETE FROM snapshot_key WHERE snapshot_id=?', (self.snapshot_id,))
            state.execute('DELETE FROM snapshot WHERE snapshot_id=?', (self.snapshot_id,))
            state.execute('COMMIT')
        except sqlite3.Error:
            state.execute('ROLLBACK')
        finally:
            state.close()
        with contextlib.suppress(FileNotFoundError):
            os.remove(self._manager.snapshots_dir / f'{self.snapshot_id}.json')

    def __enter__(self) -> SnapshotReadTransaction:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # pragma: no cover - defensive
            pass

    # ------------------------------------------------------------- reading
    def _resolve_canonical(self, key: str) -> str | None:
        if key in self._canonical_keys:
            return key
        return self._old_to_new.get(key)

    def get_object_meta(self, hashkey: str):
        from .container import ObjectType  # local import avoids a cycle

        canonical = self._resolve_canonical(hashkey)
        if canonical is None:
            raise NotExistent(f'No object with hash key {hashkey} in this read transaction')
        record = self._objects[canonical]
        if record.get('loose'):
            for path in self._loose_candidate_paths(canonical):
                if path.exists():
                    return ObjectMetaLike.loose(path.stat().st_size)
            located = self._manager._locate_any(canonical)
            if located is None:
                raise NotExistent(f'No object with hash key {hashkey} in this read transaction')
            return ObjectMetaLike.from_location(located)
        return ObjectMetaLike.packed(record)

    def _loose_candidate_paths(self, canonical: str) -> list[Path]:
        candidates = [canonical]
        old = self._new_to_old.get(canonical)
        if old is not None:
            candidates.append(old)
        paths: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            paths.append(self._container._get_loose_path_from_hashkey(candidate))
        return paths

    @contextmanager
    def get_object_stream_and_meta(self, hashkey: str):
        from .container import ObjectType
        from .dataclasses import ObjectMeta

        canonical = self._resolve_canonical(hashkey)
        if canonical is None:
            raise NotExistent(f'No object with hash key {hashkey} in this read transaction')
        record = self._objects[canonical]

        # 0) If a reclaim moved this object into a retention pack (its old pack
        #    location may have been overwritten/recycled), the retention table
        #    is authoritative for where the bytes now live.
        if not record.get('loose'):
            retained = self._manager._retained_location(canonical)
            if retained is not None:
                with self._manager._open_location(retained) as stream:
                    yield (
                        self._verified_stream(stream, canonical, retained.get('size')),
                        ObjectMetaLike.from_location(retained),
                    )
                return

        # 1) The location captured in the snapshot may still be valid.
        if not record.get('loose'):
            pack_path = self._manager._resolve_pack_path(int(record['pack_id']))
            if pack_path.exists():
                handle = open(pack_path, 'rb')  # pylint: disable=consider-using-with
                try:
                    reader: Any = PackedObjectReader(handle, record['offset'], record['length'])
                    if record['compressed']:
                        reader = self._container._get_stream_decompresser()(reader)
                    meta = ObjectMeta(
                        type=ObjectType.PACKED,
                        size=record['size'],
                        pack_id=str(record['pack_id']),
                        pack_compressed=record['compressed'],
                        pack_offset=record['offset'],
                        pack_length=record['length'],
                    )
                    yield self._verified_stream(reader, canonical, record.get('size')), meta
                finally:
                    handle.close()
                return
        else:
            for path in self._loose_candidate_paths(canonical):
                if path.exists():
                    handle = open(path, 'rb')  # pylint: disable=consider-using-with
                    try:
                        loose_size = os.fstat(handle.fileno()).st_size
                        yield self._verified_stream(handle, canonical, loose_size), ObjectMetaLike.loose(
                            loose_size
                        )
                    finally:
                        handle.close()
                    return

        # 2) The physical copy moved (packed away / reclaimed): resolve via the
        #    current catalog and the retention location table.
        located = self._manager._locate_any(canonical)
        if located is None:
            raise NotExistent(f'No object with hash key {hashkey} in this read transaction')
        with self._manager._open_location(located) as stream:
            yield (
                self._verified_stream(stream, canonical, located.get('size')),
                ObjectMetaLike.from_location(located),
            )

    @contextmanager
    def get_object_stream(self, hashkey: str):
        with self.get_object_stream_and_meta(hashkey) as (stream, _meta):
            yield stream

    def get_object_content(self, hashkey: str) -> bytes:
        with self.get_object_stream(hashkey) as stream:
            return stream.read()

    #: Generic key-value naming convenience.
    get_object = get_object_content

    def get_objects_content(self, hashkeys: Sequence[str], skip_if_missing: bool = True) -> dict[str, bytes | None]:
        result: dict[str, bytes | None] = {}
        for key in hashkeys:
            try:
                result[key] = self.get_object_content(key)
            except NotExistent:
                if not skip_if_missing:
                    result[key] = None
        return result

    def get_objects_meta(self, hashkeys: Sequence[str], skip_if_missing: bool = True):
        from .dataclasses import ObjectMeta

        result = {}
        for key in hashkeys:
            try:
                result[key] = self.get_object_meta(key)
            except NotExistent:
                if not skip_if_missing:
                    result[key] = ObjectMeta(type=None, size=None, pack_id=None, pack_compressed=None,
                                             pack_offset=None, pack_length=None)
        return result

    def get_objects_stream_and_meta(self, hashkeys: Sequence[str]):
        @contextmanager
        def _generator():
            for key in hashkeys:
                try:
                    with self.get_object_stream_and_meta(key) as (stream, meta):
                        yield key, stream, meta
                except NotExistent:
                    continue

        return _generator()

    def _verified_stream(self, stream: Any, canonical_key: str, expected_size: int | None = None) -> Any:
        """Wrap ``stream`` so the full content is checked against the key."""
        return _HashVerifyingReader(stream, canonical_key, expected_size)


def open_snapshot(container: Container) -> SnapshotReadTransaction:
    """Open a registered point-in-time read transaction on ``container``."""
    return ReclamationManager(container).open_snapshot()


class _HashVerifyingReader:
    """Read wrapper that verifies the full byte stream against a SHA-256 key.

    The check runs when the stream reaches EOF (and a read-all always drives
    the underlying stream to EOF internally), so a torn or truncated copy
    raises :class:`InconsistentContent` instead of silently returning partial
    object content -- even when the caller does a single ``read()``.
    """

    #: Chunk size used while draining the stream for a read-all.
    _DRAIN_CHUNK = 65536

    def __init__(self, stream: Any, canonical_key: str, expected_size: int | None = None) -> None:
        self._stream = stream
        self._key = canonical_key
        self._expected_size = expected_size
        self._hasher = get_hash_cls('sha256')()
        self._bytes_read = 0
        self._verified = False

    @property
    def mode(self) -> str:
        return getattr(self._stream, 'mode', 'rb')

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return bool(getattr(self._stream, 'seekable', lambda: False)())

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            # Read-all: drain to real EOF ourselves so a truncated segment that
            # returns fewer bytes than expected cannot pass as complete data.
            parts: list[bytes] = []
            while True:
                chunk = self._stream.read(self._DRAIN_CHUNK)
                if not chunk:
                    break
                parts.append(chunk)
                self._hasher.update(chunk)
                self._bytes_read += len(chunk)
            self._check()
            return b''.join(parts)

        chunk = self._stream.read(size)
        if chunk:
            self._hasher.update(chunk)
            self._bytes_read += len(chunk)
        if chunk == b'':
            self._check()
        return chunk

    def readline(self, size: int = -1) -> bytes:
        chunk = self._stream.readline(size)
        if chunk:
            self._hasher.update(chunk)
            self._bytes_read += len(chunk)
        if chunk == b'':
            self._check()
        return chunk

    def readlines(self, hint: int = -1) -> list[bytes]:
        return list(self._iter_lines(hint))

    def _iter_lines(self, hint: int) -> Iterator[bytes]:
        remaining = hint if hint and hint > 0 else None
        while True:
            line = self.readline()
            if line == b'':
                break
            yield line
            if remaining is not None:
                remaining -= len(line)
                if remaining <= 0:
                    break

    def _check(self) -> None:
        if self._verified:
            return
        if self._expected_size is not None and self._bytes_read != int(self._expected_size):
            raise InconsistentContent(
                f'Truncated object {self._key[:12]}...: expected {self._expected_size} '
                f'bytes but only {self._bytes_read} are readable'
            )
        if self._hasher.hexdigest() != self._key:
            raise InconsistentContent(
                f'Content hash mismatch while reading object {self._key[:12]}...: '
                'the physical copy is incomplete or corrupt'
            )
        self._verified = True

    def close(self) -> None:
        # Final verification when a caller closes without reading to EOF is
        # intentionally not enforced; full-read callers always verify.
        return self._stream.close()

    def __enter__(self) -> _HashVerifyingReader:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


class ObjectMetaLike:
    """Tiny constructors for :class:`~disk_objectstore.dataclasses.ObjectMeta`."""

    @staticmethod
    def packed(location: dict[str, Any]):
        from .container import ObjectType
        from .dataclasses import ObjectMeta

        return ObjectMeta(
            type=ObjectType.PACKED,
            size=int(location['size']),
            pack_id=str(location['pack_id']),
            pack_compressed=bool(location['compressed']),
            pack_offset=int(location['offset']),
            pack_length=int(location['length']),
        )

    @staticmethod
    def loose(size: int):
        from .container import ObjectType
        from .dataclasses import ObjectMeta

        return ObjectMeta(
            type=ObjectType.LOOSE,
            size=size,
            pack_id=None,
            pack_compressed=None,
            pack_offset=None,
            pack_length=None,
        )

    @staticmethod
    def from_location(location: dict[str, Any]):
        if location.get('loose'):
            return ObjectMetaLike.loose(int(location['size']))
        return ObjectMetaLike.packed(location)


@dataclass(frozen=True)
class ReclaimResult:
    """Outcome of a :meth:`ReclamationManager.reclaim_space` run.

    :param batch_id: id of the reclaim batch (also recorded in the WAL).
    :param deleted_packs: old pack files that were unlinked (absolute paths).
    :param retained_objects: canonical keys copied into retention packs for
        still-open snapshot transactions.
    :param new_packs: pack ids created for the current live catalog.
    :param pinned_snapshots: snapshot ids still open during the run.
    :param bytes_freed: nominal bytes of deleted object payloads (on-disk
        lengths), excluding any bytes retained for open snapshots.
    """

    batch_id: str
    deleted_packs: list[str]
    retained_objects: list[str]
    new_packs: list[int]
    pinned_snapshots: list[str]
    bytes_freed: int


class _PackWriter:
    """Append-only writer for a retention/generation pack with hash tracking."""

    def __init__(self, path: Path, target_size: int) -> None:
        self.path = Path(path)
        self.target_size = target_size
        self._handle = open(self.path, 'ab')  # pylint: disable=consider-using-with
        self.pack_id: int | None = None
        self.entries: list[dict[str, Any]] = []

    @property
    def offset(self) -> int:
        return self._handle.tell()

    @property
    def full(self) -> bool:
        return self._handle.tell() >= self.target_size

    def sync(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        if not self._handle.closed:
            self.sync()
            self._handle.close()


class ReclamationManager:
    """Batch deletion and in-service space reclamation for a Container.

    One manager instance wraps one :class:`~disk_objectstore.Container`.
    Delete and reclaim operations are serialised across processes by an
    advisory lock on ``reclaim/reclaim.lock``; concurrent writers adding new
    objects through the regular Container API are never blocked for long
    (only the short SQLite commit takes a write lock).
    """

    def __init__(self, container: Container) -> None:
        self.container = container
        self.folder: Path = container.get_folder()
        self.reclaim_dir = self.folder / RECLAIM_DIRNAME
        self.state_db_path = self.reclaim_dir / STATE_DB_FILENAME
        self.wal_path = self.reclaim_dir / WAL_FILENAME
        self.lock_path = self.reclaim_dir / LOCK_FILENAME
        self.retention_dir = self.reclaim_dir / RETENTION_DIRNAME
        self.generation_dir = self.reclaim_dir / GENERATION_DIRNAME
        self.tmp_dir = self.reclaim_dir / TEMP_DIRNAME
        self.snapshots_dir = self.reclaim_dir / SNAPSHOTS_DIRNAME

    # ------------------------------------------------------------ setup
    def _ensure_initialised(self) -> None:
        if not self.container.is_initialised:
            from .exceptions import NotInitialised

            raise NotInitialised('The container is not initialised yet')
        if self.container.get_effective_hash_type() != 'sha256':
            raise ModificationNotAllowed(
                'In-service deletion/reclamation is only available for repositories '
                'that completed the SHA-256 digest upgrade'
            )
        self.reclaim_dir.mkdir(exist_ok=True)
        for sub in (self.retention_dir, self.generation_dir, self.tmp_dir, self.snapshots_dir):
            sub.mkdir(exist_ok=True)
        _connect_state_db(self.state_db_path, create=True).close()

    @contextmanager
    def _operation_lock(self) -> Iterator[None]:
        """Exclusive cross-process lock for a delete/reclaim operation."""
        self._ensure_initialised()
        lock_fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    def open_snapshot(self) -> SnapshotReadTransaction:
        """Open a registered point-in-time read transaction."""
        return SnapshotReadTransaction(self)

    def _invalidate_container_sessions(self) -> None:
        """Drop cached Container sessions so later reads see the new catalog.

        SQLAlchemy sessions opened before our commit keep reading the old SQLite
        WAL snapshot; closing them (the same mechanism the upgrade uses) makes
        the next Container operation open a fresh connection.
        """
        self.container._close_operation_session()
        if self.container._container_session is not None:
            binding = self.container._container_session.bind
            self.container._container_session.close()
            if hasattr(binding, 'dispose'):
                binding.dispose()
            self.container._container_session = None

    # --------------------------------------------------------- key lookup
    def _canonical_lookup(self, conn: sqlite3.Connection, keys: Iterable[str]) -> dict[str, str]:
        """Map each requested key (canonical or legacy alias) to its canonical key.

        Keys unknown to the catalog are simply absent from the result.
        """
        keys = list(keys)
        found: dict[str, str] = {}
        for chunk_start in range(0, len(keys), 900):
            chunk = keys[chunk_start : chunk_start + 900]
            placeholders = ','.join('?' for _ in chunk)
            for (key,) in conn.execute(
                f'SELECT hashkey FROM db_object WHERE hashkey IN ({placeholders})', chunk
            ):
                found[str(key)] = str(key)
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='digest_alias'"
            ).fetchone():
                for old, new in conn.execute(
                    f'SELECT old_hashkey, canonical_hashkey FROM digest_alias WHERE old_hashkey IN ({placeholders})',
                    chunk,
                ):
                    found[str(old)] = str(new)
        # A canonical key may also have been requested through an alias row's
        # target; make sure canonical lookups for alias targets work as well.
        return found

    def delete_objects(self, keys: Sequence[str]) -> list[str]:
        """Atomically delete a batch of objects, given any of their valid keys.

        Canonical SHA-256 keys and still-valid legacy keys are both accepted.
        If two keys point at the same object, the object is deleted only once;
        keys that cannot be resolved are ignored and never affect the other
        objects.

        The whole batch becomes visible in a single atomic commit.  The return
        value is the sorted list of *canonical* keys that were actually
        deleted.  After the commit, plain Container reads/existence checks and
        freshly opened snapshot transactions cannot find the objects through
        any key; legacy aliases of surviving objects keep working.

        Crash ordering: loose copies are *moved* (not unlinked) into the
        reclaim staging area before the catalog commit.  If the process dies
        before the commit, recovery moves them back (the batch has no complete
        commit basis); if it dies after the commit, the staged files are
        deleted.  Confirmed deletions therefore never resurrect and unconfirmed
        batches never partially apply.
        """
        keys = list(keys)
        if not keys:
            return []
        with self._operation_lock():
            self.recover()
            index_path = self.container._get_pack_index_path()
            conn = sqlite3.connect(str(index_path), timeout=_DB_BUSY_TIMEOUT, isolation_level=None)
            try:
                conn.execute('PRAGMA busy_timeout = %d' % int(_DB_BUSY_TIMEOUT * 1000))
                lookup = self._canonical_lookup(conn, keys)

                # Loose-only objects have no db_object row: resolve them from
                # the filesystem, translating legacy loose names via aliases.
                requested = set(keys)
                old_to_new = self._alias_map(conn)
                for loose_key in self.container._list_loose():
                    canonical = old_to_new.get(loose_key, loose_key)
                    if loose_key in requested or canonical in requested:
                        lookup.setdefault(loose_key, canonical)
                        lookup.setdefault(canonical, canonical)
                canonical_keys = sorted(set(lookup.values()))
                if not canonical_keys:
                    return []

                # Which canonical keys are still pinned by an open snapshot?
                # Pinned loose-only copies must be preserved (in staging) until
                # the next reclaim folds them into a retention pack.
                state = _connect_state_db(self.state_db_path)
                try:
                    pinned = {
                        str(r[0])
                        for r in state.execute('SELECT DISTINCT canonical_key FROM snapshot_key')
                    }
                finally:
                    state.close()

                batch_id = uuid.uuid4().hex
                # Stage the loose copies (rename inside the same file system).
                staged: list[dict[str, Any]] = []
                for canonical in canonical_keys:
                    for candidate in self._candidate_loose_keys(conn, canonical):
                        path = self.container._get_loose_path_from_hashkey(candidate)
                        if not path.exists():
                            continue
                        dest = self.tmp_dir / f'del-{uuid.uuid4().hex}-{candidate}'
                        os.rename(path, dest)
                        staged.append({'loose_key': candidate, 'canonical': canonical,
                                       'src': str(path), 'dest': str(dest),
                                       'pinned': canonical in pinned})
                if staged:
                    _fsync_dir(self.tmp_dir)
                    _fsync_dir(self.container._get_loose_folder())

                wal = ReclaimWAL(self.wal_path)
                wal.append_record(
                    _WAL_RECORD_DELETE,
                    {
                        'batch_id': batch_id,
                        'canonical_keys': canonical_keys,
                        'staged_loose': staged,
                    },
                )
                _maybe_fault('delete_after_wal')

                # The authoritative, all-or-nothing commit basis.
                conn.execute('BEGIN IMMEDIATE')
                try:
                    placeholders = ','.join('?' for _ in canonical_keys)
                    conn.execute(
                        f'DELETE FROM db_object WHERE hashkey IN ({placeholders})', canonical_keys
                    )
                    conn.execute(
                        f'DELETE FROM digest_alias WHERE canonical_hashkey IN ({placeholders})',
                        canonical_keys,
                    )
                    conn.execute('COMMIT')
                except BaseException:
                    conn.execute('ROLLBACK')
                    raise

                # Commit durable: the staged loose files are garbage, except
                # those still pinned by an open snapshot (kept for retention).
                for item in staged:
                    if item.get('pinned'):
                        continue
                    with contextlib.suppress(FileNotFoundError):
                        os.remove(item['dest'])
                if staged:
                    _fsync_dir(self.tmp_dir)

                state = _connect_state_db(self.state_db_path)
                try:
                    state.execute(
                        'INSERT INTO batch_journal(batch_id, kind, created_at, payload) VALUES(?, ?, ?, ?)',
                        (batch_id, 'delete', time.time(),
                         json.dumps({'canonical_keys': canonical_keys}, sort_keys=True)),
                    )
                finally:
                    state.close()
                self._invalidate_container_sessions()
                _maybe_fault('delete_after_commit')
                return canonical_keys
            finally:
                conn.close()

    @staticmethod
    def _alias_map(conn: sqlite3.Connection) -> dict[str, str]:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='digest_alias'"
        ).fetchone():
            return {}
        return {
            str(old): str(new)
            for old, new in conn.execute('SELECT old_hashkey, canonical_hashkey FROM digest_alias')
        }

    def _candidate_loose_keys(self, conn: sqlite3.Connection, canonical: str) -> list[str]:
        """Physical loose file names that may store ``canonical``."""
        candidates = [canonical]
        row = conn.execute(
            'SELECT old_hashkey FROM digest_alias WHERE canonical_hashkey=?', (canonical,)
        ).fetchone() if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='digest_alias'"
        ).fetchone() else None
        if row is not None:
            candidates.append(str(row[0]))
        return candidates

    # ------------------------------------------------------- space reclaim
    def _existing_pack_ids(self) -> list[int]:
        ids = []
        for name in self.container._list_packs():
            with contextlib.suppress(ValueError):
                ids.append(int(name))
        return sorted(ids)

    def _reserve_generation_ids(self, count: int) -> list[int]:
        """Reserve negative generation-pack ids in the dedicated range.

        Generation packs live under ``reclaim/generation`` with ids in
        ``[_GENERATION_PACK_ID_FLOOR, _GENERATION_PACK_ID_START)`` so they can
        never collide with the non-negative packs a concurrent Container writer
        creates under ``packs/`` nor with the retention-pack id range.
        """
        used: set[int] = set()
        if self.generation_dir.exists():
            for name in os.listdir(self.generation_dir):
                with contextlib.suppress(ValueError):
                    used.add(int(name))
        reserved: list[int] = []
        candidate = _GENERATION_PACK_ID_START
        for _ in range(max(1, count)):
            while candidate in used:
                candidate -= 1
            if candidate < _GENERATION_PACK_ID_FLOOR:
                raise InconsistentContent('Exhausted the reclamation generation pack id range')
            reserved.append(candidate)
            used.add(candidate)
            candidate -= 1
        return reserved

    def _next_straggler_pack_id(self, used: set[int]) -> int:
        """Return a negative generation id above the reserved range start."""
        candidate = _GENERATION_PACK_ID_START - 1
        while candidate in used:
            candidate -= 1
        if candidate < _GENERATION_PACK_ID_FLOOR:
            raise InconsistentContent('Exhausted the reclamation generation pack id range')
        used.add(candidate)
        return candidate

    def _next_retention_pack_id(self) -> int:
        """Return a negative id for a new retention pack (never collides)."""
        used = set()
        if self.retention_dir.exists():
            for name in os.listdir(self.retention_dir):
                with contextlib.suppress(ValueError):
                    used.add(int(name))
        return (min(used) - 1) if used else _RETENTION_PACK_ID_START

    def _reclaim_pack_path(self, pack_id: int) -> Path:
        """Resolve a negative reclamation pack id to its on-disk path."""
        if _GENERATION_PACK_ID_FLOOR <= pack_id <= _GENERATION_PACK_ID_START:
            return self.generation_dir / str(pack_id)
        return self.retention_dir / str(pack_id)

    def _resolve_pack_path(self, pack_id: int) -> Path:
        """Resolve any pack id: negative reclamation pack or main ``packs/``."""
        if pack_id < 0:
            return self._reclaim_pack_path(pack_id)
        return self.container._get_pack_path_from_pack_id(str(pack_id))

    @contextmanager
    def _open_raw_segment(self, path: Path, offset: int, length: int):
        """Open a raw on-disk object segment (exact bytes, no decompression)."""
        handle = open(path, 'rb')  # pylint: disable=consider-using-with
        try:
            yield PackedObjectReader(handle, int(offset), int(length))
        finally:
            handle.close()

    @contextmanager
    def _open_packed_row_raw(self, old_pack_paths: dict[int, Path], row: tuple[Any, ...]):
        """Yield a raw segment reader for a main-catalog row."""
        _key, pack_id, offset, length, _compressed, _size = row
        pack_path = old_pack_paths[int(pack_id)]
        with self._open_raw_segment(pack_path, int(offset), int(length)) as reader:
            yield reader

    @contextmanager
    def _open_location(self, location: dict[str, Any]):
        """Open any location record (main pack, retention pack or loose)."""
        if location.get('loose'):
            handle = open(Path(location['path']), 'rb')  # pylint: disable=consider-using-with
            try:
                yield handle
            finally:
                handle.close()
            return
        if location.get('retention'):
            path = self.retention_dir / str(location['pack_id'])
        elif int(location['pack_id']) < 0:
            path = self.generation_dir / str(location['pack_id'])
        else:
            path = self.container._get_pack_path_from_pack_id(str(location['pack_id']))
        with self._open_raw_segment(path, int(location['offset']), int(location['length'])) as reader:
            if bool(location['compressed']):
                yield self.container._get_stream_decompresser()(reader)
            else:
                yield reader

    def _new_pack_writer(self, pack_id: int, target_size: int, retention: bool) -> _PackWriter:
        if retention:
            directory = self.retention_dir
        else:
            directory = self.generation_dir
        path = directory / str(pack_id)
        lock = directory / f'{pack_id}.lock'
        writer = _PackWriter(path, target_size)
        writer.pack_id = pack_id
        writer.lock_path = lock  # type: ignore[attr-defined]
        # The reclaim sub-directories are private to this manager, and the
        # operation lock serialises reclaimers; the flock guards against a
        # stale writer from a crashed process on the same pack id.
        writer.lock_fd = os.open(str(lock), os.O_RDWR | os.O_CREAT, 0o644)  # type: ignore[attr-defined]
        fcntl.flock(writer.lock_fd, fcntl.LOCK_EX)  # type: ignore[attr-defined]
        return writer

    def _close_pack_writer(self, writer: _PackWriter) -> None:
        writer.close()
        fcntl.flock(writer.lock_fd, fcntl.LOCK_UN)  # type: ignore[attr-defined]
        os.close(writer.lock_fd)  # type: ignore[attr-defined]
        with contextlib.suppress(FileNotFoundError):
            os.remove(writer.lock_path)  # type: ignore[attr-defined]

    def _copy_segment(self, writer: _PackWriter | None, src: Any, key: str,
                      location: dict[str, Any], target_size: int, artifacts: list[str],
                      retention: bool,
                      id_provider: Callable[[], int] | None = None
                      ) -> tuple[_PackWriter, dict[str, Any], int]:
        """Byte-copy one on-disk segment into the right kind of pack."""
        if writer is None or writer.full:
            if writer is not None:
                self._close_pack_writer(writer)
            if retention:
                pack_id = self._next_retention_pack_id()
            elif id_provider is not None:
                pack_id = id_provider()
            else:
                pack_id = self._reserve_generation_ids(1)[0]
            writer = self._new_pack_writer(pack_id, target_size, retention)
            artifacts.append(str(writer.path))
        start = writer.offset
        copied = 0
        while True:
            chunk = src.read(self.container._CHUNKSIZE)
            if not chunk:
                break
            writer._handle.write(chunk)
            copied += len(chunk)
        if copied != int(location['length']):
            raise InconsistentContent(
                f'Short copy while reclaiming object {key}: '
                f"expected {location['length']} bytes, got {copied}"
            )
        entry = {
            'canonical_key': key,
            'pack_id': writer.pack_id,
            'offset': start,
            'length': copied,
            'compressed': bool(location['compressed']),
            'size': int(location['size']),
            'retention': retention,
        }
        writer.entries.append(entry)
        return writer, entry, writer.pack_id

    def _retained_location(self, key: str) -> dict[str, Any] | None:
        """Look up the retention-pack location recorded for ``key``."""
        if not self.state_db_path.exists():
            return None
        state = _connect_state_db(self.state_db_path)
        try:
            row = state.execute(
                'SELECT pack_id, offset, length, compressed, size FROM retained_object WHERE canonical_key=?',
                (key,),
            ).fetchone()
        finally:
            state.close()
        if row is None:
            return None
        return {
            'pack_id': int(row[0]), 'offset': int(row[1]), 'length': int(row[2]),
            'compressed': bool(row[3]), 'size': int(row[4]), 'retention': True,
        }

    def _pinned_manifest_locations(self, pinned: set[str]) -> dict[str, dict[str, Any]]:
        """Packed locations of pinned keys as captured by open snapshot manifests.

        This covers objects that were already deleted from the live catalog but
        whose bytes still sit in an old pack file referenced by a snapshot.
        Loose-only objects are materialised separately (they have no pack row).
        """
        wanted = set(pinned)
        locations: dict[str, dict[str, Any]] = {}
        if not self.snapshots_dir.exists():
            return locations
        for manifest_path in self.snapshots_dir.glob('*.json'):
            try:
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                continue
            for key, record in manifest.get('objects', {}).items():
                key = str(key)
                if key not in wanted or key in locations or record.get('loose'):
                    continue
                locations[key] = {
                    'pack_id': int(record['pack_id']),
                    'offset': int(record['offset']),
                    'length': int(record['length']),
                    'compressed': bool(record['compressed']),
                    'size': int(record['size']),
                    'retention': False,
                }
        return locations

    def _pinned_loose_locations(self, pinned: set[str]) -> dict[str, dict[str, Any]]:
        """Locations of pinned loose-only objects surviving in the staging area.

        When a loose-only object is deleted while a snapshot that lists it is
        open, its file is moved (not purged) under ``reclaim/tmp`` until the
        next reclaim stores it in a retention pack.
        """
        locations: dict[str, dict[str, Any]] = {}
        if not self.tmp_dir.exists():
            return locations
        for staged in self.tmp_dir.glob('del-*'):
            # File names encode the loose key: del-<uuid>-<loose_key>
            loose_key = staged.name.split('-', 2)[-1]
            canonical = loose_key
            index_path = self.container._get_pack_index_path()
            conn = sqlite3.connect(str(index_path), timeout=_DB_BUSY_TIMEOUT)
            try:
                if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='digest_alias'"
                ).fetchone():
                    row = conn.execute(
                        'SELECT canonical_hashkey FROM digest_alias WHERE old_hashkey=?', (loose_key,)
                    ).fetchone()
                    if row is not None:
                        canonical = str(row[0])
            finally:
                conn.close()
            if canonical in pinned and staged.exists():
                size = staged.stat().st_size
                locations[canonical] = {
                    'path': str(staged), 'loose': True, 'size': size,
                    'length': size, 'compressed': False,
                }
        return locations

    def _locate_any(self, key: str) -> dict[str, Any] | None:
        """Resolve a canonical key via the live catalog, then retention packs."""
        index_path = self.container._get_pack_index_path()
        conn = sqlite3.connect(str(index_path), timeout=_DB_BUSY_TIMEOUT)
        try:
            row = conn.execute(
                'SELECT pack_id, offset, length, compressed, size FROM db_object WHERE hashkey=?',
                (key,),
            ).fetchone()
            if row is not None:
                return {
                    'pack_id': int(row[0]), 'offset': int(row[1]), 'length': int(row[2]),
                    'compressed': bool(row[3]), 'size': int(row[4]), 'retention': False,
                }
            # Legacy alias may still point at a live canonical row.
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='digest_alias'"
            ).fetchone():
                alias = conn.execute(
                    'SELECT canonical_hashkey FROM digest_alias WHERE old_hashkey=?', (key,)
                ).fetchone()
                if alias is not None:
                    return self._locate_any(str(alias[0]))
        finally:
            conn.close()
        located = self._retained_location(key)
        if located is not None:
            return located
        # A loose-only object deleted while a snapshot was open may still be
        # held in the reclaim staging area until the next reclaim.
        if self.tmp_dir.exists():
            for staged in self.tmp_dir.glob('del-*'):
                loose_key = staged.name.split('-', 2)[-1]
                if loose_key == key:
                    size = staged.stat().st_size
                    return {'loose': True, 'path': str(staged), 'size': size,
                            'length': size, 'compressed': False}
        # Last resort: a loose file under either name.
        for candidate in (key,):
            path = self.container._get_loose_path_from_hashkey(candidate)
            if path.exists():
                return {'loose': True, 'path': str(path), 'size': path.stat().st_size, 'length': path.stat().st_size,
                        'compressed': False}
        return None

    def reclaim_space(self, *, max_pack_size: int | None = None,
                      callback: Callable[[str, Any], None] | None = None) -> ReclaimResult:
        """Rebuild the packs in service and actually release disk blocks.

        The operation never requires the repository to be idle:

        * objects still pinned by an open :class:`SnapshotReadTransaction`
          (also in another process) are copied into retention packs first, so
          the snapshot keeps reading their full content until it closes --
          including objects already deleted from the listing, and including a
          first read that happens only after the reclaim finished;
        * the catalog switch is one atomic SQLite transaction, so readers see
          either the old or the new generation, never a partial one;
        * an object written by another process during the rebuild is detected
          right before the switch and folded into the new generation, so new
          writes succeed without waiting and stay readable;
        * old pack files are unlinked only after the switch.  On Linux their
          blocks are freed once no reader holds them, while an open snapshot
          handle keeps reading the unlinked inode.

        :param max_pack_size: target size of the new generation packs.
            Defaults to the container ``pack_size_target``.
        :param callback: optional ``callback(action, value)`` for progress.
        :returns: a :class:`ReclaimResult` describing the batch.
        """
        with self._operation_lock():
            self.recover()
            target_size = max_pack_size or int(self.container.pack_size_target)
            batch_id = uuid.uuid4().hex

            state = _connect_state_db(self.state_db_path)
            try:
                pinned = {str(r[0]) for r in state.execute('SELECT DISTINCT canonical_key FROM snapshot_key')}
                pinned_snapshots = [
                    str(r[0]) for r in state.execute('SELECT snapshot_id FROM snapshot ORDER BY snapshot_id')
                ]
            finally:
                state.close()

            index_path = self.container._get_pack_index_path()
            # Open a connection only to snapshot the catalog, then close it
            # again: holding a read connection for the whole (potentially long)
            # copy phase would pin an old SQLite WAL frame and could block a
            # concurrent writer's WAL checkpoint with an immediate busy error.
            conn = sqlite3.connect(str(index_path), timeout=_DB_BUSY_TIMEOUT, isolation_level=None)
            conn.execute('PRAGMA busy_timeout = %d' % int(_DB_BUSY_TIMEOUT * 1000))
            artifacts: list[str] = []
            try:
                live_rows = conn.execute(
                    'SELECT hashkey, pack_id, offset, length, compressed, size FROM db_object ORDER BY hashkey'
                ).fetchall()
                live_by_key = {str(r[0]): r for r in live_rows}
                old_pack_ids = sorted({int(r[1]) for r in live_rows})
                old_pack_paths: dict[int, Path] = {
                    pid: self.container._get_pack_path_from_pack_id(str(pid)) for pid in old_pack_ids
                }
                for pack_name in self.container._list_packs():
                    pid = int(pack_name)
                    old_pack_paths.setdefault(pid, self.container._get_pack_path_from_pack_id(pack_name))
                    if pid not in old_pack_ids:
                        old_pack_ids.append(pid)
                old_pack_ids = sorted(set(old_pack_ids))
                # Release the read snapshot now so the long copy phase does not
                # pin a WAL frame against a concurrent writer's checkpoint.
                conn.close()
                conn = None

                # Reserve the negative id space for this generation up front.
                # Generation packs and straggler copies all live under
                # ``reclaim/generation`` and are invisible to the Container's
                # own pack allocation, so a concurrent writer can never alias
                # them (its packs keep non-negative ids under ``packs/``).
                gen_reservation = self._reserve_generation_ids(max(1, len(live_rows)))
                gen_cursor = iter(gen_reservation)
                used_gen_ids: set[int] = set(gen_reservation)

                def gen_id_provider() -> int:
                    try:
                        return next(gen_cursor)
                    except StopIteration:
                        return self._next_straggler_pack_id(used_gen_ids)

                def straggler_id_provider() -> int:
                    return self._next_straggler_pack_id(used_gen_ids)

                def emit(stage: str, value: Any = None) -> None:
                    if callback is not None:
                        callback(stage, value)

                emit('init', {'pinned': len(pinned), 'live': len(live_by_key)})

                # 1) Retention copies for every object pinned by an open snapshot.
                pinned_manifest = self._pinned_manifest_locations(pinned)
                pinned_loose = self._pinned_loose_locations(pinned)
                retained_entries: list[dict[str, Any]] = []
                consumed_staged: list[str] = []
                rwriter: _PackWriter | None = None
                for key in sorted(pinned):
                    if key in live_by_key:
                        row = live_by_key[key]
                        location = {
                            'pack_id': int(row[1]), 'offset': int(row[2]), 'length': int(row[3]),
                            'compressed': bool(row[4]), 'size': int(row[5]),
                        }
                        with self._open_packed_row_raw(old_pack_paths, row) as src:
                            rwriter, entry, _ = self._copy_segment(
                                rwriter, src, key, location, target_size, artifacts, retention=True
                            )
                    elif key in pinned_loose:
                        # Loose-only object deleted while this snapshot was open:
                        # its bytes survive in the reclaim staging area.
                        location = pinned_loose[key]
                        with open(Path(location['path']), 'rb') as src:  # pylint: disable=consider-using-with
                            rwriter, entry, _ = self._copy_segment(
                                rwriter, src, key, location, target_size, artifacts, retention=True
                            )
                        consumed_staged.append(location['path'])
                    else:
                        # Deleted from the catalog but still snapshot-pinned:
                        # find its bytes in an existing retention pack or in the
                        # packed location captured by an open snapshot manifest.
                        location = self._retained_location(key)
                        if location is not None:
                            segment_path = self.retention_dir / str(location['pack_id'])
                        elif key in pinned_manifest:
                            location = pinned_manifest[key]
                            segment_path = old_pack_paths.get(int(location['pack_id']))
                            if segment_path is None:
                                segment_path = self._resolve_pack_path(int(location['pack_id']))
                        else:
                            emit('retain-missing', key)
                            continue
                        with self._open_raw_segment(
                            segment_path, location['offset'], location['length']
                        ) as src:
                            rwriter, entry, _ = self._copy_segment(
                                rwriter, src, key, location, target_size, artifacts, retention=True
                            )
                    retained_entries.append(entry)
                if rwriter is not None:
                    self._close_pack_writer(rwriter)
                # The staged loose bytes now live in a retention pack.
                for staged_path in consumed_staged:
                    with contextlib.suppress(FileNotFoundError):
                        os.remove(staged_path)
                if consumed_staged:
                    _fsync_dir(self.tmp_dir)

                # 2) New generation packs holding only the live catalog.
                new_entries: list[dict[str, Any]] = []
                gwriter: _PackWriter | None = None
                for row in live_rows:
                    key = str(row[0])
                    location = {
                        'pack_id': int(row[1]), 'offset': int(row[2]), 'length': int(row[3]),
                        'compressed': bool(row[4]), 'size': int(row[5]),
                    }
                    with self._open_packed_row_raw(old_pack_paths, row) as src:
                        gwriter, entry, _ = self._copy_segment(
                            gwriter, src, key, location, target_size, artifacts,
                            retention=False, id_provider=gen_id_provider,
                        )
                    new_entries.append(entry)
                    emit('update', len(new_entries))
                if gwriter is not None:
                    self._close_pack_writer(gwriter)

                # Verify every uncompressed new-generation segment against its key.
                self._verify_generation(new_entries)
                _maybe_fault('reclaim_after_pack')

                # 3) Durable intent before the atomic switch.
                wal_payload = {
                    'batch_id': batch_id,
                    'old_pack_ids': old_pack_ids,
                    'new_pack_ids': sorted({int(e['pack_id']) for e in new_entries}),
                    'retention_pack_ids': sorted({int(e['pack_id']) for e in retained_entries}),
                    'artifacts': artifacts,
                }
                ReclaimWAL(self.wal_path).append_record(_WAL_RECORD_RECLAIM, wal_payload)
                _maybe_fault('reclaim_after_wal')

                # 4) The atomic catalog switch (folds in concurrent writes).
                #    A short-lived connection takes the write lock only for the
                #    switch, so concurrent writers are never blocked for long.
                new_entries = self._switch_catalog(
                    index_path, new_entries, old_pack_ids, batch_id, straggler_id_provider
                )
                _maybe_fault('reclaim_after_commit')
                self._invalidate_container_sessions()

                # 5) Record retention locations and the pending physical cleanup.
                state = _connect_state_db(self.state_db_path)
                try:
                    state.execute('BEGIN')
                    for entry in retained_entries:
                        state.execute(
                            'INSERT OR REPLACE INTO retained_object'
                            '(canonical_key, pack_id, offset, length, compressed, size)'
                            ' VALUES(?, ?, ?, ?, ?, ?)',
                            (entry['canonical_key'], entry['pack_id'], entry['offset'], entry['length'],
                             int(entry['compressed']), entry['size']),
                        )
                    state.execute(
                        'INSERT INTO pending_cleanup(batch_id, created_at, payload) VALUES(?, ?, ?)',
                        (batch_id, time.time(), json.dumps(wal_payload, sort_keys=True)),
                    )
                    state.execute(
                        'INSERT INTO batch_journal(batch_id, kind, created_at, payload) VALUES(?, ?, ?, ?)',
                        (batch_id, 'reclaim', time.time(), json.dumps(wal_payload, sort_keys=True)),
                    )
                    state.execute('COMMIT')
                except BaseException:
                    state.execute('ROLLBACK')
                    raise
                finally:
                    state.close()

                # 6) Unlink the old packs (blocks freed once readers close).
                deleted_packs = self._finish_cleanup(wal_payload)
                bytes_freed = self._estimate_freed(old_pack_paths, new_entries, retained_entries)
                emit('close')
                return ReclaimResult(
                    batch_id=batch_id,
                    deleted_packs=deleted_packs,
                    retained_objects=sorted(pinned),
                    new_packs=sorted({int(e['pack_id']) for e in new_entries}),
                    pinned_snapshots=pinned_snapshots,
                    bytes_freed=bytes_freed,
                )
            except BaseException:
                # The writers were either closed on the happy path or are about
                # to be reclaimed by the interpreter.  Remove every data file
                # this batch produced but never committed to the catalog.
                for artifact in artifacts:
                    with contextlib.suppress(OSError):
                        os.remove(artifact)
                raise
            finally:
                if conn is not None:
                    conn.close()

    def _verify_generation(self, entries: list[dict[str, Any]]) -> None:
        """Hash-verify uncompressed segments of the new generation packs."""
        hasher_cls = get_hash_cls('sha256')
        by_pack: dict[int, list[dict[str, Any]]] = {}
        for entry in entries:
            if not entry['compressed']:
                by_pack.setdefault(int(entry['pack_id']), []).append(entry)
        for pack_id, pack_entries in by_pack.items():
            path = self._resolve_pack_path(int(pack_id))
            with open(path, 'rb') as handle:  # pylint: disable=consider-using-with
                for entry in sorted(pack_entries, key=lambda e: int(e['offset'])):
                    handle.seek(int(entry['offset']))
                    hasher = hasher_cls()
                    remaining = int(entry['length'])
                    while remaining > 0:
                        chunk = handle.read(min(self.container._CHUNKSIZE, remaining))
                        if not chunk:
                            raise InconsistentContent(
                                f"Truncated new pack {pack_id} at object {entry['canonical_key'][:12]}..."
                            )
                        hasher.update(chunk)
                        remaining -= len(chunk)
                    if hasher.hexdigest() != entry['canonical_key']:
                        raise InconsistentContent(
                            f"Hash mismatch in reclaimed object {entry['canonical_key'][:12]}..."
                        )

    def _switch_catalog(self, index_path: Path, new_entries: list[dict[str, Any]],
                        old_pack_ids: list[int], batch_id: str,
                        straggler_id_provider: Callable[[], int]) -> list[dict[str, Any]]:
        """Atomically repoint the live catalog at the new generation packs.

        If another process committed rows into an old pack while we were
        copying, fold those objects into the new generation first (possibly
        repeatedly), then perform the switch inside one write transaction.
        Straggler objects always receive ids from the dedicated reservation
        space, never colliding with the generation packs or a live writer.

        The catalog connection is opened here and held only for the (short)
        switch, never during the long copy phase.
        """
        artifacts: list[str] = []
        conn = sqlite3.connect(str(index_path), timeout=_DB_BUSY_TIMEOUT, isolation_level=None)
        conn.execute('PRAGMA busy_timeout = %d' % int(_DB_BUSY_TIMEOUT * 1000))
        # Merge whatever WAL frames are pending before we take the write lock.
        # A PASSIVE checkpoint never blocks on readers and never raises a busy
        # error; doing it here keeps the WAL small so neither this switch's
        # commit nor a concurrent writer's next commit is forced to run an
        # auto-checkpoint that could collide with an open snapshot and fail
        # immediately (SQLITE_BUSY is not retried by the busy handler for a
        # checkpoint lock).
        with contextlib.suppress(sqlite3.Error):
            conn.execute('PRAGMA wal_checkpoint(PASSIVE)')
        max_attempts = 100
        try:
            for _attempt in range(max_attempts):
                # Fold in every object a concurrent writer committed into an old
                # pack since the last scan.  Each scan uses a fresh read.
                known = {e['canonical_key'] for e in new_entries}
                stragglers = conn.execute(
                    'SELECT hashkey, pack_id, offset, length, compressed, size FROM db_object '
                    'WHERE pack_id IN (%s) ORDER BY hashkey'
                    % ','.join('?' for _ in old_pack_ids),
                    old_pack_ids,
                ).fetchall()
                stragglers = [r for r in stragglers if str(r[0]) not in known]
                for row in stragglers:
                    key, pid, offset, length, compressed, size = row
                    new_pack_id = straggler_id_provider()
                    target = self.tmp_dir / f'straggler-{uuid.uuid4().hex}'
                    pack_path = self.container._get_pack_path_from_pack_id(str(pid))
                    with self._open_raw_segment(pack_path, int(offset), int(length)) as src:
                        with open(target, 'wb') as out:
                            while True:
                                chunk = src.read(self.container._CHUNKSIZE)
                                if not chunk:
                                    break
                                out.write(chunk)
                            out.flush()
                            os.fsync(out.fileno())
                    final_path = self.generation_dir / str(new_pack_id)
                    os.replace(target, final_path)
                    _fsync_dir(final_path.parent)
                    artifacts.append(str(final_path))
                    new_entries.append({
                        'canonical_key': str(key), 'pack_id': new_pack_id, 'offset': 0,
                        'length': int(length), 'compressed': bool(compressed), 'size': int(size),
                        'retention': False,
                    })

                # Take the write lock and re-check under it.  If a writer slipped
                # in between the scan and the lock, roll back and retry the whole
                # loop instead of failing the reclaim.
                conn.execute('BEGIN IMMEDIATE')
                known = {e['canonical_key'] for e in new_entries}
                late = [
                    str(k) for (k,) in conn.execute(
                        'SELECT hashkey FROM db_object WHERE pack_id IN (%s)'
                        % ','.join('?' for _ in old_pack_ids), old_pack_ids,
                    ) if str(k) not in known
                ]
                if late:
                    with contextlib.suppress(sqlite3.OperationalError):
                        conn.execute('ROLLBACK')
                    continue
                try:
                    # Replace only rows pointing at old packs; rows that concurrent
                    # writers committed directly into (new) packs are left intact.
                    conn.execute(
                        'DELETE FROM db_object WHERE pack_id IN (%s)'
                        % ','.join('?' for _ in old_pack_ids), old_pack_ids,
                    )
                    conn.executemany(
                        'INSERT INTO db_object(hashkey, pack_id, offset, length, compressed, size)'
                        ' VALUES(?, ?, ?, ?, ?, ?)',
                        [(e['canonical_key'], e['pack_id'], e['offset'], e['length'],
                          int(e['compressed']), e['size']) for e in new_entries],
                    )
                    conn.execute(
                        "INSERT INTO digest_state(key, value) VALUES('reclaim_batch', ?) "
                        'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                        (batch_id,),
                    )
                    conn.execute('COMMIT')
                    return new_entries
                except BaseException:
                    with contextlib.suppress(sqlite3.OperationalError):
                        conn.execute('ROLLBACK')
                    raise
            # The writer kept racing for every attempt: surface a clear error.
            raise InconsistentContent('Catalog did not settle while switching reclaim generation')
        except BaseException:
            for artifact in artifacts:
                with contextlib.suppress(OSError):
                    os.remove(artifact)
            raise
        finally:
            conn.close()

    def _finish_cleanup(self, payload: dict[str, Any]) -> list[str]:
        """Unlink old generation packs and drop the pending-cleanup record."""
        deleted: list[str] = []
        for pid in payload.get('old_pack_ids', []):
            path = self.container._get_pack_path_from_pack_id(str(pid))
            try:
                os.remove(path)
                deleted.append(str(path))
            except FileNotFoundError:
                continue
        _fsync_dir(self.container._get_pack_folder())
        state = _connect_state_db(self.state_db_path)
        try:
            state.execute('DELETE FROM pending_cleanup WHERE batch_id=?', (payload['batch_id'],))
        finally:
            state.close()
        return deleted

    @staticmethod
    def _estimate_freed(old_pack_paths: dict[int, Path], new_entries: list[dict[str, Any]],
                        retained_entries: list[dict[str, Any]]) -> int:
        old_bytes = 0
        for path in old_pack_paths.values():
            with contextlib.suppress(FileNotFoundError):
                old_bytes += path.stat().st_size
        new_bytes = sum(int(e['length']) for e in new_entries)
        retained_bytes = sum(int(e['length']) for e in retained_entries)
        return max(0, old_bytes - new_bytes - retained_bytes)

    def _rebuild_retention_after_commit(self, record: dict[str, Any], catalog_pack_ids: set[int]) -> None:
        """Ensure open snapshots keep a retention copy after a post-switch crash.

        Called by recovery when the catalog switch committed but the process
        died before recording the retention locations / unlinking old packs.
        Objects still referenced by the live catalog are already safe in the
        new generation; only keys pinned by a snapshot but absent from the
        catalog need rebuilding, preferring an existing retention pack and
        falling back to the packed location stored in a snapshot manifest
        (the old pack is still on disk at this point).
        """
        state = _connect_state_db(self.state_db_path)
        try:
            pinned = {str(r[0]) for r in state.execute('SELECT DISTINCT canonical_key FROM snapshot_key')}
            already = {
                str(r[0]) for r in state.execute('SELECT canonical_key FROM retained_object')
            }
        finally:
            state.close()
        if not pinned:
            return

        manifest_locs = self._pinned_manifest_locations(pinned)
        loose_locs = self._pinned_loose_locations(pinned)
        target_size = int(self.container.pack_size_target)
        artifacts: list[str] = []
        writer: _PackWriter | None = None
        new_records: list[dict[str, Any]] = []
        try:
            for key in sorted(pinned):
                if key in already:
                    continue
                existing = self._retained_location(key)
                if existing is not None:
                    # Already held by a retention pack: just make sure it is
                    # recorded in the state DB.
                    new_records.append((key, existing))
                    continue
                location = manifest_locs.get(key) or loose_locs.get(key)
                if location is None:
                    continue
                if location.get('loose'):
                    src_cm = open(Path(location['path']), 'rb')  # pylint: disable=consider-using-with
                else:
                    pack_path = self.container._get_pack_path_from_pack_id(str(location['pack_id']))
                    if not pack_path.exists():
                        continue
                    src_cm = self._open_raw_segment(pack_path, location['offset'], location['length'])
                with src_cm as src:
                    writer, entry, _ = self._copy_segment(
                        writer, src, key, location, target_size, artifacts, retention=True
                    )
                new_records.append((key, entry))
            if writer is not None:
                self._close_pack_writer(writer)
                writer = None

            if new_records:
                state = _connect_state_db(self.state_db_path)
                try:
                    state.execute('BEGIN')
                    for key, entry in new_records:
                        state.execute(
                            'INSERT OR REPLACE INTO retained_object'
                            '(canonical_key, pack_id, offset, length, compressed, size)'
                            ' VALUES(?, ?, ?, ?, ?, ?)',
                            (key, entry['pack_id'], entry['offset'], entry['length'],
                             int(entry['compressed']), entry['size']),
                        )
                    state.execute('COMMIT')
                except BaseException:
                    state.execute('ROLLBACK')
                    raise
                finally:
                    state.close()
        except BaseException:
            if writer is not None:
                self._close_pack_writer(writer)
            for artifact in artifacts:
                with contextlib.suppress(OSError):
                    os.remove(artifact)
            raise

    # ------------------------------------------------------------- recovery
    def recover(self) -> dict[str, Any]:
        """Reconcile the reclamation state after a process died mid-batch.

        The decision is driven only by *complete commit bases*:

        * a delete batch whose SQLite commit landed (the catalog no longer
          lists its keys) stays deleted and its staged loose files are purged;
          otherwise (no complete basis) any staged loose files are moved back
          and no deletion is visible;
        * a reclaim batch whose catalog switch landed (``digest_state`` points
          at its batch id, or its new packs are referenced by the catalog) has
          its old packs unlinked; otherwise the never-published new pack files
          are removed and the previous catalog is used untouched;
        * a torn WAL tail is truncated so the next batch appends cleanly.

        Recovery never returns truncated object bytes: every content path is
        hash-verified on read, and retention packs are kept until every
        snapshot that pinned them has closed.
        """
        if not self.state_db_path.exists():
            return {'recovered': []}
        report: list[dict[str, Any]] = []
        wal = ReclaimWAL(self.wal_path)
        records, valid_end, tail_torn = wal.read_records()
        if tail_torn:
            with contextlib.suppress(OSError):
                wal.truncate_to_valid(valid_end)

        index_path = self.container._get_pack_index_path()
        conn = sqlite3.connect(str(index_path), timeout=_DB_BUSY_TIMEOUT, isolation_level=None)
        try:
            conn.execute('PRAGMA busy_timeout = %d' % int(_DB_BUSY_TIMEOUT * 1000))
            active_batch = None
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='digest_state'"
            ).fetchone():
                row = conn.execute(
                    "SELECT value FROM digest_state WHERE key='reclaim_batch'"
                ).fetchone()
                if row is not None:
                    active_batch = str(row[0])
            catalog_pack_ids = {int(r[0]) for r in conn.execute('SELECT DISTINCT pack_id FROM db_object')}

            for record in records:
                rtype = record.get('_type')
                batch_id = str(record.get('batch_id', ''))
                if rtype == _WAL_RECORD_DELETE:
                    canonical = set(record.get('canonical_keys', []))
                    still_listed: set[str] = set()
                    if canonical:
                        placeholders = ','.join('?' for _ in canonical)
                        still_listed = {
                            str(k)
                            for (k,) in conn.execute(
                                f'SELECT hashkey FROM db_object WHERE hashkey IN ({placeholders})',
                                tuple(canonical),
                            )
                        }
                    committed = bool(canonical) and not (canonical & still_listed)
                    for item in record.get('staged_loose', []):
                        dest = Path(item['dest'])
                        src = Path(item['src'])
                        if committed:
                            if item.get('pinned'):
                                # Keep it: an open snapshot may still need the
                                # bytes; the next reclaim moves it to a retention
                                # pack and prune_retention removes it later.
                                continue
                            with contextlib.suppress(FileNotFoundError):
                                os.remove(dest)
                        else:
                            # No complete basis: undo the staging, restore loose files.
                            if dest.exists() and not src.exists():
                                src.parent.mkdir(parents=True, exist_ok=True)
                                os.replace(dest, src)
                                _fsync_dir(src.parent)
                            elif dest.exists():
                                os.remove(dest)
                    report.append({
                        'batch_id': batch_id,
                        'kind': 'delete',
                        'status': 'committed' if committed else 'rolled_back',
                    })
                elif rtype == _WAL_RECORD_RECLAIM:
                    new_ids = {int(x) for x in record.get('new_pack_ids', [])}
                    committed = batch_id == active_batch or bool(new_ids & catalog_pack_ids)
                    if committed:
                        # The switch landed, but the post-commit state-DB update
                        # may not have: make sure every still-open snapshot keeps
                        # a retention copy *before* the old packs are unlinked.
                        self._rebuild_retention_after_commit(record, catalog_pack_ids)
                        # Finish the physical cleanup that the crash skipped.
                        for pid in record.get('old_pack_ids', []):
                            path = self.container._get_pack_path_from_pack_id(str(pid))
                            with contextlib.suppress(FileNotFoundError):
                                os.remove(path)
                        _fsync_dir(self.container._get_pack_folder())
                        state = _connect_state_db(self.state_db_path)
                        try:
                            state.execute('DELETE FROM pending_cleanup WHERE batch_id=?', (batch_id,))
                        finally:
                            state.close()
                        report.append({'batch_id': batch_id, 'kind': 'reclaim', 'status': 'committed'})
                    else:
                        # Never-published generation: discard its files.
                        for artifact in record.get('artifacts', []):
                            with contextlib.suppress(OSError):
                                os.remove(artifact)
                        for pid in new_ids:
                            with contextlib.suppress(FileNotFoundError):
                                os.remove(self._resolve_pack_path(int(pid)))
                        for pid in record.get('retention_pack_ids', []):
                            with contextlib.suppress(FileNotFoundError):
                                os.remove(self.retention_dir / str(pid))
                        report.append({'batch_id': batch_id, 'kind': 'reclaim', 'status': 'rolled_back'})
                # Snapshot records are informational; the state DB is authoritative.

            # Any pending cleanup left by older code paths.
            state = _connect_state_db(self.state_db_path)
            try:
                for (batch_id, payload_text) in state.execute('SELECT batch_id, payload FROM pending_cleanup'):
                    payload = json.loads(str(payload_text))
                    for pid in payload.get('old_pack_ids', []):
                        with contextlib.suppress(FileNotFoundError):
                            os.remove(self.container._get_pack_path_from_pack_id(str(pid)))
                    state.execute('DELETE FROM pending_cleanup WHERE batch_id=?', (str(batch_id),))
                    report.append({'batch_id': str(batch_id), 'kind': 'reclaim', 'status': 'cleaned'})
            finally:
                state.close()

            # Remove only straggler staging files: they are created during a
            # reclaim switch and are either renamed into place on success or
            # abandoned.  ``del-*`` files are owned by the delete WAL handling
            # above (and may be kept for still-open snapshots).
            for tmp in self.tmp_dir.glob('straggler-*'):
                with contextlib.suppress(OSError):
                    os.remove(tmp)

            # A pack file that no catalog row references (and that is not a
            # retention pack) is an orphan left by a crash before any commit
            # basis existed.  A pack is kept only while another process holds
            # its flock (actively writing); every un-locked orphan is removed.
            # Packs referenced by an open snapshot's manifest must never be
            # treated as orphans: a fully-deleted-but-pinned object's bytes
            # legitimately live only in such a pack until the snapshot closes.
            snapshot_pack_ids: set[int] = set()
            if self.snapshots_dir.exists():
                for manifest_path in self.snapshots_dir.glob('*.json'):
                    try:
                        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                    except (OSError, json.JSONDecodeError):
                        continue
                    for record in manifest.get('objects', {}).values():
                        if not record.get('loose'):
                            snapshot_pack_ids.add(int(record['pack_id']))
            on_disk = []
            for name in self.container._list_packs():
                with contextlib.suppress(ValueError):
                    on_disk.append(int(name))
            for pid in sorted(on_disk):
                if pid in catalog_pack_ids or pid in snapshot_pack_ids:
                    continue
                lock = self.container._get_pack_folder() / f'{pid}.lock'
                busy = False
                if lock.exists():
                    probe = os.open(str(lock), os.O_RDWR | os.O_CREAT, 0o644)
                    try:
                        try:
                            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            fcntl.flock(probe, fcntl.LOCK_UN)
                        except BlockingIOError:
                            busy = True
                    finally:
                        os.close(probe)
                if busy:
                    continue  # someone is actively writing this pack
                path = self.container._get_pack_path_from_pack_id(str(pid))
                with contextlib.suppress(FileNotFoundError):
                    os.remove(path)
                    report.append({'batch_id': None, 'kind': 'orphan_pack',
                                   'status': 'removed', 'pack_id': pid})

            # Orphan generation packs in the reclaim directory: they are never
            # touched by the Container writer, so an unreferenced one is always
            # a crashed-reclaim leftover.
            if self.generation_dir.exists():
                for name in os.listdir(self.generation_dir):
                    if name.endswith('.lock'):
                        continue
                    try:
                        gpid = int(name)
                    except ValueError:
                        continue
                    if gpid in catalog_pack_ids:
                        continue
                    gpath = self.generation_dir / name
                    with contextlib.suppress(FileNotFoundError):
                        os.remove(gpath)
                        report.append({'batch_id': None, 'kind': 'orphan_generation_pack',
                                       'status': 'removed', 'pack_id': gpid})

            # After recovery the WAL only contains fully-resolved records;
            # truncate it so it cannot grow without bound across runs.
            if records:
                wal.truncate_to_valid(0)
        finally:
            conn.close()
        return {'recovered': report}

    def prune_retention(self) -> list[str]:
        """Remove retention copies no longer pinned by any open snapshot.

        Called automatically at the start of each reclaim; also exposed for
        explicit housekeeping after long-lived snapshots have closed.
        """
        state = _connect_state_db(self.state_db_path)
        try:
            pinned = {str(r[0]) for r in state.execute('SELECT DISTINCT canonical_key FROM snapshot_key')}
            rows = state.execute('SELECT canonical_key, pack_id FROM retained_object').fetchall()
            removable = [(str(k), int(pid)) for k, pid in rows if str(k) not in pinned]
            state.execute('BEGIN')
            for key, _pid in removable:
                state.execute('DELETE FROM retained_object WHERE canonical_key=?', (key,))
            state.execute('COMMIT')
        finally:
            state.close()

        # Drop retention pack files that no longer carry any record.
        referenced_packs: set[int] = set()
        state = _connect_state_db(self.state_db_path)
        try:
            referenced_packs = {int(r[0]) for r in state.execute('SELECT DISTINCT pack_id FROM retained_object')}
        finally:
            state.close()
        removed: list[str] = []
        if self.retention_dir.exists():
            for name in os.listdir(self.retention_dir):
                with contextlib.suppress(ValueError):
                    pid = int(name)
                    if pid not in referenced_packs and not name.endswith('.lock'):
                        path = self.retention_dir / name
                        with contextlib.suppress(FileNotFoundError):
                            os.remove(path)
                            removed.append(str(path))
        return removed
