"""Digest (hash-algorithm) upgrade support for :class:`disk_objectstore.Container`.

This module implements a one-way upgrade of the object keys of an existing
repository from a legacy digest (by default SHA-1) to the repository's
current digest (by default SHA-256), while keeping every legacy key usable as a
permanent alias of the new canonical key.

Design overview
---------------

* The canonical index is the SQLite ``packs.idx`` database.  The upgrade adds
  two tables:

  - ``digest_alias``: ``old_hashkey`` (the legacy key, e.g. SHA-1) ->
    ``canonical_hashkey`` (the new SHA-256 key);
  - ``digest_state``: a small key/value table holding the active listing
    digest (``active_hash_type``) and the id of the committed upgrade.

* The switch of the visible listing is a *single atomic SQLite transaction*:
  every ``db_object.hashkey`` is rewritten from the legacy key to the new
  canonical key, all alias rows are inserted and ``active_hash_type`` is
  flipped.  Observers using a snapshot (in particular :class:`ReadTransaction`)
  therefore see either the complete old listing or the complete new listing,
  never a half-swapped one.

* Before the switch, the computed mappings are journaled in a framed,
  checksummed write-ahead log (``digest-upgrade.wal``).  A torn final record
  (process killed while appending) is detected and ignored/truncated during
  recovery.  The atomic SQLite commit is the authoritative "complete commit
  basis"; the WAL commit frame is only a secondary marker.

* Physical object files (packs and loose objects) are never rewritten or
  renamed by the upgrade: the legacy loose file names stay in place and the
  alias/resolution layer maps both key names to the same bytes.  This removes
  an entire class of races with concurrent packing/writing processes.

The module also provides :class:`ReadTransaction`, a read-only transaction
pinned to a single SQLite snapshot together with the exact listing keys that
were visible when the transaction was opened.  The frozen listing is
materialised at open time, so later packing, cleaning or upgrading cannot
change what the transaction can see.
"""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import struct
import time
import uuid
import zlib
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .dataclasses import ObjectMeta
from .exceptions import NotExistent
from .utils import PackedObjectReader, compute_hash_and_size

if TYPE_CHECKING:
    from .container import Container

#: Legacy digest that the long-term repositories use.
SOURCE_HASH_TYPE = 'sha1'
#: New digest adopted by the upgraded repository.
TARGET_HASH_TYPE = 'sha256'

#: Length (in hex characters) of the digests we know about.
DIGEST_HEX_LENGTH = {'sha1': 40, 'sha256': 64}

#: Name of the upgrade write-ahead log, stored in the container folder.
WAL_FILENAME = 'digest-upgrade.wal'
#: Name of the advisory lock file used to make sure only one upgrader runs.
UPGRADE_LOCK_FILENAME = 'upgrade.lock'

#: WAL frame magic (``D``isk ``O``bjectstore ``U``pgrade ``W``AL version 1).
_WAL_MAGIC = b'DUW1'
#: Frame type: a single old->new mapping record.
_WAL_RECORD_MAP = 1
#: Frame type: the upgrade commit marker.
_WAL_RECORD_COMMIT = 2

#: How many consecutive identical scans (with no active pack lock) are required
#: before the atomic switch is performed.
_DEFAULT_SETTLE_ROUNDS = 3
#: Delay between convergence scans, in seconds.
_DEFAULT_SETTLE_INTERVAL = 0.1
#: Maximum time spent waiting for the legacy catalog to settle, in seconds.
_DEFAULT_SETTLE_TIMEOUT = 60.0
#: SQLite busy timeout for the upgrade connection, in seconds.
_DB_BUSY_TIMEOUT = 30.0


class UpgradeError(RuntimeError):
    """Raised when a digest upgrade cannot be performed or recovered."""


class UpgradeResult(dict):
    """Result of an upgrade call.

    It is a plain ``dict`` mapping every legacy key (e.g. SHA-1) to its new
    canonical key (SHA-256).  Additional metadata is available as attributes.
    """

    def __init__(
        self,
        mapping: dict[str, str],
        *,
        target_hash_type: str = TARGET_HASH_TYPE,
        source_hash_type: str = SOURCE_HASH_TYPE,
        committed: bool = True,
        already_upgraded: bool = False,
        upgrade_id: str | None = None,
    ) -> None:
        super().__init__(mapping)
        self.target_hash_type = target_hash_type
        self.source_hash_type = source_hash_type
        #: True if this call performed (or confirmed) the atomic switch.
        self.committed = committed
        #: True if the repository was already upgraded before the call.
        self.already_upgraded = already_upgraded
        self.upgrade_id = upgrade_id

    @property
    def mapping(self) -> dict[str, str]:
        """Return the legacy -> canonical mapping (the dict itself)."""
        return dict(self)


@dataclass
class RecoveryReport:
    """Outcome of an upgrade/WAL recovery pass."""

    status: str  # 'committed' (new listing) or 'old' (complete old listing)
    wal_records: int = 0
    wal_tail_truncated: bool = False
    stale_locks_removed: list[str] = field(default_factory=list)
    pack_tails_repaired: list[int] = field(default_factory=list)
    active_pack_locks: list[str] = field(default_factory=list)


def _is_hex_key(key: str, length: int) -> bool:
    """Return True if ``key`` is a hex digest of the given length."""
    return isinstance(key, str) and len(key) == length and all(c in '0123456789abcdef' for c in key)


class UpgradeWAL:
    """A framed, checksummed append-only write-ahead log for an upgrade.

    Frame layout (all integers big-endian)::

        magic(4) = b'DUW1' | type(1) | payload_len(4) | payload(JSON) | crc32(4)

    A process killed while appending can leave a frame with a truncated header,
    a truncated payload or a bad checksum.  :meth:`read_records` stops at the
    first such incomplete/torn tail and reports the byte offset of the last
    valid frame; :meth:`truncate_to_valid` removes the torn tail so that the
    log can be appended to again.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append_record(self, record_type: int, payload: dict[str, Any]) -> None:
        """Append one durable frame (flushed and fsynced)."""
        payload_bytes = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
        header = struct.pack('>BI', record_type, len(payload_bytes))
        crc = zlib.crc32(header + payload_bytes) & 0xFFFFFFFF
        frame = _WAL_MAGIC + header + payload_bytes + struct.pack('>I', crc)
        with open(self.path, 'ab') as handle:
            handle.write(frame)
            handle.flush()
            os.fsync(handle.fileno())

    def append_map(self, old_key: str, new_key: str, size: int, location: dict[str, Any]) -> None:
        """Append a mapping record."""
        self.append_record(
            _WAL_RECORD_MAP,
            {'kind': 'map', 'old': old_key, 'new': new_key, 'size': size, 'loc': location},
        )

    def append_commit(self, upgrade_id: str, count: int, target: str = TARGET_HASH_TYPE) -> None:
        """Append the commit marker."""
        self.append_record(
            _WAL_RECORD_COMMIT,
            {'kind': 'commit', 'upgrade_id': upgrade_id, 'count': count, 'target': target},
        )

    def read_records(self) -> tuple[list[dict[str, Any]], int, bool]:
        """Read all complete records.

        :return: ``(records, valid_end_offset, tail_torn)`` where
            ``valid_end_offset`` is the file offset right after the last fully
            valid frame and ``tail_torn`` is True if a partial/corrupt final
            frame was found.
        """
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
                # Not a valid frame boundary: treat the remainder as a torn tail.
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
        """Truncate the log to ``valid_end`` bytes and fsync."""
        with open(self.path, 'r+b') as handle:
            handle.truncate(valid_end)
            handle.flush()
            os.fsync(handle.fileno())


class DigestUpgrade:
    """Perform and recover a SHA-1 -> SHA-256 digest upgrade of a Container."""

    def __init__(
        self,
        container: Container,
        target_hash_type: str = TARGET_HASH_TYPE,
        source_hash_type: str = SOURCE_HASH_TYPE,
        callback: Callable[..., None] | None = None,
        settle_rounds: int = _DEFAULT_SETTLE_ROUNDS,
        settle_interval: float = _DEFAULT_SETTLE_INTERVAL,
        settle_timeout: float = _DEFAULT_SETTLE_TIMEOUT,
    ) -> None:
        self.container = container
        self.folder: Path = container.get_folder()
        self.index_path: Path = container._get_pack_index_path()
        self.target_hash_type = target_hash_type
        self.source_hash_type = source_hash_type
        self.callback = callback
        self.settle_rounds = max(1, int(settle_rounds))
        self.settle_interval = float(settle_interval)
        self.settle_timeout = float(settle_timeout)
        self.wal = UpgradeWAL(self.folder / WAL_FILENAME)
        self.lock_path = self.folder / UPGRADE_LOCK_FILENAME
        self._db: sqlite3.Connection | None = None
        self._lock_fd: int | None = None

    # ------------------------------------------------------------------ setup

    def _connect_db(self) -> sqlite3.Connection:
        """Return an autocommit sqlite connection to the pack index."""
        conn = sqlite3.connect(str(self.index_path), timeout=_DB_BUSY_TIMEOUT, isolation_level=None)
        conn.execute(f'PRAGMA busy_timeout = {int(_DB_BUSY_TIMEOUT * 1000)}')
        return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        """Create the upgrade tables if they do not exist yet."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS digest_alias (
                old_hashkey TEXT PRIMARY KEY,
                canonical_hashkey TEXT NOT NULL
            )
            """
        )
        conn.execute('CREATE INDEX IF NOT EXISTS idx_digest_alias_canonical ' 'ON digest_alias(canonical_hashkey)')
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS digest_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )

    def _read_state(self, conn: sqlite3.Connection) -> dict[str, str]:
        try:
            rows = conn.execute('SELECT key, value FROM digest_state').fetchall()
        except sqlite3.OperationalError:
            return {}
        return {str(k): str(v) for k, v in rows}

    def _write_config_hash_type(self, hash_type: str) -> None:
        """Atomically update ``config.json`` so new writes use ``hash_type``."""
        config_path = self.container._get_config_file()
        with open(config_path, encoding='utf8') as handle:
            config = json.load(handle)
        config['hash_type'] = hash_type
        upgrade_info = config.setdefault('digest_upgrade', {})
        upgrade_info['source_hash_type'] = self.source_hash_type
        upgrade_info['target_hash_type'] = self.target_hash_type
        upgrade_info['completed'] = True

        tmp_path = config_path.with_name(f'.config.json.tmp-{os.getpid()}-{uuid.uuid4().hex}')
        try:
            with open(tmp_path, 'w', encoding='utf8') as handle:
                json.dump(config, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, config_path)
            # Durably persist the directory entry change.
            dir_fd = os.open(self.folder, os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
        # Invalidate the Container's cached config so subsequent reads see it.
        self.container._config = None

    def _acquire_upgrade_lock(self) -> None:
        """Acquire the process-wide upgrade mutex (released on exit/crash)."""
        self._lock_fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(self._lock_fd)
            self._lock_fd = None
            raise UpgradeError(f'Another digest upgrade is already running for container {self.folder}') from exc

    def _release_upgrade_lock(self) -> None:
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(self._lock_fd)
                self._lock_fd = None

    # ------------------------------------------------------------- recovery

    def _pack_lock_held(self, lock_path: Path) -> bool:
        """Return True if a live process holds an flock on a pack lock file."""
        try:
            fd = os.open(lock_path, os.O_RDWR)
        except FileNotFoundError:
            return False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            # We acquired it: no live packer. Release immediately.
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        finally:
            os.close(fd)

    def clear_stale_pack_locks(self) -> tuple[list[str], list[str]]:
        """Remove pack lock files left behind by a crashed packer.

        Lock files that are still flock-held by a live process are left alone.
        :return: ``(removed, active)`` lists of pack ids/filenames.
        """
        removed: list[str] = []
        active: list[str] = []
        pack_folder = self.container._get_pack_folder()
        if not pack_folder.exists():
            return removed, active
        for name in os.listdir(pack_folder):
            if not name.endswith('.lock'):
                continue
            lock_path = pack_folder / name
            if self._pack_lock_held(lock_path):
                active.append(name)
                continue
            try:
                lock_path.unlink()
                removed.append(name)
            except FileNotFoundError:
                pass
        return removed, active

    def repair_pack_tails(self, conn: sqlite3.Connection | None = None) -> list[int]:
        """Truncate unreferenced trailing bytes of pack files.

        A pack write appends object bytes and only afterwards inserts the index
        row and commits.  A crash in between can leave a partial (or complete
        but uncommitted) object tail with no index entry.  Such bytes are never
        readable through the index; this removes them so the tail cannot be
        mistaken for data and so later appends start from the true end of the
        committed catalog.
        """
        own_conn = conn is None
        if own_conn:
            conn = self._connect_db()
        repaired: list[int] = []
        try:
            pack_folder = self.container._get_pack_folder()
            if not pack_folder.exists():
                return repaired
            for name in os.listdir(pack_folder):
                if not self.container._is_valid_pack_id(name):
                    continue
                pack_path = pack_folder / name
                if not pack_path.is_file():
                    continue
                pack_id = int(name)
                row = conn.execute(
                    'SELECT COALESCE(MAX(offset + length), 0) FROM db_object WHERE pack_id = ?',
                    (pack_id,),
                ).fetchone()
                indexed_end = int(row[0]) if row else 0
                try:
                    file_size = pack_path.stat().st_size
                except FileNotFoundError:
                    continue
                if file_size > indexed_end:
                    with open(pack_path, 'r+b') as handle:
                        handle.truncate(indexed_end)
                        handle.flush()
                        os.fsync(handle.fileno())
                    repaired.append(pack_id)
        finally:
            if own_conn:
                conn.close()
        return repaired

    def recover(self, *, repair_tails: bool = True) -> RecoveryReport:
        """Recover from an interrupted upgrade/crash.

        The recovery decision is based on the atomic SQLite commit basis:

        * if ``digest_state.active_hash_type`` is already the target digest,
          the upgrade is confirmed and must never be rolled back; config is
          reconciled and the report says ``committed``;
        * otherwise no complete switch basis exists: the catalog is still the
          complete old listing (the switch transaction is atomic), the torn WAL
          tail is discarded and stale locks / pack tails are cleaned.
        """
        records, valid_end, tail_torn = self.wal.read_records()
        wal_count = len(records)
        if tail_torn:
            try:
                self.wal.truncate_to_valid(valid_end)
            except OSError:
                # The log may be on a read-only/odd filesystem; the parser
                # already ignores the torn tail.
                pass

        conn = self._connect_db()
        try:
            self._ensure_schema(conn)
            state = self._read_state(conn)
            status = state.get('active_hash_type')
            if status == self.target_hash_type:
                # Confirmed upgrade: never roll back. Reconcile config.json.
                try:
                    config_hash = self._read_config_hash_type()
                    if config_hash != self.target_hash_type:
                        self._write_config_hash_type(self.target_hash_type)
                except (OSError, json.JSONDecodeError):
                    pass
                removed, active = self.clear_stale_pack_locks()
                tails = self.repair_pack_tails(conn) if repair_tails else []
                return RecoveryReport(
                    status='committed',
                    wal_records=wal_count,
                    wal_tail_truncated=tail_torn,
                    stale_locks_removed=removed,
                    pack_tails_repaired=tails,
                    active_pack_locks=active,
                )

            # No complete commit basis: stay on the complete old listing.
            removed, active = self.clear_stale_pack_locks()
            tails = self.repair_pack_tails(conn) if repair_tails else []
            return RecoveryReport(
                status='old',
                wal_records=wal_count,
                wal_tail_truncated=tail_torn,
                stale_locks_removed=removed,
                pack_tails_repaired=tails,
                active_pack_locks=active,
            )
        finally:
            conn.close()

    def _read_config_hash_type(self) -> str:
        with open(self.container._get_config_file(), encoding='utf8') as handle:
            return str(json.load(handle).get('hash_type', SOURCE_HASH_TYPE))

    # ------------------------------------------------------------- scanning

    def _is_source_key(self, key: str) -> bool:
        return _is_hex_key(key, DIGEST_HEX_LENGTH.get(self.source_hash_type, 40))

    def _scan_legacy_locations(self, conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
        """Return all currently-known source-digest objects and locations.

        Packed objects come from the index; loose-only objects from the
        filesystem.  Objects that are both packed and loose are reported via
        their index location (the loose copy is ignored for hashing).
        """
        locations: dict[str, dict[str, Any]] = {}
        packed_keys: set[str] = set()
        cursor = conn.execute('SELECT hashkey, pack_id, offset, length, compressed, size FROM db_object')
        for hashkey, pack_id, offset, length, compressed, size in cursor:
            packed_keys.add(hashkey)
            if self._is_source_key(hashkey):
                locations[hashkey] = {
                    'kind': 'packed',
                    'pack_id': int(pack_id),
                    'offset': int(offset),
                    'length': int(length),
                    'compressed': bool(compressed),
                    'size': int(size) if size is not None else None,
                }

        for loose_key in self.container._list_loose():
            if not self._is_source_key(loose_key):
                continue
            if loose_key in packed_keys or loose_key in locations:
                continue
            loose_path = self.container._get_loose_path_from_hashkey(loose_key)
            locations[loose_key] = {'kind': 'loose', 'path': str(loose_path)}
        return locations

    def _hash_location(self, location: dict[str, Any]) -> tuple[str, int]:
        """Compute the target digest and uncompressed size of one location."""
        close_handle: Any = None
        reader: Any
        if location['kind'] == 'packed':
            pack_path = self.container._get_pack_path_from_pack_id(str(location['pack_id']))
            handle = open(pack_path, mode='rb')  # pylint: disable=consider-using-with
            close_handle = handle
            reader = PackedObjectReader(
                fhandle=handle,
                offset=location['offset'],
                length=location['length'],
            )
            if location['compressed']:
                reader = self.container._get_stream_decompresser()(reader)
        else:
            handle = open(location['path'], mode='rb')  # pylint: disable=consider-using-with
            close_handle = handle
            reader = handle
        try:
            new_key, size = compute_hash_and_size(reader, self.target_hash_type)
            return new_key, size
        finally:
            if close_handle is not None:
                try:
                    close_handle.close()
                except OSError:
                    pass

    def _emit_callback(self, action: str, value: Any) -> None:
        if self.callback is not None:
            self.callback(action, value)

    # ----------------------------------------------------------------- run

    def run(self) -> UpgradeResult:
        """Run (or resume) the upgrade to the target digest.

        This method is idempotent and crash-safe: if the upgrade was already
        committed it simply returns the durable legacy->canonical mapping.
        """
        # Deal with a possible interrupted run / crashed packer first (its
        # recovery also reconciles the WAL tail and stale lock/pack state).
        self.recover()

        conn = self._connect_db()
        self._db = conn
        try:
            self._ensure_schema(conn)
            state = self._read_state(conn)
            active = state.get('active_hash_type')

            if active == self.target_hash_type:
                # Confirmed upgrade: never roll back. Reconcile any legacy
                # objects that appeared after the commit (e.g. a concurrent
                # writer that adopted the old key just before the switch) and
                # then return the durable full mapping.
                late = self._reconcile_late_legacy(conn, max_rounds=5)
                mapping = self._load_alias_mapping(conn)
                mapping.update(late)
                self._emit_callback('close', None)
                return UpgradeResult(
                    mapping,
                    target_hash_type=self.target_hash_type,
                    source_hash_type=self.source_hash_type,
                    committed=True,
                    already_upgraded=True,
                    upgrade_id=state.get('upgrade_id'),
                )

            if active is not None and active != self.source_hash_type:
                raise UpgradeError(
                    f'Container active digest is {active!r}, cannot upgrade from '
                    f'{self.source_hash_type!r} to {self.target_hash_type!r}'
                )

            self._acquire_upgrade_lock()
            try:
                records = self._migrate_until_settled(conn)
                if not records:
                    # Nothing to upgrade: still perform the state/config switch so
                    # that a SHA-1-empty repository becomes a SHA-256 one.
                    upgrade_id = uuid.uuid4().hex
                    self._atomic_switch(conn, records, upgrade_id)
                    self.wal.append_commit(upgrade_id, 0, self.target_hash_type)
                    self._write_config_hash_type(self.target_hash_type)
                    self._emit_callback('close', None)
                    return UpgradeResult(
                        {},
                        target_hash_type=self.target_hash_type,
                        source_hash_type=self.source_hash_type,
                        upgrade_id=upgrade_id,
                    )

                upgrade_id = uuid.uuid4().hex
                self._atomic_switch(conn, records, upgrade_id)
                # Commit marker in the WAL (secondary commit basis / audit trail).
                self.wal.append_commit(upgrade_id, len(records), self.target_hash_type)
                # Flip the config only after the atomic catalog commit is durable.
                self._write_config_hash_type(self.target_hash_type)

                # Bounded catch-up for objects produced by a concurrent process
                # in the tiny window around the switch.  The required scenario
                # completes its write+pack before the switch thanks to the
                # convergence wait above; this is a safety net.
                late = self._reconcile_late_legacy(conn)

                result_mapping: dict[str, str] = {old_key: record['new'] for old_key, record in records.items()}
                result_mapping.update(late)

                self._emit_callback('close', None)
                return UpgradeResult(
                    result_mapping,
                    target_hash_type=self.target_hash_type,
                    source_hash_type=self.source_hash_type,
                    upgrade_id=upgrade_id,
                )
            finally:
                self._release_upgrade_lock()
        finally:
            conn.close()
            self._db = None

    def _load_alias_mapping(self, conn: sqlite3.Connection) -> dict[str, str]:
        try:
            rows = conn.execute('SELECT old_hashkey, canonical_hashkey FROM digest_alias').fetchall()
        except sqlite3.OperationalError:
            return {}
        return {str(old): str(new) for old, new in rows}

    def _migrate_until_settled(self, conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
        """Discover and hash legacy objects until the catalog is quiescent.

        Returns a mapping ``old_key -> record`` (record contains ``new`` and
        ``loc``).  New objects appearing while another process writes/packs are
        picked up by later scans, which is what allows a concurrent write and
        pack to be included in the single atomic switch.
        """
        records: dict[str, dict[str, Any]] = {}
        deadline = time.monotonic() + self.settle_timeout
        stable_rounds = 0
        last_count = -1
        init_emitted = False

        while True:
            locations = self._scan_legacy_locations(conn)
            if not init_emitted:
                self._emit_callback(
                    'init',
                    {
                        'total': len(locations),
                        'description': f'Upgrading hash type {self.source_hash_type} -> {self.target_hash_type}',
                    },
                )
                init_emitted = True

            new_keys = [key for key in locations if key not in records]
            for old_key in new_keys:
                location = locations[old_key]
                new_key, size = self._hash_location(location)
                if not _is_hex_key(new_key, DIGEST_HEX_LENGTH[self.target_hash_type]):
                    raise UpgradeError(f'Computed target digest {new_key!r} is not a valid {self.target_hash_type} key')
                record = {'old': old_key, 'new': new_key, 'size': size, 'loc': location}
                records[old_key] = record
                # Journal before the catalog switch; a torn tail is tolerated.
                self.wal.append_map(old_key, new_key, size, location)
                self._emit_callback('update', size if size is not None else 1)

            removed, active_locks = self.clear_stale_pack_locks()
            if removed:
                # Stale lock files do not affect correctness; nothing else to do.
                pass
            count = len(locations)
            if count == last_count and not active_locks and not new_keys:
                stable_rounds += 1
            else:
                stable_rounds = 0
            last_count = count

            if stable_rounds >= self.settle_rounds:
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(self.settle_interval)

        return records

    def _atomic_switch(
        self,
        conn: sqlite3.Connection,
        records: dict[str, dict[str, Any]],
        upgrade_id: str,
    ) -> None:
        """Atomically rewrite the catalog to the new key space and set state."""
        self._ensure_schema(conn)
        conn.execute('BEGIN IMMEDIATE')
        try:
            for old_key, record in records.items():
                new_key = record['new']
                # Rewrite the canonical index row when present (packed object).
                conn.execute('UPDATE db_object SET hashkey = ? WHERE hashkey = ?', (new_key, old_key))
                # Persist the legacy alias (also covers loose-only objects that
                # have no db_object row).
                conn.execute(
                    'INSERT INTO digest_alias (old_hashkey, canonical_hashkey) VALUES (?, ?) '
                    'ON CONFLICT(old_hashkey) DO UPDATE SET canonical_hashkey = excluded.canonical_hashkey',
                    (old_key, new_key),
                )
            conn.execute(
                'INSERT INTO digest_state (key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                ('active_hash_type', self.target_hash_type),
            )
            conn.execute(
                'INSERT INTO digest_state (key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                ('source_hash_type', self.source_hash_type),
            )
            conn.execute(
                'INSERT INTO digest_state (key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                ('upgrade_id', upgrade_id),
            )
            conn.commit()
            # Best-effort checkpoint so the committed new catalog is also in the
            # main index file.  PASSIVE never blocks on old reader snapshots;
            # in WAL mode the commit itself is already durable regardless.
            try:
                conn.execute('PRAGMA wal_checkpoint(PASSIVE)')
            except sqlite3.Error:
                pass
        except Exception:
            conn.rollback()
            raise

    def _reconcile_late_legacy(self, conn: sqlite3.Connection, max_rounds: int = 3) -> dict[str, str]:
        """Migrate legacy keys that appeared after the atomic switch.

        This is a safety net for producers that committed in the switch window.
        Each residual batch is committed atomically and adds its aliases; the
        active listing digest stays the target one throughout.

        :return: mapping ``legacy_key -> canonical_key`` for the objects it
            migrated in this call.
        """
        migrated: dict[str, str] = {}
        for _ in range(max_rounds):
            locations = self._scan_legacy_locations(conn)
            alias_old = {str(row[0]) for row in conn.execute('SELECT old_hashkey FROM digest_alias')}
            residual = {k: loc for k, loc in locations.items() if k not in alias_old}
            if not residual:
                return migrated
            records: dict[str, dict[str, Any]] = {}
            for old_key, location in residual.items():
                new_key, size = self._hash_location(location)
                records[old_key] = {'old': old_key, 'new': new_key, 'size': size, 'loc': location}
                migrated[old_key] = new_key
                self.wal.append_map(old_key, new_key, size, location)
            upgrade_id = uuid.uuid4().hex
            self._atomic_switch(conn, records, upgrade_id)
            self.wal.append_commit(upgrade_id, len(records), self.target_hash_type)
        return migrated


# ---------------------------------------------------------------------------
# Read transactions (snapshot-pinned)
# ---------------------------------------------------------------------------

_MISSING_META = ObjectMeta(
    type=None,  # type: ignore[arg-type]
    size=None,
    pack_id=None,
    pack_compressed=None,
    pack_offset=None,
    pack_length=None,
)


class ReadTransaction:
    """A read-only transaction pinned to a complete point-in-time catalog.

    Instances are created with :meth:`Container.read_transaction` (or
    :func:`open_read_transaction`).  At construction the SQLite read snapshot
    is established and the full listing keys of that point in time are
    materialised.  Afterwards the transaction keeps returning exactly those
    keys and can keep reading them even if other processes pack, write or
    finish the upgrade.

    The object read methods mirror the read API of :class:`Container`:
    :meth:`list_all_objects`, :meth:`has_object`, :meth:`has_objects`,
    :meth:`get_object_content`, :meth:`get_object_stream`,
    :meth:`get_object_stream_and_meta`, :meth:`get_objects_content`,
    :meth:`get_objects_meta` and :meth:`get_object_meta`.

    The transaction should be closed with :meth:`close` or used as a context
    manager.  Keeping it open never blocks writers, packers or the upgrade in
    SQLite WAL mode.
    """

    def __init__(self, container: Container) -> None:
        self._container = container
        self._index_path: Path = container._get_pack_index_path()
        self._closed = False
        # A dedicated connection: autocommit driver mode with an explicit
        # BEGIN so that every statement shares one WAL snapshot.
        self._conn = sqlite3.connect(
            f'file:{self._index_path}?mode=rw',
            uri=True,
            timeout=_DB_BUSY_TIMEOUT,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.execute(f'PRAGMA busy_timeout = {int(_DB_BUSY_TIMEOUT * 1000)}')
        self._conn.execute('BEGIN')
        # The first read establishes the snapshot. Read the upgrade state first
        # so the era decision is part of the same atomic snapshot.
        self._era = self._read_era_in_snapshot()
        self._keys: tuple[str, ...] = self._capture_keys()
        self._key_set = frozenset(self._keys)

    # ------------------------------------------------------------- snapshot

    def _table_exists(self, name: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
        return row is not None

    def _read_era_in_snapshot(self) -> str:
        if self._table_exists('digest_state'):
            row = self._conn.execute("SELECT value FROM digest_state WHERE key='active_hash_type'").fetchone()
            if row is not None:
                return str(row[0])
        # No upgrade state: derive from the config file (best effort; the
        # config is reconciled by recovery after a crash in the switch window).
        try:
            with open(self._container._get_config_file(), encoding='utf8') as handle:
                return str(json.load(handle).get('hash_type', SOURCE_HASH_TYPE))
        except OSError:
            return SOURCE_HASH_TYPE

    def _alias_maps_in_snapshot(self) -> tuple[dict[str, str], dict[str, str]]:
        old_to_new: dict[str, str] = {}
        new_to_old: dict[str, str] = {}
        if not self._table_exists('digest_alias'):
            return old_to_new, new_to_old
        for old, new in self._conn.execute('SELECT old_hashkey, canonical_hashkey FROM digest_alias'):
            old_to_new[str(old)] = str(new)
            new_to_old[str(new)] = str(old)
        return old_to_new, new_to_old

    def _capture_keys(self) -> tuple[str, ...]:
        """Materialise the listing visible in this snapshot.

        In the old era this is the union of the indexed SHA-1 keys and the
        loose SHA-1 file names.  In the new era indexed keys are SHA-256
        canonical keys and legacy loose file names are translated through the
        snapshot alias table so that every object appears exactly once under
        its SHA-256 key.
        """
        keys: set[str] = set()
        db_keys: set[str] = set()
        for (hashkey,) in self._conn.execute('SELECT hashkey FROM db_object'):
            db_keys.add(str(hashkey))
            keys.add(str(hashkey))

        old_to_new, _ = self._alias_maps_in_snapshot()
        for loose_key in self._container._list_loose():
            if self._era == TARGET_HASH_TYPE and loose_key in old_to_new:
                canonical = old_to_new[loose_key]
                if canonical not in db_keys:
                    keys.add(canonical)
                # If the canonical key is already indexed (packed copy), the
                # object is already listed once via the DB.
            else:
                keys.add(loose_key)
        return tuple(sorted(keys))

    @property
    def era(self) -> str:
        """The digest era (``'sha1'`` or ``'sha256'``) of this snapshot."""
        return self._era

    @property
    def keys(self) -> tuple[str, ...]:
        """The frozen listing keys as a tuple (a copy)."""
        return self._keys

    def __len__(self) -> int:
        return len(self._keys)

    # -------------------------------------------------------------- public

    def list_all_objects(self) -> Iterator[str]:
        """Iterate over the frozen listing keys (one per object at open time)."""
        yield from self._keys

    def list_objects(self) -> tuple[str, ...]:
        """Return the frozen listing keys as a tuple."""
        return self._keys

    def has_object(self, hashkey: str) -> bool:
        """Return whether ``hashkey`` was present in the frozen snapshot."""
        return hashkey in self._key_set

    def has_objects(self, hashkeys: list[str] | tuple[str, ...]) -> list[bool]:
        """Return existence flags for the requested keys against the snapshot."""
        return [hashkey in self._key_set for hashkey in hashkeys]

    def close(self) -> None:
        """Release the snapshot connection."""
        if not self._closed:
            self._closed = True
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> ReadTransaction:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # pragma: no cover - defensive
            pass

    # ------------------------------------------------------------- locating

    def _missing_meta(self) -> ObjectMeta:
        return ObjectMeta(
            type=None,  # type: ignore[arg-type]
            size=None,
            pack_id=None,
            pack_compressed=None,
            pack_offset=None,
            pack_length=None,
        )

    def _snapshot_row(self, key: str) -> tuple[Any, ...] | None:
        return self._conn.execute(
            'SELECT pack_id, offset, length, compressed, size FROM db_object WHERE hashkey = ?',
            (key,),
        ).fetchone()

    def _loose_candidate_paths(self, key: str) -> list[Path]:
        """Physical loose paths that may hold ``key``'s bytes.

        Uses the snapshot alias table so a canonical SHA-256 key can locate a
        loose file still stored under its legacy SHA-1 name.
        """
        candidates: list[str] = [key]
        old_to_new, new_to_old = self._alias_maps_in_snapshot()
        if key in old_to_new:
            candidates.append(old_to_new[key])
        if key in new_to_old:
            candidates.append(new_to_old[key])
        paths: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            paths.append(self._container._get_loose_path_from_hashkey(candidate))
        return paths

    def _meta_from_row(self, row: tuple[Any, ...]) -> ObjectMeta:
        pack_id, offset, length, compressed, size = row
        from .container import ObjectType  # local import to avoid cycle

        return ObjectMeta(
            type=ObjectType.PACKED,
            size=int(size) if size is not None else None,
            pack_id=int(pack_id),
            pack_compressed=bool(compressed),
            pack_offset=int(offset),
            pack_length=int(length),
        )

    def get_object_meta(self, hashkey: str) -> ObjectMeta:
        """Return metadata for ``hashkey`` as visible in the snapshot."""
        if hashkey not in self._key_set:
            raise NotExistent(f'No object with hash key {hashkey} in this read transaction')
        row = self._snapshot_row(hashkey)
        if row is not None:
            return self._meta_from_row(row)
        for path in self._loose_candidate_paths(hashkey):
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                continue
            from .container import ObjectType  # local import to avoid cycle

            return ObjectMeta(
                type=ObjectType.LOOSE,
                size=size,
                pack_id=None,
                pack_compressed=None,
                pack_offset=None,
                pack_length=None,
            )
        # The physical copy may have moved (concurrent packing/cleanup after
        # the snapshot). Resolve through the latest committed catalog.
        located = self._live_locate(hashkey)
        if located is not None:
            return located[0]
        raise NotExistent(f'No object with hash key {hashkey} in this read transaction')

    def _live_locate(self, key: str) -> tuple[ObjectMeta, Callable[[], tuple[Any, Callable[[], None]]]] | None:
        """Fallback resolution against the current committed catalog.

        Only used for keys that belong to the frozen view but whose physical
        location changed after the snapshot (e.g. a concurrent pack deleted
        the loose copy).  Content bytes are unchanged by packing/upgrade.
        """
        conn = sqlite3.connect(str(self._index_path), timeout=_DB_BUSY_TIMEOUT)
        try:
            self._ensure_alias_table(conn)
            row = conn.execute(
                'SELECT pack_id, offset, length, compressed, size FROM db_object WHERE hashkey=?',
                (key,),
            ).fetchone()
            lookup_keys = [key]
            if row is None:
                alias = conn.execute(
                    'SELECT old_hashkey, canonical_hashkey FROM digest_alias '
                    'WHERE old_hashkey=? OR canonical_hashkey=?',
                    (key, key),
                ).fetchall()
                for old, new in alias:
                    lookup_keys.extend([str(old), str(new)])
                for candidate in lookup_keys:
                    row = conn.execute(
                        'SELECT pack_id, offset, length, compressed, size FROM db_object WHERE hashkey=?',
                        (candidate,),
                    ).fetchone()
                    if row is not None:
                        break
            if row is not None:
                meta = self._row_meta_with_conn(row)
                pack_id, offset, length, compressed = row[0], row[1], row[2], row[3]

                def opener() -> tuple[Any, Callable[[], None]]:
                    pack_path = self._container._get_pack_path_from_pack_id(str(pack_id))
                    handle = open(pack_path, 'rb')  # pylint: disable=consider-using-with
                    reader: Any = PackedObjectReader(fhandle=handle, offset=int(offset), length=int(length))
                    if bool(compressed):
                        reader = self._container._get_stream_decompresser()(reader)
                    return reader, handle.close

                return meta, opener

            for candidate in lookup_keys:
                path = self._container._get_loose_path_from_hashkey(candidate)
                if path.exists():
                    size = path.stat().st_size
                    from .container import ObjectType

                    meta = ObjectMeta(
                        type=ObjectType.LOOSE,
                        size=size,
                        pack_id=None,
                        pack_compressed=None,
                        pack_offset=None,
                        pack_length=None,
                    )

                    def opener(path: Path = path) -> tuple[Any, Callable[[], None]]:
                        handle = open(path, 'rb')  # pylint: disable=consider-using-with
                        return handle, handle.close

                    return meta, opener
            return None
        finally:
            conn.close()

    @staticmethod
    def _ensure_alias_table(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS digest_alias (
                old_hashkey TEXT PRIMARY KEY,
                canonical_hashkey TEXT NOT NULL
            )
            """
        )

    def _row_meta_with_conn(self, row: tuple[Any, ...]) -> ObjectMeta:
        pack_id, offset, length, compressed, size = row
        from .container import ObjectType

        return ObjectMeta(
            type=ObjectType.PACKED,
            size=int(size) if size is not None else None,
            pack_id=int(pack_id),
            pack_compressed=bool(compressed),
            pack_offset=int(offset),
            pack_length=int(length),
        )

    @contextmanager
    def get_object_stream_and_meta(self, hashkey: str) -> Iterator[tuple[Any, ObjectMeta]]:
        """Yield ``(stream, meta)`` for a frozen-view key."""
        if hashkey not in self._key_set:
            raise NotExistent(f'No object with hash key {hashkey} in this read transaction')

        row = self._snapshot_row(hashkey)
        if row is not None:
            meta = self._meta_from_row(row)
            pack_id, offset, length, compressed = row[0], row[1], row[2], row[3]
            pack_path = self._container._get_pack_path_from_pack_id(str(pack_id))
            handle = open(pack_path, 'rb')  # pylint: disable=consider-using-with
            try:
                reader: Any = PackedObjectReader(fhandle=handle, offset=int(offset), length=int(length))
                if bool(compressed):
                    reader = self._container._get_stream_decompresser()(reader)
                yield reader, meta
            finally:
                handle.close()
            return

        for path in self._loose_candidate_paths(hashkey):
            try:
                handle = open(path, 'rb')  # pylint: disable=consider-using-with
            except FileNotFoundError:
                continue
            try:
                size = os.fstat(handle.fileno()).st_size
                from .container import ObjectType

                meta = ObjectMeta(
                    type=ObjectType.LOOSE,
                    size=size,
                    pack_id=None,
                    pack_compressed=None,
                    pack_offset=None,
                    pack_length=None,
                )
                yield handle, meta
            finally:
                handle.close()
            return

        located = self._live_locate(hashkey)
        if located is None:
            raise NotExistent(f'No object with hash key {hashkey} in this read transaction')
        meta, opener = located
        stream, closer = opener()
        try:
            yield stream, meta
        finally:
            closer()

    @contextmanager
    def get_object_stream(self, hashkey: str) -> Iterator[Any]:
        """Yield a readable stream for a frozen-view key."""
        with self.get_object_stream_and_meta(hashkey) as (stream, _meta):
            yield stream

    def get_object_content(self, hashkey: str) -> bytes:
        """Return the full content of a frozen-view key."""
        with self.get_object_stream(hashkey) as stream:
            return stream.read()

    #: Convenience alias mirroring generic key-value naming.
    get_object = get_object_content

    def _iter_objects_stream_and_meta(
        self, hashkeys: Iterable[str], skip_if_missing: bool
    ) -> Iterator[tuple[str, Any, ObjectMeta]]:
        for hashkey in hashkeys:
            if hashkey in self._key_set:
                with self.get_object_stream_and_meta(hashkey) as (stream, meta):
                    yield hashkey, stream, meta
            elif not skip_if_missing:
                yield hashkey, None, self._missing_meta()

    @contextmanager
    def get_objects_stream_and_meta(
        self, hashkeys: Iterable[str], skip_if_missing: bool = True
    ) -> Iterator[Iterator[tuple[str, Any, ObjectMeta]]]:
        """Context manager yielding a generator of ``(requested_key, stream, meta)``.

        Mirrors :meth:`Container.get_objects_stream_and_meta` but every lookup is
        served from the frozen snapshot.
        """
        generator = self._iter_objects_stream_and_meta(hashkeys, skip_if_missing)
        try:
            yield generator
        finally:
            generator.close()

    def get_objects_content(
        self, hashkeys: list[str] | tuple[str, ...], skip_if_missing: bool = True
    ) -> dict[str, bytes | None]:
        """Read several keys; the returned dict is keyed by the requested keys."""
        retrieved: dict[str, bytes | None] = {}
        for hashkey in hashkeys:
            try:
                retrieved[hashkey] = self.get_object_content(hashkey)
            except NotExistent:
                if not skip_if_missing:
                    retrieved[hashkey] = None
        return retrieved

    def get_objects_meta(
        self, hashkeys: Iterable[str], skip_if_missing: bool = True
    ) -> Iterator[tuple[str, ObjectMeta]]:
        """Yield ``(requested_key, meta)`` pairs for the requested keys."""
        for hashkey in hashkeys:
            if hashkey in self._key_set:
                try:
                    yield hashkey, self.get_object_meta(hashkey)
                except NotExistent:
                    if not skip_if_missing:
                        yield hashkey, self._missing_meta()
            elif not skip_if_missing:
                yield hashkey, self._missing_meta()


def open_read_transaction(container: Container) -> ReadTransaction:
    """Open a :class:`ReadTransaction` on ``container``."""
    return ReadTransaction(container)


#: Alternative class names for the snapshot read transaction.
SnapshotTransaction = ReadTransaction
ReadOnlyTransaction = ReadTransaction


def upgrade_container(
    folder_or_container: str | Path | Container,
    target_hash_type: str = TARGET_HASH_TYPE,
    source_hash_type: str = SOURCE_HASH_TYPE,
    callback: Callable[..., None] | None = None,
    hash_type: str | None = None,
    **kwargs: Any,
) -> UpgradeResult:
    """Convenience entry point: upgrade the repository at ``folder_or_container``.

    A :class:`~disk_objectstore.Container` may be passed directly.  The returned
    :class:`UpgradeResult` is a dict mapping legacy keys to new canonical keys.
    ``hash_type`` is accepted as an alias for ``target_hash_type``.
    """
    from .container import Container  # local import to avoid a cycle

    if hash_type is not None:
        target_hash_type = hash_type
    if isinstance(folder_or_container, Container):
        container = folder_or_container
        owns_container = False
    else:
        container = Container(folder_or_container)
        owns_container = True
    try:
        upgrader = DigestUpgrade(
            container,
            target_hash_type=target_hash_type,
            source_hash_type=source_hash_type,
            callback=callback,
            **kwargs,
        )
        return upgrader.run()
    finally:
        if owns_container:
            container.close()


#: Alternative name for the path/container entry point.
upgrade_repository = upgrade_container
