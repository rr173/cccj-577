"""Binary repair material for a set of eight pack files.

Motivation
----------
A :class:`~disk_objectstore.Container` keeps its pack files (and the SQLite
index) on one site and ships copies to a remote medium.  The remote medium is
unreliable: individual bytes of a pack may be overwritten, a pack may be
truncated at the end, or a whole pack may be lost.  Without redundancy the
site cannot tell *which* pack/segment is damaged, cannot rebuild a lost pack,
and cannot read even a small range of an object's original content.

This module implements a self-contained repair set for **eight** pack files:

* Every pack is cut into 64 KiB *segments* numbered from the start of the
  pack; the last segment may be shorter.
* For every segment number, the eight segments are protected by two parity
  chunks (a systematic ``[10, 8]`` Cauchy Reed-Solomon code over GF(2**8)).
  Hence up to two damaged pack segments with the same segment number can be
  rebuilt.
* A SHA-256 digest per stored segment lets the reader determine the damaged
  pack numbers and segment numbers without any guesswork.
* Compressed objects are accompanied by a sparse table of DEFLATE restart
  points plus the 32 KiB decompression window that precedes each of them.  A
  reviewer can therefore fetch any 32 KiB range of the *original* object with
  a small, bounded number of bytes from the remote medium, even if the object's
  own pack is missing and one further pack is missing.
* A small (well below 4 KiB) *credential* authenticates the manifest and the
  expected pack digests.  It can be carried with the work order and is used to
  detect tampering/corruption of the repair material itself.

The original packs and the original SQLite index are only ever opened for
reading.

Public interface
----------------
:func:`select_packs`
    Choose (by default the eight largest) pack files of a container.
:func:`create_repair_set` (alias :func:`seal`)
    Validate the selected packs against the index and write a repair set.
:class:`DirectorySource`, :class:`MemorySource`
    Bytes-by-(name, offset, length) access to a *remote* medium; the reference
    implementations are also what the tests use.
:class:`RepairSetReader` (alias :class:`RepairClient`)
    Reads a repair set through a source; :meth:`~RepairSetReader.sample`
    returns original object bytes for a half-open range, and
    :meth:`~RepairSetReader.recover` writes the eight byte-identical packs.
:func:`sample`, :func:`recover`, :func:`detect_damage`
    Convenience wrappers.

Error handling
--------------
``RepairSealError`` is raised while sealing if the repository contradicts the
index (length or digest mismatch, a compressed stream that does not end inside
its object, a missing checksum trailer, overlapping objects, ...).  Such data
is never accepted as a pristine original.

``RepairDataError`` is raised when the repair material itself is malformed:
truncated files, corrupted identifiers, checksums that do not match, records
that point outside the file they refer to, or a manifest that does not match
the credential.

``UnrecoverableError`` is raised when the surviving pack data plus the repair
material are insufficient to verify/reconstruct the requested pack/range; no
guessed bytes are ever returned.

Every public operation is stateless with respect to the process: after a
failure the same process can immediately serve the next request.
"""

from __future__ import annotations

import hashlib
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

from ._repair_codec import (
    PACK_COUNT,
    PARITY_COUNT,
    SEGMENT_SIZE,
    DeflateParseError,
    decode_missing,
    deflate_block_starts,
    encode_parity,
    inflate_prefix,
    inflate_span,
    segment_digest,
)

if TYPE_CHECKING:
    from .container import Container

__all__ = (
    'DirectorySource',
    'InvalidRange',
    'MemorySource',
    'ObjectNotFound',
    'PackInfo',
    'RecoveryReport',
    'RepairClient',
    'RepairDataError',
    'RepairError',
    'RepairSealError',
    'RepairSetInfo',
    'RepairSetReader',
    'SealedPack',
    'UnrecoverableError',
    'create_repair_set',
    'detect_damage',
    'open_repair_set',
    'recover',
    'sample',
    'seal',
    'select_packs',
)

#: Size of one segment on the remote medium.
SEG_SIZE = SEGMENT_SIZE
#: Number of packs in a repair set.
SET_SIZE = PACK_COUNT

#: Target spacing (in compressed bytes) between two DEFLATE restart points.
DEFAULT_RESTART_SPACING = 512 * 1024
#: Deflate window: a restart point needs at most this many preceding bytes.
RESTART_WINDOW = 32768

MANIFEST_NAME = 'repair-manifest.bin'
PARITY_NAME = 'repair-parity.bin'
WINDOWS_NAME = 'repair-windows.bin'
CREDENTIAL_NAME = 'repair-credential.bin'

_MANIFEST_MAGIC = b'DOSREP01'
_MANIFEST_VERSION = 1
_HEADER_STRUCT = struct.Struct('<8sHHQQQ16s32sI')
_HEADER_SIZE = _HEADER_STRUCT.size  # 80
_HEADER_CRC = struct.Struct('<I')
_SECTION_STRUCT = struct.Struct('<4sHHQQI')
_SECTION_COUNT = struct.Struct('<I')

_CREDENTIAL_MAGIC = b'DOSCRD01'
_CREDENTIAL_VERSION = 1
_CREDENTIAL_HEADER = struct.Struct('<8sHH16sQ32sQ32sQ32sQQ')
_CREDENTIAL_PACK = struct.Struct('<IQ32s')

_PACK_STRUCT = struct.Struct('<IQ32sII')
_OBJECT_STRUCT = struct.Struct('<BBI32sQQQII')
_RESTART_STRUCT = struct.Struct('<QQQI32s')
_PARITY_STRUCT = struct.Struct('<QII32s32s')

_FLAG_COMPRESSED = 1


class RepairError(Exception):
    """Base class for all errors raised by the repair module."""


class RepairSealError(RepairError):
    """The source repository contradicts its index; refusing to seal it."""


class RepairDataError(RepairError):
    """The repair material is truncated, corrupted or internally inconsistent."""


class UnrecoverableError(RepairError):
    """Too much data is damaged: the packs/range cannot be verified/rebuilt."""


class ObjectNotFound(RepairError, KeyError):
    """The requested object key is not part of the repair set."""

    def __str__(self) -> str:  # KeyError would add quotes around the message
        return str(self.args[0]) if self.args else 'object not found'


class InvalidRange(RepairError, ValueError):
    """The requested byte range is invalid for the object."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PackInfo:
    """Description of one pack file inside a repair set."""

    pack_id: int
    size: int
    sha256: bytes
    segment_count: int

    @property
    def last_segment_length(self) -> int:
        """Length of the last segment (``0`` for an empty pack)."""
        if self.segment_count == 0:
            return 0
        return self.size - (self.segment_count - 1) * SEG_SIZE

    def segment_length(self, segment: int) -> int:
        """Length of segment ``segment`` (0 if the pack does not reach it)."""
        if segment < 0:
            raise ValueError('negative segment number')
        start = segment * SEG_SIZE
        if start >= self.size:
            return 0
        return min(SEG_SIZE, self.size - start)


@dataclass(frozen=True)
class ObjectInfo:
    """One object stored in a pack of the repair set."""

    hashkey: str
    pack_index: int
    offset: int
    length: int
    size: int
    compressed: bool
    restart_start: int
    restart_count: int


@dataclass(frozen=True)
class RestartPoint:
    """A DEFLATE restart point together with its decompression window."""

    bit_offset: int
    out_offset: int
    window_offset: int
    window_length: int
    window_sha256: bytes


@dataclass(frozen=True)
class ParityEntry:
    """Location and digests of the two parity chunks of one segment number."""

    offset: int
    length: int
    sha256: tuple[bytes, bytes]


@dataclass(frozen=True)
class SealedPack:
    """Summary of one pack that was sealed."""

    pack_id: int
    size: int
    sha256: str
    object_count: int


@dataclass(frozen=True)
class RepairSetInfo:
    """Return value of :func:`create_repair_set`."""

    directory: Path
    set_id: str
    packs: tuple[SealedPack, ...]
    credential: bytes
    manifest_path: Path
    parity_path: Path
    windows_path: Path
    credential_path: Path
    total_repair_bytes: int
    restart_spacing: int
    object_count: int
    #: Largest gap (in compressed bytes) between two consecutive restart points.
    max_span_bytes: int = 0

    @property
    def pack_ids(self) -> tuple[int, ...]:
        """Pack ids in repair-set order."""
        return tuple(pack.pack_id for pack in self.packs)


@dataclass(frozen=True)
class DamageReport:
    """Result of :func:`detect_damage` / :meth:`RepairSetReader.detect_damage`."""

    pack_ids: tuple[int, ...]
    damaged: dict[int, tuple[int, ...]]
    missing_packs: tuple[int, ...]
    intact_packs: tuple[int, ...]

    @property
    def is_intact(self) -> bool:
        """True if no pack or segment is damaged."""
        return not self.damaged

    @property
    def damaged_packs(self) -> tuple[int, ...]:
        """Pack ids that have at least one damaged segment (or are missing)."""
        return tuple(sorted(self.damaged))

    def segment_numbers(self, pack_id: int) -> tuple[int, ...]:
        """Damaged segment numbers of one pack."""
        return self.damaged.get(pack_id, ())


@dataclass(frozen=True)
class RecoveryReport:
    """Return value of :func:`recover`."""

    output_dir: Path
    pack_ids: tuple[int, ...]
    damaged: dict[int, tuple[int, ...]]
    missing_packs: tuple[int, ...]
    reconstructed_segments: int
    objects_verified: int
    bytes_fetched: int
    pack_paths: tuple[Path, ...]
    set_id: str

    @property
    def is_intact(self) -> bool:
        """True if the source packs had no damage at all."""
        return not self.damaged

    @property
    def damaged_packs(self) -> tuple[int, ...]:
        """Pack ids that needed reconstruction."""
        return tuple(sorted(self.damaged))


def _normalise_key(hashkey: str | bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 key of ``hashkey``."""
    if isinstance(hashkey, (bytes, bytearray)):
        if len(hashkey) != 32:
            raise ValueError('a raw object key must be exactly 32 bytes long')
        return bytes(hashkey).hex()
    if not isinstance(hashkey, str):
        raise TypeError('the object key must be a hexadecimal string or 32 raw bytes')
    key = hashkey.lower()
    if len(key) != 64:
        raise ValueError('a SHA-256 object key must have 64 hexadecimal characters')
    try:
        bytes.fromhex(key)
    except ValueError:
        raise ValueError('the object key is not valid hexadecimal') from None
    return key


# ---------------------------------------------------------------------------
# In-memory manifest model
# ---------------------------------------------------------------------------

@dataclass
class _Manifest:
    """Parsed content of ``repair-manifest.bin``."""

    set_id: bytes
    parity_size: int
    windows_size: int
    packs: tuple[PackInfo, ...]
    objects: tuple[ObjectInfo, ...]
    restarts: tuple[RestartPoint, ...]
    parity: tuple[ParityEntry, ...]
    segment_digests: tuple[tuple[bytes, ...], ...]

    @property
    def object_count(self) -> int:
        return len(self.objects)

def _parity_chunk_length(packs: Sequence[PackInfo], segment: int) -> int:
    """Length of the parity chunk for ``segment`` (masked padding is dropped).

    A segment number may be beyond the end of some packs; those contribute
    zero bytes.  The parity chunk only needs to cover the longest segment that
    actually exists for that segment number.
    """
    return max((pack.segment_length(segment) for pack in packs), default=0)


def _section(name: bytes, payload: bytes, offset: int, flags: int = 0) -> tuple[bytes, bytes]:
    header = _SECTION_STRUCT.pack(
        name, _MANIFEST_VERSION, flags, offset, len(payload), zlib.crc32(payload) & 0xFFFFFFFF
    )
    return header, payload


def _serialise_manifest(manifest: _Manifest) -> bytes:
    sections: list[tuple[bytes, bytes]] = []

    pack_payload = b''.join(
        _PACK_STRUCT.pack(pack.pack_id, pack.size, pack.sha256, pack.segment_count, 0)
        for pack in manifest.packs
    )
    sections.append(_section(b'PACK', pack_payload, 0))

    obj_payload = b''.join(
        _OBJECT_STRUCT.pack(
            obj.pack_index,
            _FLAG_COMPRESSED if obj.compressed else 0,
            0,
            bytes.fromhex(obj.hashkey),
            obj.offset,
            obj.length,
            obj.size,
            obj.restart_start,
            obj.restart_count,
        )
        for obj in manifest.objects
    )
    sections.append(_section(b'OBJ ', obj_payload, 0))

    restart_payload = b''.join(
        _RESTART_STRUCT.pack(
            point.bit_offset,
            point.out_offset,
            point.window_offset,
            point.window_length,
            point.window_sha256,
        )
        for point in manifest.restarts
    )
    sections.append(_section(b'RST ', restart_payload, 0))

    parity_payload = b''.join(
        _PARITY_STRUCT.pack(entry.offset, entry.length, 0, entry.sha256[0], entry.sha256[1])
        for entry in manifest.parity
    )
    sections.append(_section(b'PRTY', parity_payload, 0))

    digest_payload = b''.join(
        digest for pack_digests in manifest.segment_digests for digest in pack_digests
    )
    sections.append(_section(b'SEGD', digest_payload, 0))

    payload = bytearray()
    entries = bytearray(_SECTION_COUNT.pack(len(sections)))
    for header, body in sections:
        # Keep every section body 8-byte aligned so offsets are easy to check.
        while len(payload) % 8:
            payload.append(0)
        offset = len(payload)
        payload += body
        # Patch the offset (at byte 8 of the section header).
        patched = header[:8] + struct.pack('<Q', offset) + header[16:]
        entries += patched
    payload_len = len(payload)
    header = _HEADER_STRUCT.pack(
        _MANIFEST_MAGIC,
        _MANIFEST_VERSION,
        _HEADER_SIZE,
        payload_len,
        manifest.parity_size,
        manifest.windows_size,
        manifest.set_id,
        bytes(32),
        manifest.object_count,
    )
    header_crc = struct.pack('<I', zlib.crc32(header) & 0xFFFFFFFF)
    return header + header_crc + bytes(entries) + bytes(payload)


def _parse_manifest(data: bytes) -> tuple[_Manifest, dict[bytes, bytes]]:
    minimum = _HEADER_SIZE + 4 + _SECTION_COUNT.size
    if len(data) < minimum:
        raise RepairDataError(
            f'repair manifest is truncated ({len(data)} bytes, at least {minimum} needed)'
        )
    (
        magic,
        version,
        header_size,
        payload_len,
        parity_size,
        windows_size,
        set_id,
        _reserved,
        object_count,
    ) = _HEADER_STRUCT.unpack(data[:_HEADER_SIZE])
    if magic != _MANIFEST_MAGIC:
        raise RepairDataError('repair manifest has an invalid magic identifier')
    if version != _MANIFEST_VERSION:
        raise RepairDataError(f'unsupported repair manifest version {version}')
    if header_size != _HEADER_SIZE:
        raise RepairDataError('repair manifest declares an invalid header size')
    (header_crc,) = struct.unpack('<I', data[_HEADER_SIZE : _HEADER_SIZE + 4])
    if header_crc != zlib.crc32(data[:_HEADER_SIZE]) & 0xFFFFFFFF:
        raise RepairDataError('repair manifest header checksum does not match')
    table_start = _HEADER_SIZE + 4
    (section_count,) = _SECTION_COUNT.unpack(data[table_start : table_start + _SECTION_COUNT.size])
    if section_count > 64:
        raise RepairDataError('repair manifest declares too many sections')
    entries_start = table_start + _SECTION_COUNT.size
    entries_end = entries_start + section_count * _SECTION_STRUCT.size
    if entries_end > len(data):
        raise RepairDataError('repair manifest section table is truncated')
    payload_start = entries_end
    if payload_start + payload_len > len(data):
        raise RepairDataError(
            f'repair manifest is truncated ({len(data)} bytes, declared payload needs {payload_start + payload_len})'
        )
    if payload_start + payload_len < len(data):
        raise RepairDataError('repair manifest has trailing bytes after its declared payload')
    payload = data[payload_start:]
    sections: dict[bytes, bytes] = {}
    for index in range(section_count):
        base = entries_start + index * _SECTION_STRUCT.size
        name, sec_version, flags, offset, length, crc = _SECTION_STRUCT.unpack(
            data[base : base + _SECTION_STRUCT.size]
        )
        if sec_version != _MANIFEST_VERSION:
            raise RepairDataError(f'repair manifest section {name!r} has an unsupported version')
        if offset + length > payload_len:
            raise RepairDataError(
                f'repair manifest section {name!r} points outside the payload '
                f'(offset {offset}, length {length}, payload {payload_len})'
            )
        body = payload[offset : offset + length]
        if zlib.crc32(body) & 0xFFFFFFFF != crc:
            raise RepairDataError(f'repair manifest section {name!r} checksum does not match')
        sections[name] = body

    def require(name: bytes) -> bytes:
        try:
            return sections[name]
        except KeyError:
            raise RepairDataError(f'repair manifest is missing the {name!r} section') from None

    pack_body = require(b'PACK')
    if len(pack_body) % _PACK_STRUCT.size:
        raise RepairDataError('repair manifest PACK section has a truncated record')
    packs = []
    for index in range(len(pack_body) // _PACK_STRUCT.size):
        pack_id, size, digest, segment_count, reserved = _PACK_STRUCT.unpack(
            pack_body[index * _PACK_STRUCT.size : (index + 1) * _PACK_STRUCT.size]
        )
        if reserved != 0:
            raise RepairDataError('repair manifest PACK record has unknown flags')
        if size < 0:
            raise RepairDataError('repair manifest contains a negative pack size')
        expected_segments = (size + SEG_SIZE - 1) // SEG_SIZE
        if segment_count != expected_segments:
            raise RepairDataError(
                f'repair manifest pack {pack_id} declares {segment_count} segments but its size implies '
                f'{expected_segments}'
            )
        packs.append(PackInfo(pack_id=pack_id, size=size, sha256=digest, segment_count=segment_count))
    if len(packs) != SET_SIZE:
        raise RepairDataError(f'a repair set must describe exactly {SET_SIZE} packs, found {len(packs)}')
    if len({pack.pack_id for pack in packs}) != len(packs):
        raise RepairDataError('repair manifest contains duplicate pack identifiers')

    obj_body = require(b'OBJ ')
    if len(obj_body) % _OBJECT_STRUCT.size:
        raise RepairDataError('repair manifest OBJ section has a truncated record')
    objects = []
    for index in range(len(obj_body) // _OBJECT_STRUCT.size):
        pack_index, flags, reserved, key, offset, length, size, restart_start, restart_count = _OBJECT_STRUCT.unpack(
            obj_body[index * _OBJECT_STRUCT.size : (index + 1) * _OBJECT_STRUCT.size]
        )
        if reserved != 0 or flags & ~_FLAG_COMPRESSED:
            raise RepairDataError('repair manifest OBJ record has unknown flags')
        if pack_index >= len(packs):
            raise RepairDataError('repair manifest object points to a non-existent pack')
        pack = packs[pack_index]
        if offset < 0 or length < 0 or size < 0:
            raise RepairDataError('repair manifest contains a negative object extent')
        if offset + length > pack.size:
            raise RepairDataError(
                f'repair manifest object points outside its pack '
                f'(offset {offset}, length {length}, pack size {pack.size})'
            )
        compressed = bool(flags & _FLAG_COMPRESSED)
        if not compressed and length != size:
            raise RepairDataError('repair manifest has an uncompressed object whose length differs from its size')
        objects.append(
            ObjectInfo(
                hashkey=key.hex(),
                pack_index=pack_index,
                offset=offset,
                length=length,
                size=size,
                compressed=compressed,
                restart_start=restart_start,
                restart_count=restart_count,
            )
        )
    if len(objects) != object_count:
        raise RepairDataError(
            f'repair manifest declares {object_count} objects but stores {len(objects)} records'
        )
    if len({obj.hashkey for obj in objects}) != len(objects):
        raise RepairDataError('repair manifest contains duplicate object keys')

    restart_body = require(b'RST ')
    if len(restart_body) % _RESTART_STRUCT.size:
        raise RepairDataError('repair manifest RST section has a truncated record')
    restarts = []
    for index in range(len(restart_body) // _RESTART_STRUCT.size):
        bit_offset, out_offset, window_offset, window_length, window_sha = _RESTART_STRUCT.unpack(
            restart_body[index * _RESTART_STRUCT.size : (index + 1) * _RESTART_STRUCT.size]
        )
        if window_length > RESTART_WINDOW:
            raise RepairDataError('repair manifest restart window is larger than the DEFLATE window')
        if window_offset + window_length > windows_size:
            raise RepairDataError(
                'repair manifest restart points outside the windows file '
                f'(offset {window_offset}, length {window_length}, file size {windows_size})'
            )
        restarts.append(
            RestartPoint(
                bit_offset=bit_offset,
                out_offset=out_offset,
                window_offset=window_offset,
                window_length=window_length,
                window_sha256=window_sha,
            )
        )
    for obj in objects:
        if obj.restart_start + obj.restart_count > len(restarts):
            raise RepairDataError(
                f'repair manifest object {obj.hashkey} points outside the restart table'
            )
        if obj.compressed and obj.restart_count == 0:
            raise RepairDataError(f'compressed object {obj.hashkey} has no restart points')
        if not obj.compressed and obj.restart_count != 0:
            raise RepairDataError(f'uncompressed object {obj.hashkey} declares restart points')
        points = restarts[obj.restart_start : obj.restart_start + obj.restart_count]
        if points:
            if points[0].out_offset != 0:
                raise RepairDataError(f'object {obj.hashkey} does not start a restart point at its beginning')
            previous_out = 0
            previous_bit = 0
            for point in points:
                if point.bit_offset > obj.length * 8:
                    raise RepairDataError(
                        f'repair manifest object {obj.hashkey} has a restart point outside its compressed data'
                    )
                if point.out_offset > obj.size:
                    raise RepairDataError(
                        f'repair manifest object {obj.hashkey} has a restart point beyond its original size'
                    )
                if point.out_offset < previous_out:
                    raise RepairDataError('repair manifest restart points are not ordered by output position')
                previous_out = point.out_offset
                previous_bit = point.bit_offset
            if previous_bit > obj.length * 8:
                raise RepairDataError('repair manifest restart point outside the object')

    parity_body = require(b'PRTY')
    if len(parity_body) % _PARITY_STRUCT.size:
        raise RepairDataError('repair manifest PRTY section has a truncated record')
    parity = []
    for index in range(len(parity_body) // _PARITY_STRUCT.size):
        offset, length, reserved, digest0, digest1 = _PARITY_STRUCT.unpack(
            parity_body[index * _PARITY_STRUCT.size : (index + 1) * _PARITY_STRUCT.size]
        )
        if reserved != 0:
            raise RepairDataError('repair manifest PRTY record has unknown flags')
        expected_length = 2 * _parity_chunk_length(packs, index)
        if length != expected_length:
            raise RepairDataError('repair manifest parity record has an unexpected length')
        if offset + length > parity_size:
            raise RepairDataError(
                'repair manifest parity record points outside the parity file '
                f'(offset {offset}, length {length}, file size {parity_size})'
            )
        parity.append(ParityEntry(offset=offset, length=length, sha256=(digest0, digest1)))
    max_segments = max((pack.segment_count for pack in packs), default=0)
    if len(parity) != max_segments:
        raise RepairDataError(
            f'repair manifest stores {len(parity)} parity records but {max_segments} are needed'
        )

    digest_body = require(b'SEGD')
    digests: list[tuple[bytes, ...]] = []
    position = 0
    for pack in packs:
        needed = pack.segment_count * 32
        if position + needed > len(digest_body):
            raise RepairDataError('repair manifest SEGD section is truncated')
        digests.append(
            tuple(
                digest_body[position + index * 32 : position + (index + 1) * 32]
                for index in range(pack.segment_count)
            )
        )
        position += needed
    if position != len(digest_body):
        raise RepairDataError('repair manifest SEGD section has trailing bytes')

    manifest = _Manifest(
        set_id=set_id,
        parity_size=parity_size,
        windows_size=windows_size,
        packs=tuple(packs),
        objects=tuple(objects),
        restarts=tuple(restarts),
        parity=tuple(parity),
        segment_digests=tuple(digests),
    )
    return manifest, sections


# ---------------------------------------------------------------------------
# Container access helpers (read-only)
# ---------------------------------------------------------------------------

def _resolve_container(container: 'Container | str | os.PathLike') -> tuple[Path, str | None]:
    """Return ``(folder, index_path_or_none)`` for a Container or a folder."""
    if isinstance(container, (str, os.PathLike)):
        return Path(container), None
    folder = Path(container.get_folder())
    return folder, str(container._get_pack_index_path())  # pylint: disable=protected-access


def _pack_folder(folder: Path) -> Path:
    return folder / 'packs'


def _index_path(folder: Path, index_path: str | None) -> Path:
    return Path(index_path) if index_path is not None else folder / 'packs.idx'


def _read_index(index_path: Path) -> dict[int, list[tuple[str, int, int, int, int]]]:
    """Return ``{pack_id: [(hashkey, offset, length, size, compressed), ...]}``."""
    import sqlite3

    if not index_path.exists():
        raise RepairSealError(f'the pack index {index_path} does not exist')
    uri = f'file:{index_path}?mode=ro'
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=30.0)
    except sqlite3.Error as exc:
        raise RepairSealError(f'cannot open the pack index {index_path}: {exc}') from exc
    try:
        rows = connection.execute(
            'SELECT pack_id, hashkey, offset, length, size, compressed FROM db_object ORDER BY pack_id, offset'
        ).fetchall()
    except sqlite3.Error as exc:
        raise RepairSealError(f'cannot read the pack index {index_path}: {exc}') from exc
    finally:
        connection.close()
    result: dict[int, list[tuple[str, int, int, int, int]]] = {}
    for pack_id, hashkey, offset, length, size, compressed in rows:
        result.setdefault(int(pack_id), []).append(
            (str(hashkey), int(offset), int(length), int(size), int(compressed))
        )
    return result


def select_packs(
    container: 'Container | str | os.PathLike',
    count: int = SET_SIZE,
    pack_ids: Iterable[int] | None = None,
) -> list[int]:
    """Select pack ids that will form a repair set.

    By default the ``count`` largest packs are chosen.  The result is sorted in
    ascending order and has exactly ``count`` entries.

    :param container: a :class:`~disk_objectstore.Container` or its folder.
    :param count: number of packs (must be a positive integer).
    :param pack_ids: explicit pack ids; they must exist and number ``count``.
    """
    folder, _ = _resolve_container(container)
    packs_folder = _pack_folder(folder)
    if not packs_folder.is_dir():
        raise RepairSealError(f'the pack folder {packs_folder} does not exist')
    available: dict[int, int] = {}
    for entry in packs_folder.iterdir():
        if not entry.is_file():
            continue
        try:
            pack_id = int(entry.name)
        except ValueError:
            continue
        available[pack_id] = entry.stat().st_size
    if pack_ids is not None:
        chosen = [int(pack_id) for pack_id in pack_ids]
        if len(set(chosen)) != len(chosen):
            raise RepairSealError('the explicitly selected pack ids contain duplicates')
        missing = [pack_id for pack_id in chosen if pack_id not in available]
        if missing:
            raise RepairSealError(f'the requested pack ids do not exist: {sorted(missing)}')
    else:
        if count <= 0:
            raise ValueError('count must be a positive integer')
        chosen = sorted(available, key=lambda pack_id: (-available[pack_id], pack_id))[:count]
    if len(chosen) != count:
        raise RepairSealError(
            f'a repair set needs exactly {count} packs, but only {len(chosen)} could be selected'
        )
    return sorted(chosen)


# ---------------------------------------------------------------------------
# Sealing
# ---------------------------------------------------------------------------

def _decompress_object(
    payload: bytes, hashkey: str, pack_id: int, offset: int, length: int, size: int
) -> tuple[bytes, list[tuple[int, int]]]:
    """Validate and decompress one packed object; return data and block starts."""
    decompressor = zlib.decompressobj()
    try:
        data = decompressor.decompress(payload)
        data += decompressor.flush()
    except zlib.error as exc:
        raise RepairSealError(
            f'object {hashkey} in pack {pack_id} at offset {offset} has an invalid zlib stream: {exc}'
        ) from exc
    if not decompressor.eof:
        raise RepairSealError(
            f'object {hashkey} in pack {pack_id} at offset {offset}: the compressed stream ends before the '
            'object boundary (it is truncated or its zlib checksum trailer is missing)'
        )
    if decompressor.unused_data:
        raise RepairSealError(
            f'object {hashkey} in pack {pack_id} at offset {offset}: the compressed stream ends '
            f'{len(decompressor.unused_data)} bytes before the object boundary '
            '(the stream crosses or does not fill the stored object)'
        )
    computed = hashlib.sha256(data).hexdigest()
    if computed != hashkey:
        raise RepairSealError(
            f'object {hashkey} in pack {pack_id} at offset {offset}: recomputed digest is {computed}'
        )
    if len(data) != size:
        raise RepairSealError(
            f'object {hashkey} in pack {pack_id} at offset {offset}: the index declares {size} bytes '
            f'but the compressed stream expands to {len(data)}'
        )
    if len(payload) < 2 + 4:
        raise RepairSealError(
            f'object {hashkey} in pack {pack_id} at offset {offset}: the compressed stream is too short '
            'to contain a zlib header and checksum trailer'
        )
    body = payload[2:-4]
    try:
        starts = deflate_block_starts(body)
    except DeflateParseError as exc:
        raise RepairSealError(
            f'object {hashkey} in pack {pack_id} at offset {offset}: cannot walk the DEFLATE stream: {exc}'
        ) from exc
    return data, starts


def _choose_restart_points(
    starts: Sequence[tuple[int, int]], spacing: int
) -> list[tuple[int, int]]:
    """Pick a sparse subset of block starts.

    ``spacing`` is a lower bound on the number of *compressed* bytes between two
    successive restart points.  Selecting by compressed size (rather than by
    decompressed size) bounds the amount of pack data that has to be fetched to
    serve a range request, which is what the sampling budget depends on.
    """
    if not starts:
        raise RepairSealError('a DEFLATE stream without any block start cannot be sealed')
    chosen = [starts[0]]
    for bit_offset, out_offset in starts[1:]:
        if (bit_offset - chosen[-1][0]) // 8 >= spacing:
            chosen.append((bit_offset, out_offset))
    # Keep the very last block start as well: a range at the end of the object
    # then needs almost no compressed data.
    if starts[-1] != chosen[-1]:
        chosen.append(starts[-1])
    # A DEFLATE stream may contain a single block longer than ``spacing``.  In
    # that case no restart point can split it; the span is simply as long as
    # the block.  This is reported through ``RepairSetInfo.max_span_bytes`` so
    # callers can take it into account.
    # If the stream has few blocks, add evenly spaced interior block starts.
    if len(starts) > 2 and len(chosen) < 4:
        step = max(1, len(starts) // 4)
        for position in range(step, len(starts) - 1, step):
            point = starts[position]
            if point not in chosen:
                chosen.append(point)
        chosen = sorted(set(chosen))
    return chosen


def _minimal_window(
    body: bytes, data: bytes, bit_offset: int, bit_end: int, out_offset: int, out_end: int
) -> int:
    """Return the smallest window (bytes) that lets a restart reproduce the span.

    A restart point in the middle of a DEFLATE stream needs the decompressed
    bytes that precede it only for back-references that reach into them.  For
    stored or poorly compressible data this is often zero; for compressible data
    it is at most the 32 KiB DEFLATE window.  The minimal value is found by
    trying the candidate sizes; every candidate is checked against the known
    original bytes, so a wrong guess can never be stored.
    """
    if out_offset == 0:
        return 0
    candidates = [0, 64, 256, 1024, 4096, 16384, RESTART_WINDOW]
    byte_begin = bit_offset // 8
    byte_end = min(len(body), (bit_end + 7) // 8)
    span = body[byte_begin:byte_end]
    shift = bit_offset - byte_begin * 8
    expected = data[out_offset:out_end]
    for size in candidates:
        size = min(size, out_offset)
        window = data[out_offset - size : out_offset] if size else b''
        try:
            produced = inflate_span(
                span, shift, (bit_end - byte_begin * 8), window, len(expected)
            )
        except DeflateParseError:
            continue
        if produced == expected:
            return size
    raise RepairSealError(
        'cannot find a decompression window that reproduces a DEFLATE restart point; '
        'the compressed stream is inconsistent'
    )


def _build_manifest_and_files(
    pack_ids: Sequence[int],
    rows: Mapping[int, Sequence[tuple[str, int, int, int, int]]],
    pack_folder: Path,
    restart_spacing: int,
    set_id: bytes | None = None,
) -> tuple[_Manifest, bytes, bytes]:
    """Validate the packs and build the manifest, parity data and windows data."""
    if len(pack_ids) != SET_SIZE:
        raise RepairSealError(f'a repair set must contain exactly {SET_SIZE} packs')

    packs: list[PackInfo] = []
    objects: list[ObjectInfo] = []
    restarts: list[RestartPoint] = []
    segment_digests: list[tuple[bytes, ...]] = []
    windows = bytearray()
    segment_cache: dict[int, list[bytes | None]] = {}

    for pack_index, pack_id in enumerate(pack_ids):
        pack_path = pack_folder / str(pack_id)
        if not pack_path.is_file():
            raise RepairSealError(f'pack {pack_id} does not exist at {pack_path}')
        size = pack_path.stat().st_size
        hasher = hashlib.sha256()
        pack_segments: list[bytes] = []
        digests: list[bytes] = []
        with open(pack_path, 'rb') as handle:
            while True:
                chunk = handle.read(SEG_SIZE)
                if not chunk:
                    break
                hasher.update(chunk)
                pack_segments.append(chunk)
                digests.append(segment_digest(chunk))
        packs.append(
            PackInfo(
                pack_id=pack_id,
                size=size,
                sha256=hasher.digest(),
                segment_count=len(pack_segments),
            )
        )
        segment_digests.append(tuple(digests))
        segment_cache[pack_index] = list(pack_segments)

        pack_rows = list(rows.get(pack_id, ()))
        pack_rows.sort(key=lambda row: (row[1], row[0]))
        previous_end = 0
        for hashkey, offset, length, obj_size, compressed_flag in pack_rows:
            key = _normalise_key(hashkey)
            if offset < 0 or length < 0 or offset + length > size:
                raise RepairSealError(
                    f'object {key} in pack {pack_id} points outside the pack '
                    f'(offset {offset}, length {length}, pack size {size})'
                )
            if offset < previous_end:
                raise RepairSealError(
                    f'object {key} in pack {pack_id} overlaps the previous object '
                    f'(offset {offset} < {previous_end})'
                )
            previous_end = offset + length
            with open(pack_path, 'rb') as handle:
                handle.seek(offset)
                payload = handle.read(length)
            if len(payload) != length:
                raise RepairSealError(
                    f'object {key} in pack {pack_id} at offset {offset} is truncated '
                    f'(expected {length} bytes, read {len(payload)})'
                )
            compressed = bool(compressed_flag)
            if compressed:
                data, starts = _decompress_object(payload, key, pack_id, offset, length, obj_size)
                chosen = _choose_restart_points(starts, restart_spacing)
                restart_start = len(restarts)
                body = payload[2:-4]
                body_bits = len(body) * 8
                for position, (bit_offset, out_offset) in enumerate(chosen):
                    if position + 1 < len(chosen):
                        bit_end = chosen[position + 1][0]
                        out_end = chosen[position + 1][1]
                    else:
                        bit_end = body_bits
                        out_end = obj_size
                    window_length = _minimal_window(
                        body, data, bit_offset, bit_end, out_offset, out_end
                    )
                    window = data[out_offset - window_length : out_offset] if window_length else b''
                    while len(windows) % 8:
                        windows.append(0)
                    windows_offset = len(windows)
                    windows += window
                    restarts.append(
                        RestartPoint(
                            bit_offset=bit_offset,
                            out_offset=out_offset,
                            window_offset=windows_offset,
                            window_length=len(window),
                            window_sha256=hashlib.sha256(window).digest(),
                        )
                    )
                objects.append(
                    ObjectInfo(
                        hashkey=key,
                        pack_index=pack_index,
                        offset=offset,
                        length=length,
                        size=obj_size,
                        compressed=True,
                        restart_start=restart_start,
                        restart_count=len(chosen),
                    )
                )
            else:
                if length != obj_size:
                    raise RepairSealError(
                        f'object {key} in pack {pack_id} at offset {offset} is stored uncompressed but the '
                        f'index length {length} differs from its size {obj_size}'
                    )
                computed = hashlib.sha256(payload).hexdigest()
                if computed != key:
                    raise RepairSealError(
                        f'object {key} in pack {pack_id} at offset {offset}: recomputed digest is {computed}'
                    )
                objects.append(
                    ObjectInfo(
                        hashkey=key,
                        pack_index=pack_index,
                        offset=offset,
                        length=length,
                        size=obj_size,
                        compressed=False,
                        restart_start=0,
                        restart_count=0,
                    )
                )

    max_segments = max((pack.segment_count for pack in packs), default=0)
    parity_data = bytearray()
    parity_entries: list[ParityEntry] = []
    for segment in range(max_segments):
        chunk_length = _parity_chunk_length(packs, segment)
        chunks: list[bytes] = []
        for pack_index in range(len(packs)):
            available = segment_cache[pack_index]
            chunk = available[segment] if segment < len(available) else b''
            if len(chunk) < chunk_length:
                chunk = chunk + bytes(chunk_length - len(chunk))
            chunks.append(chunk)
        first, second = encode_parity(chunks)
        while len(parity_data) % 8:
            parity_data.append(0)
        offset = len(parity_data)
        parity_data += first + second
        parity_entries.append(
            ParityEntry(
                offset=offset,
                length=len(first) + len(second),
                sha256=(hashlib.sha256(first).digest(), hashlib.sha256(second).digest()),
            )
        )

    manifest = _Manifest(
        set_id=set_id if set_id is not None else os.urandom(16),
        parity_size=len(parity_data),
        windows_size=len(windows),
        packs=tuple(packs),
        objects=tuple(objects),
        restarts=tuple(restarts),
        parity=tuple(parity_entries),
        segment_digests=tuple(segment_digests),
    )
    return manifest, bytes(parity_data), bytes(windows)


# ---------------------------------------------------------------------------
# Credential
# ---------------------------------------------------------------------------

def _build_credential(
    manifest: _Manifest, manifest_bytes: bytes, parity_bytes: bytes, windows_bytes: bytes
) -> bytes:
    """Return a small credential that authenticates the whole repair set."""
    packs = b''.join(
        _CREDENTIAL_PACK.pack(pack.pack_id, pack.size, pack.sha256) for pack in manifest.packs
    )
    body = _CREDENTIAL_HEADER.pack(
        _CREDENTIAL_MAGIC,
        _CREDENTIAL_VERSION,
        _CREDENTIAL_HEADER.size,
        manifest.set_id,
        manifest.parity_size,
        hashlib.sha256(parity_bytes).digest(),
        manifest.windows_size,
        hashlib.sha256(windows_bytes).digest(),
        len(manifest_bytes),
        hashlib.sha256(manifest_bytes).digest(),
        manifest.object_count,
        len(manifest.restarts),
    ) + packs
    return body + hashlib.sha256(body).digest()


@dataclass(frozen=True)
class _Credential:
    """Parsed credential fields (the credential is tiny and self-checked)."""

    set_id: bytes
    parity_size: int
    parity_sha256: bytes
    windows_size: int
    windows_sha256: bytes
    manifest_length: int
    manifest_sha256: bytes
    object_count: int
    restart_count: int
    packs: tuple[tuple[int, int, bytes], ...]


def _parse_credential(credential: bytes) -> _Credential:
    """Parse and self-check ``credential``; raise :class:`RepairDataError`."""
    header_size = _CREDENTIAL_HEADER.size
    expected = header_size + _CREDENTIAL_PACK.size * SET_SIZE + 32
    if len(credential) != expected:
        raise RepairDataError(
            f'the credential has an unexpected size ({len(credential)} bytes, expected {expected})'
        )
    body, trailing = credential[: expected - 32], credential[expected - 32 :]
    if hashlib.sha256(body).digest() != trailing:
        raise RepairDataError('the credential checksum does not match (the credential itself is corrupted)')
    (
        magic,
        version,
        declared_header_size,
        set_id,
        parity_size,
        parity_digest,
        windows_size,
        windows_digest,
        manifest_length,
        manifest_digest,
        object_count,
        restart_count,
    ) = _CREDENTIAL_HEADER.unpack(credential[:header_size])
    if magic != _CREDENTIAL_MAGIC:
        raise RepairDataError('the credential has an invalid magic identifier')
    if version != _CREDENTIAL_VERSION:
        raise RepairDataError(f'unsupported credential version {version}')
    if declared_header_size != header_size:
        raise RepairDataError('the credential declares an invalid header size')
    packs = []
    for index in range(SET_SIZE):
        base = header_size + index * _CREDENTIAL_PACK.size
        packs.append(_CREDENTIAL_PACK.unpack(credential[base : base + _CREDENTIAL_PACK.size]))
    return _Credential(
        set_id=set_id,
        parity_size=parity_size,
        parity_sha256=parity_digest,
        windows_size=windows_size,
        windows_sha256=windows_digest,
        manifest_length=manifest_length,
        manifest_sha256=manifest_digest,
        object_count=object_count,
        restart_count=restart_count,
        packs=tuple(packs),
    )


def _verify_manifest(parsed: _Credential, manifest: _Manifest, manifest_bytes: bytes) -> None:
    """Check the manifest against the credential (no parity/windows reads)."""
    if parsed.manifest_length != len(manifest_bytes):
        raise RepairDataError('the repair manifest length does not match the credential')
    if parsed.manifest_sha256 != hashlib.sha256(manifest_bytes).digest():
        raise RepairDataError('the repair manifest does not match the credential (tampered or corrupted)')
    if parsed.set_id != manifest.set_id:
        raise RepairDataError('the repair set identifier does not match the credential')
    if parsed.object_count != manifest.object_count or parsed.restart_count != len(manifest.restarts):
        raise RepairDataError('the object/restart counts do not match the credential')
    if parsed.parity_size != manifest.parity_size:
        raise RepairDataError('the declared parity size does not match the credential')
    if parsed.windows_size != manifest.windows_size:
        raise RepairDataError('the declared windows size does not match the credential')
    for index, pack in enumerate(manifest.packs):
        pack_id, size, digest = parsed.packs[index]
        if pack_id != pack.pack_id or size != pack.size or digest != pack.sha256:
            raise RepairDataError(f'the description of pack {pack.pack_id} does not match the credential')


def _verify_auxiliary(parsed: _Credential, parity_bytes: bytes, windows_bytes: bytes) -> None:
    """Check the parity and windows files against the credential."""
    if len(parity_bytes) != parsed.parity_size:
        raise RepairDataError('the parity file size does not match the credential')
    if hashlib.sha256(parity_bytes).digest() != parsed.parity_sha256:
        raise RepairDataError('the parity file does not match the credential (tampered or corrupted)')
    if len(windows_bytes) != parsed.windows_size:
        raise RepairDataError('the windows file size does not match the credential')
    if hashlib.sha256(windows_bytes).digest() != parsed.windows_sha256:
        raise RepairDataError('the windows file does not match the credential (tampered or corrupted)')


# ---------------------------------------------------------------------------
# Sealing entry points
# ---------------------------------------------------------------------------

def create_repair_set(
    container: 'Container | str | os.PathLike',
    output_dir: 'str | os.PathLike',
    pack_ids: Iterable[int] | None = None,
    count: int = SET_SIZE,
    restart_spacing: int = DEFAULT_RESTART_SPACING,
    credential: bytes | None = None,
    set_id: bytes | None = None,
    overwrite: bool = False,
    copy_packs: bool = False,
) -> RepairSetInfo:
    """Seal eight packs of ``container`` into a repair set in ``output_dir``.

    The source packs and index are opened read-only and are not modified.

    :param container: the container (or its folder).  It must not be written to
        while this function runs.
    :param output_dir: directory that will receive the repair material.  It is
        created if needed and must be empty unless ``overwrite`` is true.
    :param pack_ids: explicit pack ids (default: the eight largest packs).
    :param count: number of packs if ``pack_ids`` is not given.
    :param restart_spacing: minimum distance in compressed bytes between two
        DEFLATE restart points of a compressed object.
    :param credential: optional caller-supplied credential.  When given it must
        be exactly the credential produced for the selected packs (which in
        turn requires a fixed ``set_id``); otherwise the set is not written.
        The credential of the produced set is returned by this function.
    :param set_id: optional 16-byte identifier of the repair set (default: a
        random one).  Passing a fixed value makes sealing reproducible, which
        is what allows verifying a previously stored credential.
    :param overwrite: allow writing into a non-empty directory.
    :param copy_packs: also copy the eight packs into ``output_dir`` as
        ``pack-<id>`` files, i.e. produce a directory that is at the same time
        the remote medium layout expected by :class:`RepairSetReader`.  This is
        convenient for tests and for small packs; for large packs the copies
        are normally made by the transfer tool.
    :raises RepairSealError: on any inconsistency between packs and index.
    """
    if restart_spacing <= 0:
        raise ValueError('restart_spacing must be a positive integer')
    if set_id is not None:
        set_id = bytes(set_id)
        if len(set_id) != 16:
            raise ValueError('set_id must be exactly 16 bytes long')
    folder, index_path = _resolve_container(container)
    chosen = select_packs(container, count=count, pack_ids=pack_ids)
    rows = _read_index(_index_path(folder, index_path))
    manifest, parity_bytes, windows_bytes = _build_manifest_and_files(
        chosen, rows, _pack_folder(folder), restart_spacing, set_id=set_id
    )
    manifest_bytes = _serialise_manifest(manifest)
    # Re-parse what we are about to write: guarantees that the reader will be
    # able to use it and that all offset invariants hold.
    reparsed, _ = _parse_manifest(manifest_bytes)
    if _serialise_manifest(reparsed) != manifest_bytes:
        raise RepairError('internal error: the repair manifest does not round-trip')  # pragma: no cover
    credential_bytes = _build_credential(manifest, manifest_bytes, parity_bytes, windows_bytes)
    parsed_credential = _parse_credential(credential_bytes)
    _verify_manifest(parsed_credential, reparsed, manifest_bytes)
    _verify_auxiliary(parsed_credential, parity_bytes, windows_bytes)
    if credential is not None and credential != credential_bytes:
        raise RepairSealError(
            'the supplied credential does not belong to the selected packs; refusing to seal'
        )

    output = Path(output_dir)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise RepairSealError(f'the output directory {output} is not empty')
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / MANIFEST_NAME
    parity_path = output / PARITY_NAME
    windows_path = output / WINDOWS_NAME
    credential_path = output / CREDENTIAL_NAME
    for path, payload in (
        (manifest_path, manifest_bytes),
        (parity_path, parity_bytes),
        (windows_path, windows_bytes),
        (credential_path, credential_bytes),
    ):
        temporary = path.with_name(path.name + '.tmp')
        with open(temporary, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    if copy_packs:
        import shutil

        for pack in manifest.packs:
            shutil.copyfile(
                _pack_folder(folder) / str(pack.pack_id),
                output / f'pack-{pack.pack_id}',
            )

    sealed = tuple(
        SealedPack(
            pack_id=pack.pack_id,
            size=pack.size,
            sha256=pack.sha256.hex(),
            object_count=sum(1 for obj in manifest.objects if manifest.packs[obj.pack_index].pack_id == pack.pack_id),
        )
        for pack in manifest.packs
    )
    spans = [0]
    for obj in manifest.objects:
        if not obj.compressed:
            continue
        points = manifest.restarts[obj.restart_start : obj.restart_start + obj.restart_count]
        for index, point in enumerate(points):
            if index + 1 < len(points):
                end = points[index + 1].bit_offset
            else:
                end = max(0, obj.length - 6) * 8
            spans.append((end - point.bit_offset + 7) // 8)
    return RepairSetInfo(
        directory=output,
        set_id=manifest.set_id.hex(),
        packs=sealed,
        credential=credential_bytes,
        manifest_path=manifest_path,
        parity_path=parity_path,
        windows_path=windows_path,
        credential_path=credential_path,
        total_repair_bytes=len(manifest_bytes) + len(parity_bytes) + len(windows_bytes) + len(credential_bytes),
        restart_spacing=restart_spacing,
        object_count=len(manifest.objects),
        max_span_bytes=max(spans),
    )


# ``seal`` is the short alias used in prose about "sealing" a repair set.
seal = create_repair_set


# ---------------------------------------------------------------------------
# Sources: bytes-by-(file, offset, length)
# ---------------------------------------------------------------------------

class DirectorySource:
    """Read bytes from a local directory, counting how many bytes were fetched.

    This is the reference implementation of the remote medium used by the
    tests: the repair reader only ever asks for ``(name, offset, length)``.
    """

    def __init__(self, root: 'str | os.PathLike') -> None:
        self.root = Path(root)
        self.bytes_fetched = 0
        self.requests: list[tuple[str, int, int]] = []

    def read(self, name: str, offset: int, length: int) -> bytes:
        """Return ``length`` bytes of file ``name`` starting at ``offset``."""
        if length < 0 or offset < 0:
            raise ValueError('offset and length must be non-negative')
        path = self.root / name
        self.requests.append((name, offset, length))
        try:
            size = path.stat().st_size
        except OSError:
            raise FileNotFoundError(name) from None
        if offset > size or length > size - offset:
            raise RepairDataError(
                f'requested range [{offset}, {offset + length}) of {name!r} is outside the file '
                f'(size {size})'
            )
        with open(path, 'rb') as handle:
            handle.seek(offset)
            data = handle.read(length)
        if len(data) != length:
            raise RepairDataError(f'{name!r} ended before the requested range could be read')
        self.bytes_fetched += len(data)
        return data

    def size(self, name: str) -> int:
        """Return the size of file ``name`` (not counted as fetched bytes)."""
        return (self.root / name).stat().st_size

    def reset_counter(self) -> None:
        """Reset :attr:`bytes_fetched` (used by the sampling cost accounting)."""
        self.bytes_fetched = 0


class MemorySource:
    """In-memory implementation of the same interface as :class:`DirectorySource`."""

    def __init__(self, files: Mapping[str, bytes]) -> None:
        self.files = {str(name): bytes(data) for name, data in files.items()}
        self.bytes_fetched = 0

    def read(self, name: str, offset: int, length: int) -> bytes:
        """Return ``length`` bytes of file ``name`` starting at ``offset``."""
        if length < 0 or offset < 0:
            raise ValueError('offset and length must be non-negative')
        try:
            data = self.files[name]
        except KeyError:
            raise FileNotFoundError(name) from None
        if offset > len(data) or length > len(data) - offset:
            raise RepairDataError(
                f'requested range [{offset}, {offset + length}) of {name!r} is outside the file '
                f'(size {len(data)})'
            )
        self.bytes_fetched += length
        return data[offset : offset + length]

    def size(self, name: str) -> int:
        """Return the size of file ``name`` (not counted as fetched bytes)."""
        if name not in self.files:
            raise FileNotFoundError(name)
        return len(self.files[name])

    def reset_counter(self) -> None:
        """Reset :attr:`bytes_fetched`."""
        self.bytes_fetched = 0


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------

class RepairSetReader:
    """Read a sealed repair set through a byte-range source.

    The reader fetches repair material lazily: constructing it reads only the
    credential and the manifest.  ``pack`` bytes are fetched from ``pack-<id>``
    files on the same source (the remote medium stores them next to the repair
    files); missing packs simply make those bytes unavailable.
    """

    def __init__(
        self,
        source: DirectorySource | MemorySource,
        credential: bytes | None = None,
    ) -> None:
        self.source = source
        # Only the credential (tiny) and the manifest are read up front.
        if credential is None:
            credential = source.read(CREDENTIAL_NAME, 0, source.size(CREDENTIAL_NAME))
        self.credential = credential
        self._credential = _parse_credential(credential)
        manifest_bytes = source.read(MANIFEST_NAME, 0, source.size(MANIFEST_NAME))
        manifest, _sections = _parse_manifest(manifest_bytes)
        _verify_manifest(self._credential, manifest, manifest_bytes)
        self.manifest = manifest
        self.manifest_bytes = manifest_bytes
        self._pack_ids = tuple(pack.pack_id for pack in manifest.packs)
        self._by_key = {obj.hashkey: obj for obj in manifest.objects}
        self._available_packs: set[int] | None = None
        self._damage_cache: dict[tuple[int, int], bool] = {}
        self._chunk_cache: dict[tuple[int, int], bytes] = {}

    # -- metadata ---------------------------------------------------------

    @property
    def pack_ids(self) -> tuple[int, ...]:
        """Pack ids in repair-set order."""
        return self._pack_ids

    @property
    def set_id(self) -> str:
        """Hexadecimal identifier of the repair set."""
        return self.manifest.set_id.hex()

    def objects(self) -> tuple[ObjectInfo, ...]:
        """All objects contained in the repair set."""
        return self.manifest.objects

    def object_size(self, hashkey: str | bytes) -> int:
        """Original (decompressed) size of one object."""
        return self._object(hashkey).size

    def _object(self, hashkey: str | bytes) -> ObjectInfo:
        try:
            key = _normalise_key(hashkey)
        except (TypeError, ValueError) as exc:
            raise InvalidRange(str(exc)) from None
        try:
            return self._by_key[key]
        except KeyError:
            raise ObjectNotFound(
                f'object {key} is not part of this repair set'
            ) from None

    # -- pack availability ------------------------------------------------

    def verify(self) -> None:
        """Check the repair material against the credential.

        Reads the parity and windows files and compares them with the credential
        (the manifest was already checked in ``__init__``).  Raises
        :class:`RepairDataError` if any of them is truncated, corrupted, or
        inconsistent with the credential.
        """
        parity_bytes = self.source.read(PARITY_NAME, 0, self.source.size(PARITY_NAME))
        windows_bytes = self.source.read(WINDOWS_NAME, 0, self.source.size(WINDOWS_NAME))
        _verify_auxiliary(self._credential, parity_bytes, windows_bytes)

    def _pack_size_on_medium(self, pack_index: int) -> int | None:
        """Return the size of the pack file on the medium, or None if missing."""
        name = f'pack-{self._pack_ids[pack_index]}'
        try:
            return self.source.size(name)
        except (FileNotFoundError, OSError):
            return None

    def _pack_names(self) -> dict[int, str]:
        return {index: f'pack-{pack_id}' for index, pack_id in enumerate(self._pack_ids)}

    def _pack_sha256(self, pack_index: int) -> bytes | None:
        """Hash one pack file on the medium; ``None`` if it is missing."""
        name = self._pack_names()[pack_index]
        try:
            size = self.source.size(name)
        except (FileNotFoundError, OSError):
            return None
        hasher = hashlib.sha256()
        position = 0
        while position < size:
            chunk = self.source.read(name, position, min(SEG_SIZE, size - position))
            hasher.update(chunk)
            position += len(chunk)
        return hasher.digest()

    def detect_damage(self, deep: bool = True) -> DamageReport:
        """Locate damaged and missing packs/segments.

        :param deep: if true (default), hash the whole file of every pack that
            is not obviously damaged, so that even a single flipped byte is
            reported.  If false, only the per-segment digests are checked, which
            keeps the number of fetched bytes small (this can miss a
            modification that leaves the segment digest intact - impossible
            without a SHA-256 collision - but also misses nothing that matters).
        """
        damaged: dict[int, tuple[int, ...]] = {}
        missing: list[int] = []
        intact: list[int] = []
        for pack_index, pack in enumerate(self.manifest.packs):
            actual_size = self._pack_size_on_medium(pack_index)
            if actual_size is None:
                missing.append(pack.pack_id)
                continue
            bad_segments = self._damaged_segments(pack_index, actual_size)
            if actual_size > pack.size:
                # Bytes beyond the declared pack size: report the extra segment.
                bad_segments.append(pack.segment_count)
            if deep:
                # Also hash the whole file: catches a file whose length is right
                # but whose segment digests happen to be stale for another reason.
                if self._pack_sha256(pack_index) != pack.sha256 and not bad_segments:
                    raise RepairDataError(
                        f'pack {pack.pack_id} does not match the manifest but all of its segments do'
                    )
            if bad_segments:
                damaged[pack.pack_id] = tuple(bad_segments)
            else:
                intact.append(pack.pack_id)
        return DamageReport(
            pack_ids=self._pack_ids,
            damaged=damaged,
            missing_packs=tuple(missing),
            intact_packs=tuple(intact),
        )

    def _damaged_segments(self, pack_index: int, actual_size: int) -> list[int]:
        pack = self.manifest.packs[pack_index]
        digests = self.manifest.segment_digests[pack_index]
        name = self._pack_names()[pack_index]
        bad = []
        for segment in range(pack.segment_count):
            expected = digests[segment]
            start = segment * SEG_SIZE
            length = pack.segment_length(segment)
            if start >= actual_size:
                bad.append(segment)
                continue
            available = min(length, actual_size - start)
            data = self.source.read(name, start, available)
            if available < length or segment_digest(data) != expected:
                bad.append(segment)
        return bad

    def _segment_bytes(self, pack_index: int, segment: int) -> bytes | None:
        """Fetch the stored bytes of one segment, or ``None`` if unavailable."""
        pack = self.manifest.packs[pack_index]
        if segment >= pack.segment_count:
            return None
        actual_size = self._pack_size_on_medium(pack_index)
        if actual_size is None:
            return None
        start = segment * SEG_SIZE
        length = pack.segment_length(segment)
        if start >= actual_size:
            return None
        available = min(length, actual_size - start)
        data = self.source.read(self._pack_names()[pack_index], start, available)
        if available < length:
            return None
        return data

    def _segment_bad(self, pack_index: int, segment: int) -> bool:
        """Whether a segment is missing, truncated or fails its digest (cached)."""
        key = (pack_index, segment)
        cached = self._damage_cache.get(key)
        if cached is None:
            pack = self.manifest.packs[pack_index]
            if segment >= pack.segment_count:
                cached = True
            else:
                cached = not self._segment_ok(pack_index, segment, self._segment_bytes(pack_index, segment))
            self._damage_cache[key] = cached
        return cached

    def _segment_ok(self, pack_index: int, segment: int, data: bytes | None) -> bool:
        if data is None:
            return False
        if len(data) != self.manifest.packs[pack_index].segment_length(segment):
            return False
        return segment_digest(data) == self.manifest.segment_digests[pack_index][segment]

    def _one_parity_chunk(self, segment: int, parity_index: int) -> bytes:
        """Fetch and verify one parity chunk of ``segment``."""
        entry = self.manifest.parity[segment]
        half = entry.length // 2
        raw = self.source.read(PARITY_NAME, entry.offset + parity_index * half, half)
        if hashlib.sha256(raw).digest() != entry.sha256[parity_index]:
            raise RepairDataError(f'the parity chunk {parity_index} of segment {segment} is corrupted')
        return raw

    def _parity_available(self, segment: int) -> bool:
        """Whether the parity chunks of ``segment`` are intact on the medium."""
        entry = self.manifest.parity[segment]
        try:
            size = self.source.size(PARITY_NAME)
        except (FileNotFoundError, OSError):
            return False
        if entry.offset + entry.length > size:
            return False
        return True

    def _resolve_segment(self, segment: int, wanted: int, reconstructed: set[int] | None) -> bytes:
        cache_key = (wanted, segment)
        cached = self._chunk_cache.get(cache_key)
        if cached is not None:
            return cached
        result = self._resolve_segment_uncached(segment, wanted, reconstructed)
        self._chunk_cache[cache_key] = result
        return result

    def _resolve_segment_uncached(
        self, segment: int, wanted: int, reconstructed: set[int] | None
    ) -> bytes:
        """Return the stored bytes of ``segment`` of pack index ``wanted``.

        Reads the pack itself when intact; otherwise rebuilds it from the other
        segments of the same segment number, fetching only as much parity as
        the number of missing chunks requires.
        """
        pack = self.manifest.packs[wanted]
        length = pack.segment_length(segment)
        if length == 0:
            raise RepairDataError(f'segment {segment} does not exist in pack {pack.pack_id}')
        data = self._segment_bytes(wanted, segment)
        if self._segment_ok(wanted, segment, data):
            return data  # type: ignore[return-value]
        # Need reconstruction.  Gather the remaining seven data chunks and the
        # two parity chunks; tolerate further damage as long as at most two
        # chunks are unavailable.
        parity_length = self.manifest.parity[segment].length // 2
        available: list[bytes | None] = [None] * (SET_SIZE + PARITY_COUNT)
        for pack_index in range(SET_SIZE):
            if pack_index == wanted:
                continue
            other = self.manifest.packs[pack_index]
            if segment >= other.segment_count:
                # Pack is shorter than this segment: zero padding.
                available[pack_index] = bytes(parity_length)
                continue
            chunk = self._segment_bytes(pack_index, segment)
            if self._segment_ok(pack_index, segment, chunk):
                # Shorter packs are zero-padded to the parity chunk length.
                available[pack_index] = chunk + bytes(parity_length - len(chunk))  # type: ignore[operator]
            else:
                available[pack_index] = None
        missing = [index for index in range(SET_SIZE) if available[index] is None]
        if len(missing) > PARITY_COUNT:
            raise UnrecoverableError(
                f'segment {segment} is damaged in packs '
                f'{sorted(self._pack_ids[index] for index in missing)}; at most {PARITY_COUNT} can be rebuilt'
            )
        if not self._parity_available(segment):
            raise UnrecoverableError(
                f'the parity for segment {segment} is not available on the medium'
            )
        needed_parity = len(missing)
        for parity_offset in range(needed_parity):
            available[SET_SIZE + parity_offset] = self._one_parity_chunk(segment, parity_offset)
        try:
            rebuilt = decode_missing(available, missing)
        except ValueError as exc:
            raise UnrecoverableError(f'cannot rebuild segment {segment}: {exc}') from exc
        if reconstructed is not None:
            reconstructed.update(missing)
        result = rebuilt[wanted][:length]
        if self._segment_ok(wanted, segment, result):
            return result
        raise UnrecoverableError(
            f'the rebuilt bytes of segment {segment} of pack {pack.pack_id} do not match the manifest digest'
        )

    def _pack_chunk(self, pack_index: int, offset: int, length: int, reconstructed: set[int]) -> bytes:
        """Return a byte range of one pack, rebuilding damaged segments."""
        pack = self.manifest.packs[pack_index]
        if offset < 0 or length < 0 or offset + length > pack.size:
            raise RepairDataError(
                f'range [{offset}, {offset + length}) is outside pack {pack.pack_id} (size {pack.size})'
            )
        output = bytearray()
        position = offset
        remaining = length
        while remaining:
            segment = position // SEG_SIZE
            within = position % SEG_SIZE
            segment_length = pack.segment_length(segment)
            take = min(remaining, segment_length - within)
            data = self._resolve_segment(segment, pack_index, reconstructed)
            if len(data) != segment_length:  # pragma: no cover - defensive
                raise RepairDataError(
                    f'segment {segment} of pack {pack.pack_id} has {len(data)} bytes, expected {segment_length}'
                )
            output += data[within : within + take]
            position += take
            remaining -= take
        return bytes(output)

    # -- recovery ---------------------------------------------------------

    def recover(self, output_dir: 'str | os.PathLike', verify_objects: bool = True) -> RecoveryReport:
        """Rebuild the eight packs byte-identically into ``output_dir``.

        The repair material is first verified against the credential.  Damaged
        or missing packs are rebuilt from the remaining ones; if that is not
        possible :class:`UnrecoverableError` is raised before any output is
        produced.

        :param output_dir: directory that will receive ``<pack_id>`` files.
        :param verify_objects: also verify every object against its key.
        """
        self.verify()
        report_damage = self.detect_damage(deep=False)
        reconstructed_segments: set[int] = set()
        output = Path(output_dir)
        payloads: list[bytes] = []
        for pack_index, pack in enumerate(self.manifest.packs):
            payload = self._pack_chunk(pack_index, 0, pack.size, reconstructed_segments)
            if hashlib.sha256(payload).digest() != pack.sha256:
                raise UnrecoverableError(
                    f'the reconstructed bytes of pack {pack.pack_id} do not match the manifest digest'
                )
            payloads.append(payload)
        objects_verified = 0
        if verify_objects:
            for obj in self.manifest.objects:
                payload = payloads[obj.pack_index][obj.offset : obj.offset + obj.length]
                if obj.compressed:
                    try:
                        data = zlib.decompress(payload)
                    except zlib.error as exc:
                        raise UnrecoverableError(
                            f'object {obj.hashkey} does not decompress after recovery: {exc}'
                        ) from exc
                    if hashlib.sha256(data).hexdigest() != obj.hashkey:
                        raise UnrecoverableError(
                            f'object {obj.hashkey} does not match its key after recovery'
                        )
                else:
                    if hashlib.sha256(payload).hexdigest() != obj.hashkey:
                        raise UnrecoverableError(
                            f'object {obj.hashkey} does not match its key after recovery'
                        )
                objects_verified += 1
        output.mkdir(parents=True, exist_ok=True)
        paths = []
        for pack, payload in zip(self.manifest.packs, payloads):
            path = output / str(pack.pack_id)
            temporary = path.with_name(path.name + '.tmp')
            with open(temporary, 'wb') as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            paths.append(path)
        damaged = dict(report_damage.damaged)
        for pack_id in report_damage.missing_packs:
            index = self._pack_ids.index(pack_id)
            damaged[pack_id] = tuple(range(self.manifest.packs[index].segment_count))
        return RecoveryReport(
            output_dir=output,
            pack_ids=self._pack_ids,
            damaged=damaged,
            missing_packs=report_damage.missing_packs,
            reconstructed_segments=len(reconstructed_segments),
            objects_verified=objects_verified,
            bytes_fetched=getattr(self.source, 'bytes_fetched', 0),
            pack_paths=tuple(paths),
            set_id=self.set_id,
        )

    # -- sampling ---------------------------------------------------------

    def _object_restarts(self, obj: ObjectInfo) -> list[RestartPoint]:
        return list(self.manifest.restarts[obj.restart_start : obj.restart_start + obj.restart_count])

    def _window_bytes(self, point: RestartPoint) -> bytes:
        data = self.source.read(WINDOWS_NAME, point.window_offset, point.window_length)
        if hashlib.sha256(data).digest() != point.window_sha256:
            raise RepairDataError(
                'a decompression window in the repair material does not match its digest'
            )
        return data

    def sample(self, hashkey: str | bytes, start: int, stop: int) -> bytes:
        """Return the original bytes ``[start, stop)`` of one object.

        Only the bytes needed for the request are fetched from the source; the
        repair material lets the request succeed even when the object's own
        pack and one further pack are missing.

        :raises ObjectNotFound: if the key is not in the repair set.
        :raises InvalidRange: if ``[start, stop)`` is not inside the object.
        :raises UnrecoverableError: if the bytes cannot be verified/rebuilt.
        """
        obj = self._object(hashkey)
        if start < 0 or stop < start or stop > obj.size:
            raise InvalidRange(
                f'range [{start}, {stop}) is not inside object {obj.hashkey} (size {obj.size})'
            )
        if start == stop:
            return b''
        if not obj.compressed:
            return self._sample_uncompressed(obj, start, stop)
        return self._sample_compressed(obj, start, stop)

    def _sample_uncompressed(self, obj: ObjectInfo, start: int, stop: int) -> bytes:
        # Every segment handed back by ``_pack_chunk`` has been checked against
        # the per-segment digest stored in the manifest, and the manifest is
        # authenticated by the credential.  A byte range therefore needs no
        # extra work: verifying the whole object would defeat the point of a
        # range request on a 16 MiB object.
        return self._pack_chunk(obj.pack_index, obj.offset + start, stop - start, set())

    def _span_bounds(self, obj: ObjectInfo, index: int) -> tuple[int, int, int]:
        """Return ``(bit_begin, bit_end, out_end)`` of restaurant span ``index``.

        A span starts at restart point ``index`` and ends where restart point
        ``index + 1`` begins (or at the end of the compressed body).
        """
        points = self._object_restarts(obj)
        point = points[index]
        body_bits = max(0, obj.length - 6) * 8
        if index + 1 < len(points):
            bit_end = points[index + 1].bit_offset
            out_end = points[index + 1].out_offset
        else:
            bit_end = body_bits
            out_end = obj.size
        return point.bit_offset, bit_end, out_end

    def _first_span(self, obj: ObjectInfo, position: int) -> int:
        """Index of the restart span that contains original byte ``position``."""
        index = 0
        for candidate, point in enumerate(self._object_restarts(obj)):
            if point.out_offset <= position:
                index = candidate
            else:
                break
        return index

    def _decompress_span(self, obj: ObjectInfo, index: int, skip: int, count: int) -> bytes:
        """Return original bytes ``[skip, skip + count)`` of restart span ``index``."""
        points = self._object_restarts(obj)
        point = points[index]
        bit_begin, bit_end, out_end = self._span_bounds(obj, index)
        span_length = out_end - point.out_offset
        if skip < 0 or count < 0 or skip + count > span_length:
            raise RepairDataError(f'object {obj.hashkey} has inconsistent restart spans')
        body_length = max(0, obj.length - 6)
        byte_begin = bit_begin // 8
        span_bytes = max(1, (bit_end + 7) // 8 - byte_begin)
        window = self._window_bytes(point)
        # Grow the fetched prefix geometrically, fetching only the new bytes.
        have = 0
        body = b''
        step = 16 * 1024
        while True:
            target = min(body_length - byte_begin, have + step)
            if target <= have:
                raise UnrecoverableError(
                    f'object {obj.hashkey} has a restart span outside the compressed data'
                )
            # ``+2`` skips the zlib header; the last four bytes are the Adler-32.
            body += self._pack_chunk(obj.pack_index, obj.offset + 2 + byte_begin + have, target - have, set())
            have = target
            try:
                data = inflate_prefix(body, bit_begin - byte_begin * 8, window, skip + count)
            except DeflateParseError as exc:
                raise UnrecoverableError(
                    f'cannot decompress object {obj.hashkey} for the requested range: {exc}'
                ) from exc
            if len(data) >= skip + count:
                return data[skip : skip + count]
            if have >= body_length - byte_begin:
                raise UnrecoverableError(
                    f'object {obj.hashkey} decompressed to {len(data)} bytes but the requested range '
                    f'needs {skip + count}'
                )
            # Do not overshoot the span by much: the next restart point is where
            # the caller will continue from.
            step = min(step * 2, max(step, span_bytes - have))

    def _sample_compressed(self, obj: ObjectInfo, start: int, stop: int) -> bytes:
        points = self._object_restarts(obj)
        parts: list[bytes] = []
        position = start
        index = self._first_span(obj, start)
        while position < stop:
            if index >= len(points):
                raise UnrecoverableError(
                    f'object {obj.hashkey} cannot cover the requested range from its restart points'
                )
            base = points[index].out_offset
            _bit_begin, _bit_end, out_end = self._span_bounds(obj, index)
            if out_end <= position:
                raise UnrecoverableError(
                    f'object {obj.hashkey} cannot cover the requested range from its restart points'
                )
            take_end = min(stop, out_end)
            parts.append(self._decompress_span(obj, index, position - base, take_end - position))
            position = take_end
            index += 1
        result = b''.join(parts)
        if len(result) != stop - start:  # pragma: no cover - defensive
            raise UnrecoverableError(f'object {obj.hashkey} produced an incomplete range')
        return result


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------

def open_repair_set(
    source: 'str | os.PathLike | DirectorySource | MemorySource',
    credential: bytes | None = None,
) -> RepairSetReader:
    """Open a repair set stored in a directory (or reachable through a source)."""
    if isinstance(source, (str, os.PathLike)):
        source = DirectorySource(source)
    return RepairSetReader(source, credential=credential)


def detect_damage(
    source: 'str | os.PathLike | DirectorySource | MemorySource',
    credential: bytes | None = None,
    deep: bool = True,
) -> DamageReport:
    """Locate damaged packs/segments without writing anything."""
    return open_repair_set(source, credential=credential).detect_damage(deep=deep)


def sample(
    source: 'str | os.PathLike | DirectorySource | MemorySource',
    hashkey: str | bytes,
    start: int,
    stop: int,
    credential: bytes | None = None,
) -> bytes:
    """Return original bytes ``[start, stop)`` of ``hashkey`` from a repair set."""
    return open_repair_set(source, credential=credential).sample(hashkey, start, stop)


def recover(
    source: 'str | os.PathLike | DirectorySource | MemorySource',
    output_dir: 'str | os.PathLike',
    credential: bytes | None = None,
    verify_objects: bool = True,
) -> RecoveryReport:
    """Recover the eight packs of a repair set into ``output_dir``."""
    return open_repair_set(source, credential=credential).recover(output_dir, verify_objects=verify_objects)


#: Alias used by callers that think of the reader as a "client".
RepairClient = RepairSetReader
