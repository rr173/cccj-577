"""Tests for the pack repair set (``disk_objectstore.repair``)."""

from __future__ import annotations

import hashlib
import io
import os
import struct
import zlib
from pathlib import Path

import pytest

from disk_objectstore import Container
from disk_objectstore import repair as repair_mod
from disk_objectstore.repair import (
    CREDENTIAL_NAME,
    MANIFEST_NAME,
    PARITY_NAME,
    WINDOWS_NAME,
    DirectorySource,
    InvalidRange,
    MemorySource,
    ObjectNotFound,
    RepairDataError,
    RepairSealError,
    RepairSetReader,
    UnrecoverableError,
    create_repair_set,
    detect_damage,
    open_repair_set,
    recover,
    sample,
    select_packs,
)

from disk_objectstore._repair_codec import _LIBZ as _REPAIR_LIBZ

pytestmark = pytest.mark.skipif(_REPAIR_LIBZ is None, reason='libz is required for DEFLATE restarts')

PACK_SIZE = 1 * 1024 * 1024


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

def _make_container(folder: Path, objects: list[bytes], compress: bool = True) -> Container:
    container = Container(folder)
    # A tiny pack size target puts every object in its own pack.
    container.init_container(clear=True, pack_size_target=1)
    for content in objects:
        container.add_object(content)
    container.pack_all_loose(compress=compress)
    return container


def _mixed_objects(count: int = 8) -> list[bytes]:
    """Deterministic objects mixing compressible runs and random-like data.

    The compressible parts force zlib to emit real compressed spans with
    windows; the incompressible parts keep the packs realistically sized.
    """
    objects = []
    for index in range(count):
        seed = hashlib.sha256(b'object-%d' % index).digest()
        block = bytearray()
        value = seed
        while len(block) < PACK_SIZE:
            value = hashlib.sha256(value).digest()
            block += value
        body = bytearray(bytes(block))
        # Overwrite every other 64 KiB region with highly compressible text.
        for offset in range(0, len(body), 2 * 65536):
            body[offset : offset + 65536] = (b'compressible-%d-' % index) * 4096
        head = (b'head-%d-' % index) * 2000
        objects.append((head + bytes(body))[: PACK_SIZE + index * 137])
    return objects


def _make_compressed_container(folder: Path, contents: list[bytes] | None = None) -> Container:
    """Eight packs holding one compressed object each."""
    container = Container(folder)
    container.init_container(clear=True, pack_size_target=1)
    if contents is None:
        contents = [b'compress-me-%d-' % index * 2000 for index in range(8)]
    for content in contents:
        container.add_object(content)
    container.pack_all_loose(compress=True)
    return container


def _make_uncompressed_container(folder: Path) -> Container:
    """Eight small packs holding one uncompressed object each."""
    container = Container(folder)
    container.init_container(clear=True, pack_size_target=1)
    for index in range(8):
        container.add_object(bytes([index]) * 5000 + b'payload-%d' % index)
    container.pack_all_loose(compress=False)
    return container


@pytest.fixture(scope='module')
def sealed(tmp_path_factory):
    """A sealed repair set and everything needed to check it."""
    base = tmp_path_factory.mktemp('repair')
    folder = base / 'repo'
    objects = _mixed_objects()
    container = _make_container(folder, objects)
    keys = sorted(container.list_all_objects())
    container.close()
    out = base / 'repair'
    info = create_repair_set(folder, out)
    remote = base / 'remote'
    remote.mkdir()
    for name in (MANIFEST_NAME, PARITY_NAME, WINDOWS_NAME, CREDENTIAL_NAME):
        (remote / name).write_bytes((out / name).read_bytes())
    for pack_id in info.pack_ids:
        (remote / f'pack-{pack_id}').write_bytes((folder / 'packs' / str(pack_id)).read_bytes())
    originals = {}
    import sqlite3

    connection = sqlite3.connect(str(folder / 'packs.idx'))
    rows = connection.execute(
        'SELECT hashkey, pack_id, offset, length, compressed, size FROM db_object'
    ).fetchall()
    connection.close()
    for hashkey, pack_id, offset, length, compressed, size in rows:
        payload = (folder / 'packs' / str(pack_id)).read_bytes()[offset : offset + length]
        originals[hashkey] = zlib.decompress(payload) if compressed else payload
    return {
        'base': base,
        'folder': folder,
        'objects': objects,
        'info': info,
        'remote': remote,
        'rows': rows,
        'originals': originals,
        'keys': keys,
    }


def _pack_of(folder: Path, key: str) -> int:
    import sqlite3

    connection = sqlite3.connect(str(folder / 'packs.idx'))
    row = connection.execute('SELECT pack_id FROM db_object WHERE hashkey=?', (key,)).fetchone()
    connection.close()
    return int(row[0])


class Remote:
    """A copy of the remote medium into which damage can be injected."""

    def __init__(self, base: Path, source: Path) -> None:
        self.path = base
        if self.path.exists():
            import shutil

            shutil.rmtree(self.path)
        self.path.mkdir(parents=True)
        for entry in source.iterdir():
            (self.path / entry.name).write_bytes(entry.read_bytes())

    def overwrite(self, name: str, offset: int, data: bytes) -> None:
        payload = bytearray((self.path / name).read_bytes())
        if offset + len(data) > len(payload):
            payload.extend(bytes(offset + len(data) - len(payload)))
        for index, value in enumerate(data):
            payload[offset + index] ^= value
        (self.path / name).write_bytes(bytes(payload))

    def truncate(self, name: str, length: int) -> None:
        payload = (self.path / name).read_bytes()
        (self.path / name).write_bytes(payload[:length])

    def remove(self, name: str) -> None:
        (self.path / name).unlink()

    def source(self) -> DirectorySource:
        return DirectorySource(self.path)


# ---------------------------------------------------------------------------
# Selection and sealing
# ---------------------------------------------------------------------------

def test_select_packs_largest(sealed, tmp_path):
    folder = tmp_path / 'repo'
    container = _make_container(folder, [os.urandom(50000 + index * 10) for index in range(10)])
    container.close()
    sizes = {
        int(path.name): path.stat().st_size for path in (folder / 'packs').iterdir()
    }
    chosen = select_packs(folder, count=8)
    assert len(chosen) == 8
    # The eight largest packs (ties broken by pack id) must be selected.
    expected = sorted(sizes, key=lambda pack_id: (-sizes[pack_id], pack_id))[:8]
    assert chosen == sorted(expected)


def test_select_packs_explicit(sealed):
    ids = sealed['info'].pack_ids
    assert select_packs(sealed['folder'], pack_ids=ids) == sorted(ids)
    with pytest.raises(RepairSealError):
        select_packs(sealed['folder'], pack_ids=list(ids)[:-1] + [999])


def test_seal_leaves_originals_untouched(sealed):
    folder = sealed['folder']
    before = {
        path.name: (path.stat().st_mtime_ns, path.read_bytes())
        for path in (folder / 'packs').iterdir()
    }
    index_before = (folder / 'packs.idx').read_bytes()
    out = sealed['base'] / 'reseal'
    create_repair_set(folder, out)
    after = {
        path.name: (path.stat().st_mtime_ns, path.read_bytes())
        for path in (folder / 'packs').iterdir()
    }
    assert before == after
    assert (folder / 'packs.idx').read_bytes() == index_before


def test_seal_rejects_digest_mismatch(tmp_path):
    folder = tmp_path / 'repo'
    container = _make_uncompressed_container(folder)
    container.close()
    import sqlite3

    connection = sqlite3.connect(str(folder / 'packs.idx'))
    hashkey, pack_id, offset, length, compressed, _size = connection.execute(
        'SELECT hashkey, pack_id, offset, length, compressed, size FROM db_object LIMIT 1'
    ).fetchone()
    connection.close()
    assert not compressed
    with open(folder / 'packs' / str(pack_id), 'r+b') as handle:
        handle.seek(offset + 10)
        original = handle.read(1)
        handle.seek(offset + 10)
        handle.write(b'\x00' if original != b'\x00' else b'\x01')
    with pytest.raises(RepairSealError, match='recomputed digest'):
        create_repair_set(folder, tmp_path / 'out')


def test_seal_rejects_length_mismatch(sealed, tmp_path):
    folder = tmp_path / 'repo'
    container = _make_uncompressed_container(folder)
    container.close()
    import sqlite3

    connection = sqlite3.connect(str(folder / 'packs.idx'))
    hashkey, pack_id, offset, length, size = connection.execute(
        'SELECT hashkey, pack_id, offset, length, size FROM db_object LIMIT 1'
    ).fetchone()
    connection.execute('UPDATE db_object SET length=? WHERE hashkey=?', (length - 1, hashkey))
    connection.commit()
    connection.close()
    with pytest.raises(RepairSealError):
        create_repair_set(folder, tmp_path / 'out')


def test_seal_rejects_broken_compressed_stream(sealed, tmp_path):
    folder = tmp_path / 'repo'
    contents = [b'compress-me-%d-' % index * 2000 for index in range(8)]
    container = _make_compressed_container(folder, contents)
    container.close()
    import sqlite3

    connection = sqlite3.connect(str(folder / 'packs.idx'))
    pack_id, offset, length = connection.execute(
        'SELECT pack_id, offset, length FROM db_object ORDER BY pack_id LIMIT 1'
    ).fetchone()
    connection.close()
    # Wipe the Adler-32 trailer: the object is then not a complete zlib stream.
    with open(folder / 'packs' / str(pack_id), 'r+b') as handle:
        handle.seek(offset + length - 4)
        handle.write(b'\x00\x00\x00\x00')
    with pytest.raises(RepairSealError, match='zlib stream'):
        create_repair_set(folder, tmp_path / 'out')


def test_seal_rejects_stream_crossing_object_boundary(tmp_path):
    folder = tmp_path / 'repo'
    _make_compressed_container(folder).close()
    import sqlite3

    connection = sqlite3.connect(str(folder / 'packs.idx'))
    key, pack_id, offset, length, size = connection.execute(
        'SELECT hashkey, pack_id, offset, length, size FROM db_object ORDER BY pack_id LIMIT 1'
    ).fetchone()
    # Claim the object is shorter than it is: the stream then crosses the boundary.
    connection.execute('UPDATE db_object SET length=? WHERE hashkey=?', (length - 3, key))
    connection.commit()
    connection.close()
    with pytest.raises(RepairSealError):
        create_repair_set(folder, tmp_path / 'out')


def test_seal_requires_eight_packs(tmp_path):
    folder = tmp_path / 'repo'
    container = _make_container(folder, [b'one', b'two'])
    container.close()
    with pytest.raises(RepairSealError, match='exactly 8 packs'):
        create_repair_set(folder, tmp_path / 'out')


def test_seal_output_directory_not_empty(sealed, tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'junk').write_text('x')
    with pytest.raises(RepairSealError, match='not empty'):
        create_repair_set(sealed['folder'], out)
    info = create_repair_set(sealed['folder'], out, overwrite=True)
    assert info.object_count == 8


def test_seal_uncompressed_and_compressed_mixed(tmp_path):
    folder = tmp_path / 'repo'
    container = Container(folder)
    container.init_container(clear=True, pack_size_target=1)
    # Six uncompressed objects written directly to their own packs...
    raw_keys = container.add_objects_to_pack(
        [bytes([index]) * 3000 for index in range(6)], compress=False
    )
    assert len({container.get_object_meta(key).pack_id for key in raw_keys}) == 6
    # ...plus two compressed objects packed from the loose area.
    compressed_keys = [container.add_object(b'zzzz-%d-' % index * 5000) for index in range(2)]
    container.pack_all_loose(compress=True)
    container.close()
    info = create_repair_set(folder, tmp_path / 'repair', copy_packs=True)
    reader = RepairSetReader(DirectorySource(tmp_path / 'repair'))
    flags = {obj.compressed for obj in reader.manifest.objects}
    assert flags == {True, False}
    assert info.object_count == 8
    for key in raw_keys:
        assert reader.sample(key, 7, 42) == bytes([raw_keys.index(key)]) * 35
    for key in compressed_keys:
        index = compressed_keys.index(key)
        assert reader.sample(key, 0, 11) == (b'zzzz-%d-' % index * 5000)[:11]


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------

def test_recover_clean(sealed, tmp_path):
    reader = RepairSetReader(sealed['remote_source']()) if 'remote_source' in sealed else RepairSetReader(
        DirectorySource(sealed['remote'])
    )
    out = tmp_path / 'recovered'
    report = reader.recover(out)
    assert report.is_intact
    assert report.objects_verified == 8
    for pack_id in sealed['info'].pack_ids:
        expected = (sealed['folder'] / 'packs' / str(pack_id)).read_bytes()
        assert (out / str(pack_id)).read_bytes() == expected


@pytest.mark.parametrize(
    'missing, damaged',
    [
        ((), {}),
        ((4,), {}),
        ((), {2: [(3 * 65536 + 17, b'\xaa')]}),
        ((4,), {2: [(3 * 65536 + 17, b'\xaa')], 7: [(5 * 65536 + 3, b'\x01')]}),
        ((0, 5), {}),
    ],
)
def test_recover_damage(sealed, tmp_path, missing, damaged):
    remote = Remote(tmp_path / 'remote', sealed['remote'])
    for pack_id in missing:
        remote.remove(f'pack-{pack_id}')
    for pack_id, changes in damaged.items():
        for offset, payload in changes:
            remote.overwrite(f'pack-{pack_id}', offset, payload)
    reader = RepairSetReader(remote.source())
    report = reader.detect_damage()
    assert set(report.missing_packs) == set(missing)
    for pack_id in damaged:
        if pack_id not in missing:
            assert pack_id in report.damaged
    out = tmp_path / 'out'
    result = reader.recover(out)
    assert set(result.missing_packs) == set(missing)
    for pack_id in sealed['info'].pack_ids:
        expected = (sealed['folder'] / 'packs' / str(pack_id)).read_bytes()
        assert (out / str(pack_id)).read_bytes() == expected


def test_recover_truncation(sealed, tmp_path):
    remote = Remote(tmp_path / 'remote', sealed['remote'])
    size = (sealed['remote'] / 'pack-3').stat().st_size
    remote.truncate('pack-3', size // 2)
    report = detect_damage(remote.source())
    assert 3 in report.damaged
    out = tmp_path / 'out'
    recover(remote.source(), out)
    assert (out / '3').read_bytes() == (sealed['folder'] / 'packs' / '3').read_bytes()


def test_recover_reports_unrecoverable(sealed, tmp_path):
    remote = Remote(tmp_path / 'remote', sealed['remote'])
    remote.remove('pack-1')
    remote.remove('pack-2')
    # Damage a third pack at a segment that packs 1 and 2 also occupy.
    reader = RepairSetReader(remote.source())
    payload = bytearray((remote.path / 'pack-0').read_bytes())
    payload[1 * 65536 + 5] ^= 0xFF
    (remote.path / 'pack-0').write_bytes(bytes(payload))
    with pytest.raises(UnrecoverableError):
        reader.recover(tmp_path / 'out')
    # No partially written pack must remain.
    if (tmp_path / 'out').exists():
        assert not list((tmp_path / 'out').iterdir())


def test_failure_does_not_poison_the_process(sealed, tmp_path):
    remote = Remote(tmp_path / 'remote', sealed['remote'])
    for pack_id in (0, 1, 2):
        remote.remove(f'pack-{pack_id}')
    reader = RepairSetReader(remote.source())
    with pytest.raises(UnrecoverableError):
        reader.recover(tmp_path / 'out')
    # A fresh, valid request must work in the same process.
    good = RepairSetReader(DirectorySource(sealed['remote']))
    assert good.recover(tmp_path / 'out2').objects_verified == 8
    key = sealed['keys'][0]
    assert good.sample(key, 0, 16) == sealed['originals'][key][:16]


# ---------------------------------------------------------------------------
# Integrity of the repair material itself
# ---------------------------------------------------------------------------

def _copy_remote(sealed, tmp_path):
    return Remote(tmp_path / 'remote', sealed['remote'])


@pytest.mark.parametrize('name', [CREDENTIAL_NAME, MANIFEST_NAME, PARITY_NAME, WINDOWS_NAME])
def test_truncated_repair_material(sealed, tmp_path, name):
    remote = _copy_remote(sealed, tmp_path)
    size = (remote.path / name).stat().st_size
    if size == 0:
        pytest.skip('file is empty for this set')
    remote.truncate(name, size // 2)
    if name == CREDENTIAL_NAME:
        with pytest.raises(RepairDataError):
            RepairSetReader(remote.source())
    elif name == MANIFEST_NAME:
        with pytest.raises(RepairDataError):
            RepairSetReader(remote.source())
    else:
        reader = RepairSetReader(remote.source())
        with pytest.raises((RepairDataError, UnrecoverableError)):
            reader.recover(tmp_path / 'out')


def test_corrupted_manifest_identifier(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    remote.overwrite(MANIFEST_NAME, 0, b'\xff')
    with pytest.raises(RepairDataError, match='magic'):
        RepairSetReader(remote.source())


def test_corrupted_credential_is_rejected(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    remote.overwrite(CREDENTIAL_NAME, 20, b'\xff\xff')
    with pytest.raises(RepairDataError):
        RepairSetReader(remote.source())


def test_corrupted_parity_is_rejected(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    remote.overwrite(PARITY_NAME, 1000, b'\xff')
    remote.remove('pack-6')
    reader = RepairSetReader(remote.source())
    with pytest.raises(RepairDataError):
        reader.recover(tmp_path / 'out')


def test_record_pointing_outside_file(tmp_path, sealed):
    """A manifest record that points outside its file must be rejected."""
    remote = _copy_remote(sealed, tmp_path)
    manifest_bytes = bytearray((remote.path / MANIFEST_NAME).read_bytes())
    # Resolve the section table and patch the first PACK record offset far out.
    header_size = repair_mod._HEADER_SIZE
    payload_len = struct.unpack_from('<Q', manifest_bytes, 16)[0]
    section_count = struct.unpack_from('<I', manifest_bytes, header_size + 4)[0]
    first_section = header_size + 4 + 4
    offset, length = struct.unpack_from('<QQ', manifest_bytes, first_section + 8)
    struct.pack_into('<Q', manifest_bytes, first_section + 8, payload_len - 8)
    # Fix the section CRCs? The payload CRC is unchanged; only offset moved, so
    # the reader has to notice the out-of-range offset.
    (remote.path / MANIFEST_NAME).write_bytes(bytes(manifest_bytes))
    with pytest.raises(RepairDataError):
        RepairSetReader(remote.source())


def test_manifest_tampering_detected_by_credential(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    payload = (remote.path / MANIFEST_NAME).read_bytes()
    # Flip a byte in the middle (a record, not the header CRC).
    data = bytearray(payload)
    data[len(data) // 2] ^= 0x01
    (remote.path / MANIFEST_NAME).write_bytes(bytes(data))
    with pytest.raises(RepairDataError):
        RepairSetReader(remote.source())


def test_open_with_external_credential(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    remote.remove(CREDENTIAL_NAME)
    reader = RepairSetReader(remote.source(), credential=sealed['info'].credential)
    assert reader.set_id == sealed['info'].set_id
    # A wrong credential must be rejected.
    bad = bytearray(sealed['info'].credential)
    bad[-1] ^= 0xFF
    with pytest.raises(RepairDataError):
        RepairSetReader(remote.source(), credential=bytes(bad))


def test_memory_source_matches_directory(sealed):
    files = {
        name: (sealed['remote'] / name).read_bytes()
        for name in (MANIFEST_NAME, PARITY_NAME, WINDOWS_NAME, CREDENTIAL_NAME)
    }
    for pack_id in sealed['info'].pack_ids:
        files[f'pack-{pack_id}'] = (sealed['remote'] / f'pack-{pack_id}').read_bytes()
    reader = RepairSetReader(MemorySource(files))
    key = sealed['keys'][2]
    assert reader.sample(key, 100, 5000) == sealed['originals'][key][100:5000]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def _all_objects(sealed):
    return [(row[0], row[1], row[5]) for row in sealed['rows']]


def test_sample_every_object_bounds(sealed):
    source = DirectorySource(sealed['remote'])
    reader = RepairSetReader(source)
    for hashkey, _pack_id, size in _all_objects(sealed):
        expected = sealed['originals'][hashkey]
        for start, stop in [(0, 0), (0, 1), (0, 32768), (size - 1, size), (size - 32768, size), (123, 4567)]:
            if start < 0 or stop > size or stop < start:
                continue
            assert reader.sample(hashkey, start, stop) == expected[start:stop]


def test_sample_invalid_requests(sealed):
    reader = RepairSetReader(DirectorySource(sealed['remote']))
    key, _pack_id, size = _all_objects(sealed)[0]
    with pytest.raises(ObjectNotFound):
        reader.sample('0' * 64, 0, 10)
    with pytest.raises(ValueError):
        reader.sample('not-a-key', 0, 10)
    with pytest.raises(InvalidRange):
        reader.sample(key, -1, 10)
    with pytest.raises(InvalidRange):
        reader.sample(key, 10, 5)
    with pytest.raises(InvalidRange):
        reader.sample(key, 0, size + 1)
    assert reader.sample(key, 5, 5) == b''


def test_sample_with_target_and_other_pack_missing(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    rows = sealed['rows']
    key = next(row[0] for row in rows if row[1] == 3)
    other = next(row[1] for row in rows if row[1] != 3)
    remote.remove('pack-3')
    remote.remove(f'pack-{other}')
    reader = RepairSetReader(remote.source())
    source = reader.source
    expected = sealed['originals'][key]
    size = len(expected)
    for start in (0, 12345, size // 2, size - 32768, size - 1):
        stop = min(size, start + 32768)
        source.reset_counter()
        assert reader.sample(key, start, stop) == expected[start:stop]
        assert source.bytes_fetched <= 8 * 1024 * 1024


def test_sample_with_target_damaged(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    key = next(row[0] for row in sealed['rows'] if row[1] == 5)
    expected = sealed['originals'][key]
    size = len(expected)
    remote.overwrite('pack-5', 7 * 65536 + 11, b'\xff')
    remote.remove('pack-1')
    reader = RepairSetReader(remote.source())
    for start in (0, 7 * 65536, size // 2, size - 32768):
        stop = min(size, start + 32768)
        assert reader.sample(key, start, stop) == expected[start:stop]


def test_sample_cold_start_budget(sealed):
    """Cold start, arbitrary 32 KiB range, target + one other pack missing."""
    remote = _copy_remote(sealed, Path('/tmp') / 'budget') if False else None
    # This test must not leave files behind, so build the source in memory.
    files = {
        name: (sealed['remote'] / name).read_bytes()
        for name in (MANIFEST_NAME, PARITY_NAME, WINDOWS_NAME, CREDENTIAL_NAME)
    }
    rows = sealed['rows']
    target_pack = 0
    other_pack = 1
    for row in rows:
        if row[1] not in (target_pack, other_pack):
            files[f'pack-{row[1]}'] = (sealed['remote'] / f'pack-{row[1]}').read_bytes()
    key = next(row[0] for row in rows if row[1] == target_pack)
    expected = sealed['originals'][key]
    size = len(expected)
    for start in (0, size // 3, size - 32768):
        stop = min(size, start + 32768)
        source = MemorySource(files)
        reader = RepairSetReader(source)
        assert reader.sample(key, start, stop) == expected[start:stop]
        # Metadata + parity + pack chunks, from opening the set to returning.
        assert source.bytes_fetched <= 8 * 1024 * 1024


def test_repair_material_size_budget(sealed):
    """The repair material (including credential) must fit in 48 MiB."""
    info = sealed['info']
    total = sum(
        path.stat().st_size
        for path in (info.manifest_path, info.parity_path, info.windows_path, info.credential_path)
    )
    assert total <= 48 * 1024 * 1024
    assert len(info.credential) <= 4096


def test_credential_size(sealed):
    expected = (
        repair_mod._CREDENTIAL_HEADER.size
        + repair_mod._CREDENTIAL_PACK.size * 8
        + 32
    )
    assert len(sealed['info'].credential) == expected
    assert len(sealed['info'].credential) <= 4096


def test_sample_unrecoverable_reports_clearly(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    for pack_id in (2, 3):
        remote.remove(f'pack-{pack_id}')
    remote.overwrite('pack-4', 20, b'\xff\xff\xff')
    reader = RepairSetReader(remote.source())
    key = next(row[0] for row in sealed['rows'] if row[1] == 2)
    with pytest.raises(UnrecoverableError):
        reader.sample(key, 0, 100)


def test_damage_report_lists_pack_and_segment(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    remote.overwrite('pack-4', 2 * 65536 + 9, b'\x7f')
    report = detect_damage(remote.source())
    assert 4 in report.damaged
    assert report.segment_numbers(4) == (2,)
    assert report.damaged_packs == (4,)
    assert not report.is_intact
    assert set(report.intact_packs) == set(sealed['info'].pack_ids) - {4}


def test_module_level_helpers(sealed, tmp_path):
    key = sealed['keys'][1]
    expected = sealed['originals'][key]
    assert sample(sealed['remote'], key, 10, 20) == expected[10:20]
    out = tmp_path / 'out'
    report = recover(sealed['remote'], out)
    assert report.objects_verified == 8
    assert open_repair_set(sealed['remote']).pack_ids == sealed['info'].pack_ids


def test_all_restart_spans_are_reproducible(sealed):
    """Every restart point must reproduce its span from its stored window."""
    reader = RepairSetReader(DirectorySource(sealed['remote']))
    for obj in reader.manifest.objects:
        if not obj.compressed:
            continue
        expected = sealed['originals'][obj.hashkey]
        points = reader._object_restarts(obj)
        for index in range(len(points)):
            base = points[index].out_offset
            _bit_begin, _bit_end, out_end = reader._span_bounds(obj, index)
            data = reader._decompress_span(obj, index, 0, out_end - base)
            assert data == expected[base:out_end]


# ---------------------------------------------------------------------------
# Realistic acceptance scenario: eight 16 MiB objects, one per pack
# ---------------------------------------------------------------------------

REAL_SIZE = 16 * 1024 * 1024


def _sixteen_mib_payload(index: int) -> bytes:
    """Deterministic 16 MiB payload of mostly incompressible data.

    zlib shrinks it by a few percent only, so the packs land in the 14-16.5 MiB
    range quoted by the acceptance scenario.
    """
    seed = hashlib.sha256(b'payload-%d' % index).digest()
    out = bytearray()
    counter = 0
    while len(out) < REAL_SIZE:
        block = hashlib.sha256(seed + counter.to_bytes(8, 'little')).digest()
        # Fully incompressible block (zlib can only squeeze the repeated runs).
        out += block
        out += bytes([index]) * 1
        counter += 1
    return bytes(out[:REAL_SIZE])


@pytest.fixture(scope='module')
def realistic(tmp_path_factory):
    base = tmp_path_factory.mktemp('realistic')
    folder = base / 'repo'
    container = Container(folder)
    container.init_container(clear=True, pack_size_target=1)
    payloads = {}
    for index in range(8):
        data = _sixteen_mib_payload(index)
        payloads[container.add_object(data)] = data
    container.pack_all_loose(compress=True)
    container.close()
    info = create_repair_set(folder, base / 'repair', copy_packs=True)
    return {'base': base, 'folder': folder, 'info': info, 'payloads': payloads}


def test_realistic_repair_material_within_budget(realistic):
    info = realistic['info']
    total = sum(
        path.stat().st_size
        for path in (info.manifest_path, info.parity_path, info.windows_path, info.credential_path)
    )
    assert total <= 48 * 1024 * 1024, f'repair material is {total / 2 ** 20:.1f} MiB'
    assert len(info.credential) <= 4096
    for pack in info.packs:
        assert 14 * 1024 * 1024 <= pack.size <= 16.5 * 1024 * 1024


@pytest.mark.parametrize('position', ['start', 'middle', 'end'])
def test_realistic_cold_start_sampling_budget(realistic, position):
    """Cold start, arbitrary 32 KiB range, target pack and another pack missing."""
    info = realistic['info']
    base = realistic['base']
    remote = base / f'remote-{position}'
    remote.mkdir(exist_ok=True)
    for name in (MANIFEST_NAME, PARITY_NAME, WINDOWS_NAME, CREDENTIAL_NAME):
        (remote / name).write_bytes((info.directory / name).read_bytes())
    missing = {info.pack_ids[0], info.pack_ids[3]}
    for pack_id in info.pack_ids:
        if pack_id not in missing:
            (remote / f'pack-{pack_id}').write_bytes(
                (realistic['folder'] / 'packs' / str(pack_id)).read_bytes()
            )
    key = next(
        obj.hashkey for obj in open_repair_set(remote).manifest.objects
        if open_repair_set(remote).manifest.packs[obj.pack_index].pack_id == info.pack_ids[0]
    )
    data = realistic['payloads'][key]
    size = len(data)
    start = {'start': 0, 'middle': size // 2, 'end': size - 32768}[position]
    source = DirectorySource(remote)
    reader = RepairSetReader(source)
    assert reader.sample(key, start, start + 32768) == data[start : start + 32768]
    assert source.bytes_fetched <= 8 * 1024 * 1024, f'{source.bytes_fetched / 2 ** 20:.1f} MiB fetched'


def test_realistic_recover_and_index_reuse(realistic, tmp_path):
    import shutil

    remote = tmp_path / 'remote'
    remote.mkdir()
    info = realistic['info']
    for name in (MANIFEST_NAME, PARITY_NAME, WINDOWS_NAME, CREDENTIAL_NAME):
        (remote / name).write_bytes((info.directory / name).read_bytes())
    for pack_id in info.pack_ids:
        (remote / f'pack-{pack_id}').write_bytes(
            (realistic['folder'] / 'packs' / str(pack_id)).read_bytes()
        )
    # Destroy one pack completely and truncate another.
    (remote / f'pack-{info.pack_ids[2]}').unlink()
    truncated = info.pack_ids[6]
    payload = (remote / f'pack-{truncated}').read_bytes()
    (remote / f'pack-{truncated}').write_bytes(payload[: len(payload) // 3])
    reader = RepairSetReader(DirectorySource(remote))
    report = reader.detect_damage()
    assert set(report.missing_packs) == {info.pack_ids[2]}
    assert truncated in report.damaged
    out = tmp_path / 'recovered'
    result = reader.recover(out)
    assert result.objects_verified == 8
    for pack_id in info.pack_ids:
        assert (out / str(pack_id)).read_bytes() == (
            realistic['folder'] / 'packs' / str(pack_id)
        ).read_bytes()
    # The original index can be used directly with the recovered packs.
    rebuilt = tmp_path / 'rebuilt'
    shutil.copytree(realistic['folder'], rebuilt)
    shutil.rmtree(rebuilt / 'packs')
    shutil.copytree(out, rebuilt / 'packs')
    container = Container(rebuilt)
    assert container.validate().is_valid()
    for key, data in realistic['payloads'].items():
        assert container.get_object_content(key) == data
    container.close()


def test_pack_longer_than_declared_is_damaged(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    payload = (remote.path / 'pack-2').read_bytes()
    (remote.path / 'pack-2').write_bytes(payload + b'extra-bytes')
    report = detect_damage(remote.source())
    assert 2 in report.damaged
    recover(remote.source(), tmp_path / 'out')
    assert (tmp_path / 'out' / '2').read_bytes() == (sealed['folder'] / 'packs' / '2').read_bytes()


@pytest.fixture(scope='module')
def compressible(tmp_path_factory):
    """A small repair set whose objects are compressible throughout (real windows)."""
    base = tmp_path_factory.mktemp('compressible')
    folder = base / 'repo'
    container = Container(folder)
    container.init_container(clear=True, pack_size_target=1)
    payloads = {}
    for index in range(8):
        # Alternating incompressible and repetitive stretches produces several
        # DEFLATE blocks, whose later restarts need a preset window.
        seed = hashlib.sha256(b'prefix-%d' % index).digest()
        noise = b''.join(
            hashlib.sha256(seed + counter.to_bytes(4, 'little')).digest() for counter in range(300)
        )
        repeat = (b'repeat-%d-' % index) * 3000
        body = (noise + repeat) * 8
        payloads[container.add_object(body)] = body
    container.pack_all_loose(compress=True)
    container.close()
    info = create_repair_set(folder, base / 'repair', copy_packs=True)
    return {'base': base, 'folder': folder, 'info': info, 'payloads': payloads}


def test_corrupted_window_is_rejected(compressible, tmp_path):
    remote = Remote(tmp_path / 'remote', compressible['info'].directory)
    windows_size = (remote.path / WINDOWS_NAME).stat().st_size
    assert windows_size > 0
    remote.overwrite(WINDOWS_NAME, 0, b'\xff')
    # The whole windows file no longer matches the credential.
    reader = RepairSetReader(remote.source())
    with pytest.raises(RepairDataError):
        reader.verify()


def test_sampling_detects_damaged_window(compressible, tmp_path):
    """A corrupted window record must not silently produce wrong bytes."""
    remote = Remote(tmp_path / 'remote', compressible['info'].directory)
    reader = RepairSetReader(remote.source())
    # Pick an object that has at least one restart point carrying a window.
    candidates = [
        obj for obj in reader.manifest.objects
        if obj.compressed and obj.restart_count and any(
            p.window_length > 0
            for p in reader.manifest.restarts[obj.restart_start : obj.restart_start + obj.restart_count]
        )
    ]
    assert candidates, 'the fixture must contain a restart point with a window'
    obj = candidates[0]
    point = next(
        p for p in reader.manifest.restarts[obj.restart_start : obj.restart_start + obj.restart_count]
        if p.window_length > 0
    )
    remote.overwrite(WINDOWS_NAME, point.window_offset, b'\xff')
    # The credential no longer matches the whole file, so any operation that
    # relies on it must fail rather than serve wrong bytes.
    with pytest.raises(RepairDataError):
        reader.verify()
    with pytest.raises((RepairDataError, UnrecoverableError)):
        RepairSetReader(remote.source()).recover(tmp_path / 'out')


def test_sampling_rejects_corrupted_parity_for_reconstruction(sealed, tmp_path):
    remote = _copy_remote(sealed, tmp_path)
    reader = RepairSetReader(remote.source())
    size = (remote.path / PARITY_NAME).stat().st_size
    remote.overwrite(PARITY_NAME, 0, b'\xff')
    remote.remove('pack-0')
    key = next(row[0] for row in sealed['rows'] if row[1] == 0)
    with pytest.raises(RepairDataError):
        RepairSetReader(remote.source()).sample(key, 0, 100)


def test_seal_honours_supplied_credential(sealed, tmp_path):
    out = tmp_path / 'out'
    set_id = bytes.fromhex(sealed['info'].set_id)
    first = create_repair_set(sealed['folder'], out, set_id=set_id)
    assert first.credential == sealed['info'].credential
    second = create_repair_set(
        sealed['folder'], out, set_id=set_id, credential=first.credential, overwrite=True
    )
    assert second.credential == first.credential
    with pytest.raises(RepairSealError, match='credential'):
        create_repair_set(sealed['folder'], out, set_id=set_id, credential=b'x' * len(first.credential), overwrite=True)
    with pytest.raises(RepairSealError, match='credential'):
        other = os.urandom(16)
        create_repair_set(sealed['folder'], out, set_id=other, credential=first.credential, overwrite=True)


def test_select_packs_rejects_duplicates(sealed):
    ids = list(sealed['info'].pack_ids)
    with pytest.raises(RepairSealError, match='duplicates'):
        select_packs(sealed['folder'], pack_ids=ids[:-1] + [ids[0]])


def test_many_objects_per_pack(tmp_path):
    """Packs may hold several objects; both stored-as-is and zlib-compressed."""
    folder = tmp_path / 'repo'
    container = Container(folder)
    container.init_container(clear=True, pack_size_target=10 ** 9)
    expected: dict[str, bytes] = {}
    # Pin the pack id before each write so every pack receives three objects:
    # two stored as-is and one zlib-compressed.
    for pack in range(8):
        contents = [
            bytes([pack]) * (1000 + index * 500) + b'raw-%d-%d' % (pack, index) for index in range(2)
        ]
        container._current_pack_id = pack  # noqa: SLF001 - test-only setup
        keys = container.add_objects_to_pack(contents, compress=False)
        compressed = b'compressed-%d-' % pack * 3000
        container._current_pack_id = pack  # noqa: SLF001 - test-only setup
        keys += container.add_streamed_objects_to_pack([io.BytesIO(compressed)], compress=True)
        contents.append(compressed)
        for key, content in zip(keys, contents):
            expected[key] = content
    container.close()
    info = create_repair_set(folder, tmp_path / 'repair', copy_packs=True)
    reader = RepairSetReader(DirectorySource(tmp_path / 'repair'))
    assert info.object_count == len(expected) == 24
    assert all(pack.object_count == 3 for pack in info.packs)
    assert sum(1 for obj in reader.manifest.objects if not obj.compressed) == 16
    for key, content in expected.items():
        assert reader.sample(key, 0, len(content)) == content
        assert reader.sample(key, max(0, len(content) - 10), len(content)) == content[-10:]
    out = tmp_path / 'out'
    assert reader.recover(out).objects_verified == 24
    for pack_id in info.pack_ids:
        assert (out / str(pack_id)).read_bytes() == (folder / 'packs' / str(pack_id)).read_bytes()


def test_multiple_damage_kinds_together(sealed, tmp_path):
    """Byte flips, truncation and a missing pack at different segment numbers."""
    remote = _copy_remote(sealed, tmp_path)
    remote.remove('pack-0')
    remote.overwrite('pack-1', 1 * 65536 + 3, b'\xff\xff')
    remote.overwrite('pack-2', 2 * 65536 + 7, b'\x01')
    size = (remote.path / 'pack-3').stat().st_size
    remote.truncate('pack-3', size - 100)
    report = detect_damage(remote.source())
    assert report.missing_packs == (0,)
    for pack_id in (1, 2, 3):
        assert pack_id in report.damaged
    out = tmp_path / 'out'
    result = recover(remote.source(), out)
    for pack_id in sealed['info'].pack_ids:
        assert (out / str(pack_id)).read_bytes() == (sealed['folder'] / 'packs' / str(pack_id)).read_bytes()
    assert result.reconstructed_segments > 0


def test_sampling_after_failed_recovery(sealed, tmp_path):
    """A failure on one request must not affect the next request in the process."""
    remote = _copy_remote(sealed, tmp_path)
    for pack_id in (0, 1, 2):
        remote.remove(f'pack-{pack_id}')
    reader = RepairSetReader(remote.source())
    # Detection only reports what is on the medium; it does not rebuild.
    report = reader.detect_damage()
    assert set(report.missing_packs) == {0, 1, 2}
    key = next(row[0] for row in sealed['rows'] if row[1] == 0)
    with pytest.raises(UnrecoverableError):
        reader.sample(key, 0, 100)
    # The same reader still serves requests for a different object.
    healthy = next(row for row in sealed['rows'] if row[1] == 7)
    assert reader.sample(healthy[0], 0, 64) == sealed['originals'][healthy[0]][:64]
