# Repair sets for eight packs

A container can ship a copy of its pack files to an unreliable medium while the
original repository (and its SQLite index) stay on site.  This page describes
the *repair set* that makes such an off-site copy auditable, recoverable and
randomly readable.

## Creating a repair set

```python
from disk_objectstore.repair import create_repair_set

info = create_repair_set(
    '/path/to/container',   # a Container instance works too
    '/path/to/repair',      # where the repair material is written
)
print(info.pack_ids, info.set_id, info.total_repair_bytes)
print(info.credential)      # a 537-byte credential for the work order
```

The eight packs to protect can be chosen explicitly with `pack_ids=`; otherwise
the eight largest packs of the container are used.  The output directory receives
four files:

| File | Content |
| --- | --- |
| `repair-manifest.bin` | Pack list, object table, restart points and per-segment digests |
| `repair-parity.bin` | Two parity chunks per 64 KiB segment number |
| `repair-windows.bin` | The (minimal) decompression window of every restart point |
| `repair-credential.bin` | A small credential that authenticates all of the above |

The original packs and the SQLite index are opened read-only; they are never
modified.  Pass `copy_packs=True` to additionally place `pack-<id>` copies next
to the repair files, which is the layout a reader expects.

### Sealing is strict

Sealing re-reads every object of the selected packs and compares it with the
index.  It raises `RepairSealError` - and writes nothing - if

* a recomputed digest differs from the key in the index,
* a stored length differs from the index size,
* a compressed stream does not end exactly at its object boundary
  (overruns it, or stops early because the zlib checksum trailer is missing),
* two objects overlap inside a pack, or
* fewer or more than eight packs would be sealed.

In other words, corrupt data is never accepted as a pristine original.

## Protecting the remote medium

Segments are numbered from the start of each pack in units of 64 KiB; the last
segment may be shorter.  For every segment number, the eight segments are
protected by a systematic `[10, 8]` Cauchy Reed-Solomon code over GF(2^8): two
parity chunks are stored.  Consequently

* up to **two damaged or missing packs** with the same segment number can be
  rebuilt (the damaged packs may differ from one segment number to the next),
* byte flips, truncated tails and wholly missing packs are all handled the same
  way, because the reader verifies each segment against its stored digest.

For a set of eight 16 MiB objects, one per pack, the repair material (credential
included) is about 32 MiB of parity plus roughly 8 MiB of windows and a 100 KiB
manifest: comfortably below the 48 MiB budget.  A fully incompressible payload
set stays at about 40 MiB total.

## Reading through a byte-range source

The reviewer has no local copy.  Everything is obtained by asking the medium for
`(file, offset, length)`.  Implement a source with a `read(name, offset, length)`
method (and `size(name)`); `DirectorySource` and `MemorySource` are reference
implementations.

```python
from disk_objectstore.repair import DirectorySource, RepairSetReader

source = DirectorySource('/mnt/offsite')     # or your own transport
reader = RepairSetReader(source, credential=carried_credential)

# Which packs/segments are damaged or missing?
report = reader.detect_damage()
print(report.missing_packs, report.damaged)

# Fetch a half-open byte range of the *original* object.
data = reader.sample(object_key, 1_000_000, 1_032_768)

# Rebuild all eight packs, byte-for-byte identical to the sealed originals.
report = reader.recover('/scratch/recovered')
print(report.reconstructed_segments, report.objects_verified)
```

Opening a set reads only the credential and the manifest (about 100 KiB).  The
entire sampling cost - metadata, prefetch and re-reads included - is accounted
for by the source's `bytes_fetched` counter and stays far below 8 MiB for a
32 KiB range, even when the target pack and one further pack are missing.  The
cost is bounded because

* at a restart point only the object's compressed span is fetched (spacing is
  chosen by compressed bytes, not by decompressed bytes),
* the stored window is the *minimal* one that reproduces the span (often zero),
* damaged segments are rebuilt from the cheapest surviving copy, and
* spans are decompressed incrementally, so an oversized final span does not
  cause the whole tail of the pack to be fetched.

A range at the very end of an object needs only the last few compressed bytes
and is the cheapest request of all.

## Error handling

| Exception | Meaning |
| --- | --- |
| `RepairSealError` | The repository contradicts its index; nothing is sealed. |
| `RepairDataError` | Repair material is truncated, corrupted, or a record points outside its file. |
| `UnrecoverableError` | Too much is damaged to verify or rebuild the packs/range. |
| `ObjectNotFound` | The key is not part of this repair set. |
| `InvalidRange` | The requested byte range is outside the object. |

All of these derive from `RepairError`.  Failures never leave partial output in
`recover()` and never poison the process: every operation is independent, so the
next valid request in the same process succeeds.

## Format notes

All integers in the manifest are little-endian.  The manifest starts with an
80-byte header (magic `DOSREP01`, version, payload length, set identifier, sizes,
object count) followed by its own CRC-32 and a section table; each section has a
name, version, offset, length and CRC-32.  Section offsets, record offsets and
window offsets are validated against the file sizes before use, so a truncated
or tampered manifest fails with `RepairDataError` rather than reading outside a
file.  The credential binds the manifest, parity file, windows file and the
per-pack SHA-256 values with its own checksum, and is small enough (537 bytes)
to travel with a work order.
