# In-service deletion and space reclamation

The regular [`Container.delete_objects`](../api/disk_objectstore) only performs
a *soft* delete of packed objects: the row is removed from the SQLite index but
the bytes keep occupying their pack file, and a full `repack` (which needs
exclusive access to the repository) is required to return the disk space.

For a repository that has completed the
[SHA-256 digest upgrade](./advanced_usage.md), `disk-objectstore` additionally
provides an **in-service** deletion/reclamation API that works while reviewer
processes keep read transactions open. It lives in
`disk_objectstore.reclaim` and is also exposed through convenience methods on
`Container`.

## Batch deletion

```python
from disk_objectstore import Container

container = Container('/path/to/repo')
manager = container.reclamation_manager()

# Canonical SHA-256 keys *and* still-valid legacy (e.g. SHA-1) keys are accepted.
deleted = manager.delete_objects([canonical_key_1, legacy_key_2, unknown_key])
```

Properties of a batch deletion:

- if two requested keys point at the same object, it is deleted exactly once;
- keys that cannot be resolved to an existing object are ignored and never
  affect the other objects in the batch;
- the whole batch becomes visible in a single atomic SQLite transaction and
  the return value is the sorted list of *canonical* keys that were really
  deleted;
- once committed, the object is invisible to plain reads
  (`get_object_content`), existence checks (`has_object`) and any read
  transaction opened afterwards, through every key it had;
- legacy aliases of objects that were **not** deleted keep working unchanged.

The same operation is available directly on the container:

```python
container.delete_objects_batch([key1, key2])
```

## Snapshot read transactions

A normal read of an already-open file descriptor keeps working on Linux even
if the pack file is unlinked, but a transaction that reads its objects *later*
needs the bytes to still exist somewhere. The reclamation API therefore uses
**registered snapshot transactions** that materialise their listing at open
time and record the objects they pin in an on-disk state database:

```python
with container.registered_snapshot() as txn:
    keys = list(txn.list_all_objects())
    # ... the repository can be deleted/reclaimed by another process in the
    #     meantime; `txn` keeps reading every object listed here in full.
    data = txn.get_object_content(keys[0])
```

The snapshot accepts both canonical keys and the legacy aliases visible when
it was opened. Objects deleted after the snapshot opened stay readable inside
it (their bytes are preserved in dedicated *retention packs*), while a
snapshot opened after the deletion cannot see them at all.

Every content returned through a snapshot is verified against the SHA-256 key,
so a truncated or corrupt physical copy raises `InconsistentContent` rather
than returning partial bytes.

## Reclaiming disk space

```python
result = manager.reclaim_space()
print(result.bytes_freed, result.retained_objects, result.new_packs)
# or, equivalently:
container.reclaim_space()
```

A reclaim never requires the repository to be idle:

1. every object still pinned by an open snapshot is copied first into a
   retention pack (including objects already removed from the listing), so the
   snapshot keeps reading them until it closes;
2. the live catalog is rebuilt into new *generation* packs containing only the
   objects that still exist, byte-copying the exact on-disk segments (the
   compression is preserved);
3. the catalog switch is one atomic SQLite transaction — readers see either
   the old or the new generation, never a partial one;
4. the old pack files are unlinked only after the switch. On Linux their disk
   blocks are freed once no reader holds them, while an already-open handle
   keeps reading the unlinked inode.

Objects written by another process during the rebuild are detected right
before the switch and folded into the new generation, so new writes succeed
without waiting for the reclaim to finish and remain readable afterwards.

Reclamation packs use negative ids in dedicated sub-directories of the
container's `reclaim/` folder, so they can never collide with the packs a
concurrent writer creates under `packs/`.

### Why the space is actually returned

Because the big objects that are deleted in the batch are not pinned by any
snapshot (e.g. they were written after the long-lived reviewer transaction
opened), they are neither copied into a generation pack nor into a retention
pack. The only new bytes written are the small set of objects that must be
kept, so unlinking the old packs releases essentially all of the deleted
payload. Files removed from the directory but still held open by a reader do
not count as released until that reader closes.

When a snapshot closes, its retention copies become eligible for removal:

```python
manager.prune_retention()
```

## Crash safety

Each mutating batch is made durable in the order

1. new data files are written, flushed and `fsync`-ed;
2. a framed, CRC-checked WAL entry containing the full intent is appended and
   fsynced;
3. the authoritative atomic SQLite commit is performed.

On reopening, `recover()` (also invoked automatically at the start of every
operation) trusts only complete commit bases:

- a deletion whose catalog commit landed can never be resurrected;
- a batch without a complete commit basis is never partially applied — staged
  loose files are moved back and never-published pack files are discarded;
- a torn WAL tail is detected and truncated;
- orphaned pack files from a crashed reclaim are removed once no catalog row
  and no open snapshot references them;
- if the process died after the catalog switch but before the retention state
  was recorded, the retention packs are rebuilt from the snapshot manifests
  before the old packs are unlinked.

```python
manager.recover()
```
