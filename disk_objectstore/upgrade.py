"""Python upgrade entry point for digest (hash-algorithm) migration.

This module is the conventional import location for the SHA-1 -> SHA-256
upgrade feature.  The implementation lives in
:mod:`disk_objectstore.digest_upgrade`; this module re-exports its public
API and provides :func:`upgrade_container` as the top-level entry point.

Typical usage::

    from disk_objectstore.upgrade import upgrade_container, ReadTransaction

    result = upgrade_container('/path/to/repository')
    old_sha1_key, new_sha256_key = next(iter(result.items()))
"""

from __future__ import annotations

from .digest_upgrade import (
    SOURCE_HASH_TYPE,
    TARGET_HASH_TYPE,
    DigestUpgrade,
    ReadTransaction,
    RecoveryReport,
    UpgradeError,
    UpgradeResult,
    UpgradeWAL,
    open_read_transaction,
    upgrade_container,
    upgrade_repository,
)

__all__ = (
    'SOURCE_HASH_TYPE',
    'TARGET_HASH_TYPE',
    'DigestUpgrade',
    'ReadTransaction',
    'RecoveryReport',
    'UpgradeError',
    'UpgradeResult',
    'UpgradeWAL',
    'open_read_transaction',
    'upgrade_container',
    'upgrade_repository',
)
