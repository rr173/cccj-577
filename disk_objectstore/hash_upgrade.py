"""Compatibility alias module for :mod:`disk_objectstore.digest_upgrade`."""

from __future__ import annotations

from .digest_upgrade import (
    DigestUpgrade,
    ReadOnlyTransaction,
    ReadTransaction,
    RecoveryReport,
    SnapshotTransaction,
    UpgradeError,
    UpgradeResult,
    UpgradeWAL,
    open_read_transaction,
    upgrade_container,
    upgrade_repository,
)

__all__ = (
    'DigestUpgrade',
    'ReadOnlyTransaction',
    'ReadTransaction',
    'RecoveryReport',
    'SnapshotTransaction',
    'UpgradeError',
    'UpgradeResult',
    'UpgradeWAL',
    'open_read_transaction',
    'upgrade_container',
    'upgrade_repository',
)
