"""Compatibility alias module for :mod:`disk_objectstore.digest_upgrade`."""

from __future__ import annotations

from .digest_upgrade import (
    DigestUpgrade,
    ReadOnlyTransaction,
    ReadTransaction,
    SnapshotTransaction,
    UpgradeResult,
    upgrade_container,
    upgrade_repository,
)

__all__ = (
    'DigestUpgrade',
    'ReadOnlyTransaction',
    'ReadTransaction',
    'SnapshotTransaction',
    'UpgradeResult',
    'upgrade_container',
    'upgrade_repository',
)
