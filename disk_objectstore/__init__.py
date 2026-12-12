"""An implementation of an efficient object store that writes directly on disk.

It does not require a server running.
"""

import logging

from .container import CompressMode, Container, ObjectType
from .digest_upgrade import (
    DigestUpgrade,
    ReadTransaction,
    RecoveryReport,
    UpgradeError,
    UpgradeResult,
    open_read_transaction,
    upgrade_container,
    upgrade_repository,
)
from .reclaim import (
    ReclamationManager,
    ReclaimResult,
    SnapshotReadTransaction,
    open_snapshot,
)
from .repair import (
    DamageReport,
    DirectorySource,
    MemorySource,
    RepairClient,
    RepairDataError,
    RepairError,
    RepairSealError,
    RepairSetInfo,
    RepairSetReader,
    UnrecoverableError,
    create_repair_set,
    detect_damage,
    open_repair_set,
    recover,
    sample,
    seal,
    select_packs,
)

LOGGER = logging.getLogger(__name__)

__all__ = (
    'CompressMode',
    'Container',
    'DamageReport',
    'DirectorySource',
    'MemorySource',
    'RepairClient',
    'RepairDataError',
    'RepairError',
    'RepairSealError',
    'RepairSetInfo',
    'RepairSetReader',
    'UnrecoverableError',
    'create_repair_set',
    'detect_damage',
    'open_repair_set',
    'recover',
    'sample',
    'seal',
    'select_packs',
    'DigestUpgrade',
    'ObjectType',
    'ReadTransaction',
    'ReclamationManager',
    'ReclaimResult',
    'RecoveryReport',
    'SnapshotReadTransaction',
    'UpgradeError',
    'UpgradeResult',
    'open_read_transaction',
    'open_snapshot',
    'upgrade_container',
    'upgrade_repository',
)

__version__ = '1.5.0'
