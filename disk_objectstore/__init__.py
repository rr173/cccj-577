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

LOGGER = logging.getLogger(__name__)

__all__ = (
    'CompressMode',
    'Container',
    'DigestUpgrade',
    'ObjectType',
    'ReadTransaction',
    'RecoveryReport',
    'UpgradeError',
    'UpgradeResult',
    'open_read_transaction',
    'upgrade_container',
    'upgrade_repository',
)

__version__ = '1.5.0'
