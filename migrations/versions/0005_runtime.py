"""Run checkpoints, including reservations, receipts and human interactions."""

import sqlalchemy as sa
from alembic import context, op

from agentx.runtime_schema_v1 import runs

revision = "0005"
down_revision = "0004"


def upgrade() -> None:
    runs.create(op.get_bind())


def downgrade() -> None:
    # The operator must quiesce writers before any MySQL DDL. Even a terminal
    # run may still be awaiting a metering receipt.
    if context.is_offline_mode():
        raise RuntimeError("offline downgrade cannot verify empty runtime table")
    connection = op.get_bind()
    if connection.scalar(sa.select(1).select_from(runs).limit(1)) is not None:
        raise RuntimeError("refusing to drop nonempty runtime table")
    runs.drop(connection)
