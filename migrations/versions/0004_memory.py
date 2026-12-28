"""Isolated memory streams, request claims and metered model calls."""

import sqlalchemy as sa
from alembic import context, op

from agentx.memory_schema_v1 import metadata

revision = "0004"
down_revision = "0003"


def upgrade() -> None:
    metadata.create_all(op.get_bind(), checkfirst=False)


def downgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("offline downgrade cannot verify empty memory tables")
    connection = op.get_bind()
    for table in metadata.sorted_tables:
        if connection.scalar(sa.select(1).select_from(table).limit(1)) is not None:
            raise RuntimeError("refusing to drop nonempty memory tables")
    metadata.drop_all(connection, checkfirst=False)
