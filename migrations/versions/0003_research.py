"""Research snapshots and independent call intents, receipts and prepared proposals."""

import sqlalchemy as sa
from alembic import context, op

from agentx.research.schema_v1 import metadata

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    metadata.create_all(op.get_bind(), checkfirst=False)


def downgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("offline downgrade cannot verify empty research tables")
    connection = op.get_bind()
    for table in metadata.sorted_tables:
        if connection.scalar(sa.select(1).select_from(table).limit(1)) is not None:
            raise RuntimeError("refusing to drop nonempty research tables")
    metadata.drop_all(connection, checkfirst=False)
