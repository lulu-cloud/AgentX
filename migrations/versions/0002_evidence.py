"""Append-only Evidence receipts and hypothesis-relative judgments."""

import sqlalchemy as sa
from alembic import context, op

from agentx.evidence.schema_v1 import metadata

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    metadata.create_all(op.get_bind(), checkfirst=False)


def downgrade() -> None:
    # Only an isolated, quiescent empty database may drop these append-only tables.
    if context.is_offline_mode():
        raise RuntimeError("offline downgrade cannot verify empty evidence tables")
    connection = op.get_bind()
    for table in metadata.sorted_tables:
        if connection.scalar(sa.select(1).select_from(table).limit(1)) is not None:
            raise RuntimeError("refusing to drop nonempty evidence tables")
    metadata.drop_all(connection, checkfirst=False)
