"""Add application sessions. Existing background runs remain independent."""

import sqlalchemy as sa
from alembic import context, op

from agentx.session_schema_v1 import sessions

revision = "0006"
down_revision = "0005"


def upgrade() -> None:
    sessions.create(op.get_bind())


def downgrade() -> None:
    # Writers must already be stopped. Even a closed session has history to retain.
    if context.is_offline_mode():
        raise RuntimeError("offline downgrade cannot verify empty session table")
    connection = op.get_bind()
    if connection.scalar(sa.select(1).select_from(sessions).limit(1)) is not None:
        raise RuntimeError("refusing to drop nonempty session table")
    sessions.drop(connection)
