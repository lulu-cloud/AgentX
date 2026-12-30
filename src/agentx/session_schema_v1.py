"""Immutable Alembic 0006 layout. One bounded queue per authorized session."""

import sqlalchemy as sa
from sqlalchemy.dialects.mysql import CHAR, MEDIUMTEXT

metadata = sa.MetaData()
_digest = CHAR(64, charset="ascii", collation="ascii_bin")

sessions = sa.Table(
    "interaction_sessions",
    metadata,
    sa.Column("scope", _digest, primary_key=True),
    sa.Column("session_id", sa.BigInteger, primary_key=True),
    sa.Column("active", sa.Boolean(create_constraint=True), nullable=False),
    sa.Column("digest", _digest, nullable=False),
    sa.Column("payload", MEDIUMTEXT, nullable=False),
    # Cover keyset discovery without a separate CREATE INDEX or a wider DDL grant.
    sa.UniqueConstraint("scope", "active", "session_id", name="ix_session_active"),
    mysql_engine="InnoDB",
    mysql_charset="utf8mb4",
)
