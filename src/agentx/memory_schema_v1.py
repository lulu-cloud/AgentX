"""Immutable Alembic 0004 layout. Keys are canonical digests, independent of DB collation."""

import sqlalchemy as sa
from sqlalchemy.dialects.mysql import MEDIUMTEXT

metadata = sa.MetaData()


def table(name, *columns):
    return sa.Table(
        name,
        metadata,
        sa.Column("scope", sa.String(64), nullable=False),
        sa.Column("slot", sa.String(64), nullable=False),
        sa.Column("operation", sa.String(64), nullable=False),
        sa.Column("digest", sa.String(64), nullable=False),
        sa.Column("payload", sa.Text().with_variant(MEDIUMTEXT(), "mysql"), nullable=False),
        *columns,
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )


events = table(
    "memory_events",
    sa.Column("version", sa.BigInteger, nullable=False),
    sa.PrimaryKeyConstraint("scope", "slot", "version"),
    sa.UniqueConstraint("scope", "operation"),
)
calls = table(
    "memory_calls",
    sa.Column("stage", sa.String(12), nullable=False),
    sa.PrimaryKeyConstraint("scope", "operation", "stage"),
)
