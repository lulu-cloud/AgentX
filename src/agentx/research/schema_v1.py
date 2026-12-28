"""Immutable DDL for Alembic 0003. Both tables are append only."""

import sqlalchemy as sa
from sqlalchemy.dialects.mysql import MEDIUMTEXT

metadata = sa.MetaData()


def table(name, *columns):
    return sa.Table(
        name,
        metadata,
        sa.Column("research", sa.BigInteger, nullable=False),
        sa.Column("run", sa.BigInteger, nullable=False),
        sa.Column("payload", sa.Text().with_variant(MEDIUMTEXT(), "mysql"), nullable=False),
        *columns,
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )


# A committed snapshot is its own idempotency receipt.
versions = table(
    "research_versions",
    sa.Column("version", sa.BigInteger, nullable=False),
    sa.Column("digest", sa.String(64), nullable=False),
    sa.PrimaryKeyConstraint("research", "version"),
    sa.UniqueConstraint("research", "run"),
)
calls = table(
    "research_calls",
    sa.Column("stage", sa.String(12), nullable=False),
    sa.PrimaryKeyConstraint("research", "run", "stage"),
)
