"""Immutable Alembic 0005 layout. One lockable, bounded aggregate per scoped run."""

import sqlalchemy as sa
from sqlalchemy.dialects.mysql import CHAR, MEDIUMTEXT

metadata = sa.MetaData()
_digest = CHAR(64, charset="ascii", collation="ascii_bin")

runs = sa.Table(
    "runtime_runs",
    metadata,
    sa.Column("scope", _digest, primary_key=True),
    sa.Column("run_id", sa.BigInteger, primary_key=True),
    sa.Column("active", sa.Boolean(create_constraint=True), nullable=False),
    sa.Column("unsettled", sa.Boolean(create_constraint=True), nullable=False),
    sa.Column("digest", _digest, nullable=False),
    sa.Column("payload", MEDIUMTEXT, nullable=False),
    # Include the PK tail to cover keyset pagination. Uniqueness already follows
    # from the PK. Inline keys keep 0005 to one DDL under the existing grants.
    sa.UniqueConstraint("scope", "active", "run_id", name="ix_runtime_active"),
    sa.UniqueConstraint("scope", "unsettled", "run_id", name="ix_runtime_unsettled"),
    mysql_engine="InnoDB",
    mysql_charset="utf8mb4",
)
