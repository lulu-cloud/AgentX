"""DDL pinned to revision 0002. Keep this revision immutable when adding migrations."""

import sqlalchemy as sa
from sqlalchemy.dialects.mysql import MEDIUMTEXT, VARCHAR

metadata = sa.MetaData()
key = sa.String(80).with_variant(VARCHAR(80, charset="ascii", collation="ascii_bin"), "mysql")
payload = sa.Text().with_variant(MEDIUMTEXT(), "mysql")


def table(name, *columns):
    return sa.Table(
        name,
        metadata,
        sa.Column("research", sa.BigInteger, nullable=False),
        sa.Column("run", sa.BigInteger, nullable=False),
        sa.Column("payload", payload, nullable=False),
        *columns,
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )


def parent():
    return sa.ForeignKeyConstraint(
        ["research", "run"], ["evidence_batches.research", "evidence_batches.run"]
    )


batches = table(
    "evidence_batches",
    sa.Column("revision", sa.BigInteger, nullable=False),
    sa.Column("digest", sa.String(64), nullable=False),
    sa.PrimaryKeyConstraint("research", "run"),
    sa.UniqueConstraint("research", "revision"),
)
entries = table(
    "evidence_entries",
    sa.Column("evidence", key, nullable=False),
    sa.PrimaryKeyConstraint("research", "evidence"),
    parent(),
)
assessments = table(
    "evidence_assessments",
    sa.Column("evidence", key, nullable=False),
    sa.Column("hypothesis", key, nullable=False),
    sa.Column("version", sa.BigInteger, nullable=False),
    sa.PrimaryKeyConstraint("research", "evidence", "hypothesis", "version"),
    parent(),
    sa.ForeignKeyConstraint(
        ["research", "evidence"], ["evidence_entries.research", "evidence_entries.evidence"]
    ),
)
# A call intent can survive a crashed process or an aborted evidence transaction.
calls = table(
    "evidence_calls",
    sa.Column("call_id", sa.Integer, nullable=False),
    sa.Column("stage", sa.String(8), nullable=False),
    sa.PrimaryKeyConstraint("research", "run", "call_id", "stage"),
)
