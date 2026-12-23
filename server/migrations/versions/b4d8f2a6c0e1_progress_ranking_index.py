"""index composites for the highest-progress-first lists

Replaces ix_composites_ecm_progress. The lists (/composites/top-progress and
the admin dashboard) sort by ecm_progress DESC NULLS LAST. A plain ascending
index cannot serve that order, because scanned backwards it returns NULLs
first, so every list read and sorted the whole table. The new index has the
queries' own order and leaves out the factored composites, which the lists
exclude by default.

ix_composites_ecm_progress served nothing else: /ecm-work's ecm_progress < 1.0
filter is part of the partial work indexes from f6204945eb74.

Like f6204945eb74, every statement runs CONCURRENTLY outside a transaction,
so submissions keep working while the index builds, and with IF [NOT] EXISTS.

Revision ID: b4d8f2a6c0e1
Revises: a7d3e9b1c5f2
Create Date: 2026-12-23 12:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'b4d8f2a6c0e1'
down_revision = 'a7d3e9b1c5f2'
branch_labels = None
depends_on = None


NEW = 'ix_composites_progress_ranking'
OLD = 'ix_composites_ecm_progress'


def _drop_if_invalid(name: str) -> None:
    """A failed CREATE INDEX CONCURRENTLY leaves an invalid index behind,
    which IF NOT EXISTS would then keep."""
    if op.get_context().as_sql:
        return  # alembic --sql: no database to look in
    invalid = op.get_bind().execute(sa.text(
        "SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
        "WHERE c.relname = :name AND NOT i.indisvalid "
        "AND pg_catalog.pg_table_is_visible(c.oid)"
    ), {'name': name}).first()
    if invalid:
        op.drop_index(name, postgresql_concurrently=True)


def upgrade() -> None:
    # SQLite has no NULLS LAST in an index, so the new one is PostgreSQL only
    is_postgres = op.get_bind().dialect.name == 'postgresql'
    with op.get_context().autocommit_block():
        if is_postgres:
            _drop_if_invalid(NEW)
            op.create_index(NEW, 'composites', [sa.text('ecm_progress DESC NULLS LAST')],
                            postgresql_where=sa.text('NOT is_fully_factored'),
                            if_not_exists=True, postgresql_concurrently=True)
        op.drop_index(OLD, table_name='composites', if_exists=True,
                      postgresql_concurrently=True)


def downgrade() -> None:
    is_postgres = op.get_bind().dialect.name == 'postgresql'
    with op.get_context().autocommit_block():
        if is_postgres:
            _drop_if_invalid(OLD)
        op.create_index(OLD, 'composites', ['ecm_progress'],
                        if_not_exists=True, postgresql_concurrently=True)
        op.drop_index(NEW, table_name='composites', if_exists=True,
                      postgresql_concurrently=True)
