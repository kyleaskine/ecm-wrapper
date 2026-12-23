"""index ecm_attempts (created_at, composite_id), replacing ix_ecm_attempts_created_at

PERFORMANCE_PLAN.md item 4a. The public and admin dashboards list the most
recently worked composites. They used to group all ~385,000 attempts by
composite to find 50; they now read the newest attempts until they have
enough, which with composite_id in the index is an index-only scan of a few
dozen pages. The new index serves every query the old single-column one did
(its leading column is the same), so the old one is dropped.

Like f6204945eb74, every statement runs CONCURRENTLY outside a transaction,
so submissions keep working while the index builds, and with IF [NOT] EXISTS.

Revision ID: 9eff7cc1af07
Revises: f6204945eb74
Create Date: 2026-11-24 10:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '9eff7cc1af07'
down_revision = 'f6204945eb74'
branch_labels = None
depends_on = None


NEW = 'ix_ecm_attempts_created_composite'
OLD = 'ix_ecm_attempts_created_at'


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
    is_postgres = op.get_bind().dialect.name == 'postgresql'
    with op.get_context().autocommit_block():
        if is_postgres:
            _drop_if_invalid(NEW)
        op.create_index(NEW, 'ecm_attempts', ['created_at', 'composite_id'],
                        if_not_exists=True, postgresql_concurrently=True)
        op.drop_index(OLD, table_name='ecm_attempts', if_exists=True,
                      postgresql_concurrently=True)


def downgrade() -> None:
    is_postgres = op.get_bind().dialect.name == 'postgresql'
    with op.get_context().autocommit_block():
        if is_postgres:
            _drop_if_invalid(OLD)
        op.create_index(OLD, 'ecm_attempts', ['created_at'],
                        if_not_exists=True, postgresql_concurrently=True)
        op.drop_index(NEW, table_name='ecm_attempts', if_exists=True,
                      postgresql_concurrently=True)
