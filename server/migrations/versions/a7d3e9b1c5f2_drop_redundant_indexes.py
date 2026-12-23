"""drop eight indexes production does not need

PERFORMANCE_PLAN.md item 8, conditional drops. The usage counters were reset on
2026-12-10, after items 2-4 were deployed. By 2026-12-22 these five had no
scans:

- ix_composites_is_active: covered by ix_composites_active_status
- ix_work_assignments_composite_id: covered by
  ix_work_assignments_composite_method, which also serves the foreign-key check
  when a composite is deleted
- ix_composites_prior_t_level, ix_ecm_attempts_factor_found,
  ix_work_assignments_priority: no query filters or sorts on the column alone

These three had 8, 9 and 17 scans, and each is the leading column of a wider
index that serves the same queries:

- ix_composites_priority: ix_composites_priority_work
- ix_work_assignments_client_id: ix_work_assignments_client_status
- ix_composites_target_t_level: ix_composites_t_level_progress

Like f6204945eb74, every statement runs CONCURRENTLY outside a transaction, so
submissions keep working, and with IF [NOT] EXISTS.

Revision ID: a7d3e9b1c5f2
Revises: 9eff7cc1af07
Create Date: 2026-12-22 15:30:00.000000

"""
from typing import List, Tuple

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'a7d3e9b1c5f2'
down_revision = '9eff7cc1af07'
branch_labels = None
depends_on = None


DROPPED_INDEXES: List[Tuple[str, str, List[str]]] = [
    ('ix_composites_is_active', 'composites', ['is_active']),
    ('ix_composites_prior_t_level', 'composites', ['prior_t_level']),
    ('ix_ecm_attempts_factor_found', 'ecm_attempts', ['factor_found']),
    ('ix_work_assignments_composite_id', 'work_assignments', ['composite_id']),
    ('ix_work_assignments_priority', 'work_assignments', ['priority']),
    ('ix_composites_priority', 'composites', ['priority']),
    ('ix_work_assignments_client_id', 'work_assignments', ['client_id']),
    ('ix_composites_target_t_level', 'composites', ['target_t_level']),
]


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
    with op.get_context().autocommit_block():
        for name, table, _ in DROPPED_INDEXES:
            op.drop_index(name, table_name=table, if_exists=True,
                          postgresql_concurrently=True)


def downgrade() -> None:
    is_postgres = op.get_bind().dialect.name == 'postgresql'
    with op.get_context().autocommit_block():
        for name, table, columns in DROPPED_INDEXES:
            if is_postgres:
                _drop_if_invalid(name)
            op.create_index(name, table, columns, if_not_exists=True,
                            postgresql_concurrently=True)
