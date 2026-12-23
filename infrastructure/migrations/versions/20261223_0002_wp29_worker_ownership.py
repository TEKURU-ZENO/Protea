"""WP-29: Add owner_id, tenant_id, and worker_id columns to BIEL jobs and artifacts.

Revision ID: 20261223_0002
Revises: 20261219_0001
Create Date: 2026-12-23 00:25:00
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261223_0002"
down_revision: Union[str, Sequence[str], None] = "20261219_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("biel_jobs") as batch_op:
        batch_op.add_column(sa.Column("owner_id", sa.String(128), nullable=True))
        batch_op.add_column(sa.Column("tenant_id", sa.String(128), nullable=True))
        batch_op.add_column(sa.Column("worker_id", sa.String(128), nullable=True))
    with op.batch_alter_table("biel_artifacts") as batch_op:
        batch_op.add_column(sa.Column("owner_id", sa.String(128), nullable=True))
        batch_op.add_column(sa.Column("tenant_id", sa.String(128), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("biel_artifacts") as batch_op:
        batch_op.drop_column("tenant_id")
        batch_op.drop_column("owner_id")
    with op.batch_alter_table("biel_jobs") as batch_op:
        batch_op.drop_column("worker_id")
        batch_op.drop_column("tenant_id")
        batch_op.drop_column("owner_id")
