"""Initial PROTEA durable platform schema (BIEL jobs, DLQ, artifacts, governance audit, investigations).

Revision ID: 20261219_0001
Revises:
Create Date: 2026-12-19 10:00:00
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "20261219_0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "biel_jobs",
        sa.Column("job_id", sa.String(64), primary_key=True),
        sa.Column("workflow_name", sa.String(128), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("progress", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("updated_at", sa.String(64), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("artifact_id", sa.String(64), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("idempotency_key", sa.String(128), nullable=True, unique=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_retries", sa.Integer(), nullable=False, server_default="2"),
        sa.Column("lease_expires_at", sa.String(64), nullable=True),
        sa.Column("dead_letter_reason", sa.Text(), nullable=True),
    )
    op.create_table(
        "biel_dead_letter_jobs",
        sa.Column("dlq_id", sa.String(64), primary_key=True),
        sa.Column("job_id", sa.String(64), nullable=False),
        sa.Column("workflow_name", sa.String(128), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("error", sa.Text(), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("failed_at", sa.String(64), nullable=False),
    )
    op.create_table(
        "biel_artifacts",
        sa.Column("artifact_id", sa.String(64), primary_key=True),
        sa.Column("job_id", sa.String(64), nullable=True),
        sa.Column("workflow_name", sa.String(128), nullable=False),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("storage_uri", sa.String(512), nullable=False),
        sa.Column("created_at", sa.String(64), nullable=False),
    )
    op.create_table(
        "governance_state",
        sa.Column("model_id", sa.String(128), primary_key=True),
        sa.Column("maturity_level", sa.String(16), nullable=False),
        sa.Column("release_approved", sa.Boolean(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.String(64), nullable=False),
    )
    op.create_table(
        "governance_events",
        sa.Column("event_id", sa.String(64), primary_key=True),
        sa.Column("model_id", sa.String(128), nullable=False),
        sa.Column("action", sa.String(32), nullable=False),
        sa.Column("previous_level", sa.String(16), nullable=False),
        sa.Column("new_level", sa.String(16), nullable=False),
        sa.Column("approved_by", sa.String(128), nullable=False),
        sa.Column("reviewer_role", sa.String(64), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("evidence_tier", sa.String(64), nullable=False),
        sa.Column("checkpoint_sha256", sa.String(128), nullable=False),
        sa.Column("dataset_version", sa.String(64), nullable=False),
        sa.Column("benchmark_version", sa.String(64), nullable=False),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("prev_event_hash", sa.String(64), nullable=False),
        sa.Column("event_sha256", sa.String(64), nullable=False),
    )
    op.create_table(
        "scientific_investigations",
        sa.Column("investigation_id", sa.String(64), primary_key=True),
        sa.Column("research_question", sa.Text(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("created_by", sa.String(128), nullable=False),
        sa.Column("approved_simulation_by", sa.String(128), nullable=True),
        sa.Column("created_at", sa.String(64), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("scientific_investigations")
    op.drop_table("governance_events")
    op.drop_table("governance_state")
    op.drop_table("biel_artifacts")
    op.drop_table("biel_dead_letter_jobs")
    op.drop_table("biel_jobs")
