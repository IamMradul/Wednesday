"""add_tool_approvals_and_audit_log

Revision ID: 7c92b8d13e0f
Revises: 4ab18aec0a20
Create Date: 2026-11-12 15:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7c92b8d13e0f'
down_revision: Union[str, Sequence[str], None] = '4ab18aec0a20'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Create tool_approvals table
    op.create_table(
        'tool_approvals',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('tool_name', sa.String(length=64), nullable=False),
        sa.Column('args', sa.JSON(), nullable=False),
        sa.Column('args_hash', sa.String(length=64), nullable=False),
        sa.Column('origin', sa.String(length=32), nullable=False),
        sa.Column('status', sa.String(length=20), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('decided_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('conversation_id', sa.UUID(), nullable=True),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], name='fk_tool_approvals_conversation_id', ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_tool_approvals_status', 'tool_approvals', ['status'], unique=False)
    op.create_index('ix_tool_approvals_created_at', 'tool_approvals', ['created_at'], unique=False)
    op.create_index('ix_tool_approvals_expires_at', 'tool_approvals', ['expires_at'], unique=False)
    op.create_index('ix_tool_approvals_conversation_id', 'tool_approvals', ['conversation_id'], unique=False)

    # 2. Create audit_log table
    op.create_table(
        'audit_log',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('timestamp', sa.DateTime(timezone=True), nullable=False),
        sa.Column('tool_name', sa.String(length=64), nullable=False),
        sa.Column('origin', sa.String(length=32), nullable=False),
        sa.Column('risk_tier', sa.String(length=20), nullable=False),
        sa.Column('decision', sa.String(length=32), nullable=False),
        sa.Column('reason', sa.Text(), nullable=False),
        sa.Column('args_summary', sa.String(length=500), nullable=False),
        sa.Column('result_summary', sa.String(length=500), nullable=True),
        sa.Column('approval_id', sa.UUID(), nullable=True),
        sa.Column('conversation_id', sa.UUID(), nullable=True),
        sa.Column('error', sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(['approval_id'], ['tool_approvals.id'], name='fk_audit_log_approval_id', ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], name='fk_audit_log_conversation_id', ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_audit_log_timestamp', 'audit_log', ['timestamp'], unique=False)
    op.create_index('ix_audit_log_tool_name', 'audit_log', ['tool_name'], unique=False)
    op.create_index('ix_audit_log_decision', 'audit_log', ['decision'], unique=False)
    op.create_index('ix_audit_log_approval_id', 'audit_log', ['approval_id'], unique=False)
    op.create_index('ix_audit_log_conversation_id', 'audit_log', ['conversation_id'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_audit_log_conversation_id', table_name='audit_log')
    op.drop_index('ix_audit_log_approval_id', table_name='audit_log')
    op.drop_index('ix_audit_log_decision', table_name='audit_log')
    op.drop_index('ix_audit_log_tool_name', table_name='audit_log')
    op.drop_index('ix_audit_log_timestamp', table_name='audit_log')
    op.drop_table('audit_log')

    op.drop_index('ix_tool_approvals_conversation_id', table_name='tool_approvals')
    op.drop_index('ix_tool_approvals_expires_at', table_name='tool_approvals')
    op.drop_index('ix_tool_approvals_created_at', table_name='tool_approvals')
    op.drop_index('ix_tool_approvals_status', table_name='tool_approvals')
    op.drop_table('tool_approvals')

