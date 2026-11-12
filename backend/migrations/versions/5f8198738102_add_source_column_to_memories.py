"""add_source_column_to_memories

Revision ID: 5f8198738102
Revises: 543393fa6fa3
Create Date: 2026-11-12 14:30:03.074607

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '5f8198738102'
down_revision: Union[str, Sequence[str], None] = '543393fa6fa3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Add source column with server default 'user_stated'
    op.add_column(
        'memories',
        sa.Column('source', sa.String(length=20), server_default='user_stated', nullable=False)
    )
    # Existing rows become 'manual'
    op.execute("UPDATE memories SET source = 'manual'")
    # Add check constraint for allowed sources
    op.create_check_constraint(
        'ck_memories_source',
        'memories',
        "source IN ('user_stated', 'inferred', 'external', 'manual')"
    )


def downgrade() -> None:
    op.drop_constraint('ck_memories_source', 'memories', type_='check')
    op.drop_column('memories', 'source')
