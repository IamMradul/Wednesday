"""add_superseded_by_to_memories

Revision ID: 4ab18aec0a20
Revises: 5f8198738102
Create Date: 2026-11-12 14:39:01.223206

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '4ab18aec0a20'
down_revision: Union[str, Sequence[str], None] = '5f8198738102'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        'memories',
        sa.Column('superseded_by', sa.UUID(), nullable=True)
    )
    op.create_foreign_key(
        'fk_memories_superseded_by_memories',
        'memories',
        'memories',
        ['superseded_by'],
        ['id'],
        ondelete='SET NULL'
    )
    op.create_index(
        'ix_memories_superseded_by',
        'memories',
        ['superseded_by'],
        unique=False
    )


def downgrade() -> None:
    op.drop_index('ix_memories_superseded_by', table_name='memories')
    op.drop_constraint(
        'fk_memories_superseded_by_memories',
        'memories',
        type_='foreignkey'
    )
    op.drop_column('memories', 'superseded_by')
