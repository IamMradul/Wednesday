"""add_memory_vector_and_source_conversation

Revision ID: 543393fa6fa3
Revises: be21bf2ffd4b
Create Date: 2026-11-12 13:53:54.505066

"""
from typing import Sequence, Union

from alembic import op
import pgvector.sqlalchemy
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '543393fa6fa3'
down_revision: Union[str, Sequence[str], None] = 'be21bf2ffd4b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Check that the memories table is empty before adding a NOT NULL column without a default
    conn = op.get_bind()
    count = conn.execute(sa.text("SELECT count(*) FROM memories")).scalar()
    if count and count > 0:
        raise RuntimeError(
            f"Cannot add non-nullable 'embedding' column: 'memories' table contains {count} rows. "
            "Please clear or backfill embeddings before migrating."
        )

    op.add_column(
        'memories',
        sa.Column('embedding', Vector(768), nullable=False)
    )
    op.add_column(
        'memories',
        sa.Column('source_conversation_id', sa.UUID(), nullable=True)
    )
    op.create_index(
        'idx_memories_embedding_hnsw',
        'memories',
        ['embedding'],
        unique=False,
        postgresql_using='hnsw',
        postgresql_ops={'embedding': 'vector_cosine_ops'}
    )
    op.create_foreign_key(
        'fk_memories_source_conversation_id_conversations',
        'memories',
        'conversations',
        ['source_conversation_id'],
        ['id'],
        ondelete='SET NULL'
    )


def downgrade() -> None:
    op.drop_constraint(
        'fk_memories_source_conversation_id_conversations',
        'memories',
        type_='foreignkey'
    )
    op.drop_index(
        'idx_memories_embedding_hnsw',
        table_name='memories',
        postgresql_using='hnsw',
        postgresql_ops={'embedding': 'vector_cosine_ops'}
    )
    op.drop_column('memories', 'source_conversation_id')
    op.drop_column('memories', 'embedding')
