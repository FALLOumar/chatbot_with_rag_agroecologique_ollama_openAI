"""
Tests de sanité pour le pipeline d'ingestion.

Ces tests ne nécessitent PAS de clé API : ils vérifient uniquement le
chargement et le découpage des documents, pas la génération d'embeddings.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.ingestion import load_documents, split_documents
from src import config


def test_load_documents_returns_all_corpus_files():
    documents = load_documents()
    expected_count = len(list(config.CORPUS_DIR.glob("*.md")))
    assert len(documents) == expected_count
    assert expected_count > 0, "Le corpus de démonstration semble vide."


def test_documents_have_source_metadata():
    documents = load_documents()
    for doc in documents:
        assert "source" in doc.metadata


def test_split_documents_produces_chunks_within_size_limit():
    documents = load_documents()
    chunks = split_documents(documents)
    assert len(chunks) >= len(documents)
    # Tolérance : le splitter peut légèrement dépasser sur des mots longs
    for chunk in chunks:
        assert len(chunk.page_content) <= config.CHUNK_SIZE + 200


if __name__ == "__main__":
    test_load_documents_returns_all_corpus_files()
    test_documents_have_source_metadata()
    test_split_documents_produces_chunks_within_size_limit()
    print("✅ Tous les tests d'ingestion sont passés.")
