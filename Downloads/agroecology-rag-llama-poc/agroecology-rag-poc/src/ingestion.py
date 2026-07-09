"""
Pipeline d'ingestion : charge les documents du corpus, les découpe en
chunks, calcule les embeddings et construit (ou recharge) un index
vectoriel Chroma persistant sur disque.

Ce module est volontairement séparé de la logique de génération (rag_chain.py)
pour respecter le découpage "corpus -> index -> retriever -> génération"
attendu dans une architecture RAG documentée.

Compatible avec deux fournisseurs d'embeddings (cf. src/config.py) :
- Ollama (local, gratuit) : nomic-embed-text par défaut.
- OpenAI (payant) : text-embedding-3-small par défaut.
"""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from . import config

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Extensions supportées et loader associé.
# On documente explicitement ce mapping : la fiche de poste demande de
# pouvoir traiter des documents variés (PDF, Word, texte, tableaux).
LOADERS = {
    "**/*.md": TextLoader,
    "**/*.txt": TextLoader,
    "**/*.pdf": PyPDFLoader,
    "**/*.docx": UnstructuredWordDocumentLoader,
}


def get_embeddings():
    """
    Renvoie l'objet d'embeddings selon le provider configuré
    (LLM_PROVIDER dans .env : "ollama" ou "openai").
    """
    if config.LLM_PROVIDER == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL
        )
    else:  # "openai"
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=config.EMBEDDING_MODEL)


def load_documents(corpus_dir: Path = config.CORPUS_DIR) -> list:
    """Charge tous les documents supportés depuis le dossier corpus."""
    documents = []
    for glob_pattern, loader_cls in LOADERS.items():
        loader_kwargs = {"encoding": "utf-8"} if loader_cls is TextLoader else {}
        loader = DirectoryLoader(
            str(corpus_dir),
            glob=glob_pattern,
            loader_cls=loader_cls,
            loader_kwargs=loader_kwargs,
            show_progress=False,
        )
        docs = loader.load()
        if docs:
            logger.info("Chargé %d document(s) pour le motif %s", len(docs), glob_pattern)
        documents.extend(docs)

    if not documents:
        raise FileNotFoundError(
            f"Aucun document trouvé dans {corpus_dir}. "
            "Ajoutez des fichiers .md/.txt/.pdf/.docx avant de lancer l'ingestion."
        )
    return documents


def split_documents(documents: list) -> list:
    """Découpe les documents en chunks avec chevauchement."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info("Documents découpés en %d chunks (taille=%d, chevauchement=%d)",
                len(chunks), config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    return chunks


def build_vectorstore(force_rebuild: bool = False) -> Chroma:
    """
    Construit (ou recharge si déjà présent sur disque) l'index vectoriel Chroma.

    Parameters
    ----------
    force_rebuild : bool
        Si True, ignore un index existant et reconstruit depuis le corpus.
    """
    embeddings = get_embeddings()

    index_exists = config.VECTORSTORE_DIR.exists() and any(config.VECTORSTORE_DIR.iterdir())

    if index_exists and not force_rebuild:
        logger.info("Index vectoriel existant trouvé dans %s : rechargement.", config.VECTORSTORE_DIR)
        return Chroma(
            persist_directory=str(config.VECTORSTORE_DIR),
            embedding_function=embeddings,
        )

    logger.info(
        "Construction d'un nouvel index vectoriel (provider=%s, modèle=%s)...",
        config.LLM_PROVIDER, config.EMBEDDING_MODEL,
    )
    documents = load_documents()
    chunks = split_documents(documents)

    config.VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(config.VECTORSTORE_DIR),
    )
    logger.info("Index vectoriel créé et persisté dans %s", config.VECTORSTORE_DIR)
    return vectorstore


if __name__ == "__main__":
    # Permet de lancer l'ingestion en standalone : `python -m src.ingestion`
    build_vectorstore(force_rebuild=True)
