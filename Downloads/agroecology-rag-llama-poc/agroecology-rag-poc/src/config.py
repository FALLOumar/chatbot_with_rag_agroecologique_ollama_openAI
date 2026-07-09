"""
Configuration centralisée du POC.

Toutes les valeurs modifiables (modèle, chemins, paramètres de découpage,
paramètres de recherche) sont regroupées ici pour que le comportement du
pipeline soit facile à auditer et à faire évoluer — un point explicitement
attendu dans la fiche de poste CREATES ("documenter les choix de structuration").

--------------------------------------------------------------------------
PROVIDER HYBRIDE (Ollama local / OpenAI)
--------------------------------------------------------------------------
Ce POC peut fonctionner avec deux fournisseurs de modèles, contrôlés par la
variable d'environnement LLM_PROVIDER dans .env :

- "ollama" (par défaut) : modèles open-source exécutés localement via Ollama.
  Gratuit, aucune clé API requise, mais qualité et vitesse dépendent du
  matériel local. Recommandé pour le développement/test.
- "openai" : GPT-4o-mini + embeddings OpenAI. Payant (clé API requise), mais
  plus fiable pour une démonstration en direct devant un jury.

Basculer de l'un à l'autre ne nécessite AUCUNE modification de code, juste
la variable LLM_PROVIDER dans .env.
"""

import os
from pathlib import Path

# --- Chemins -----------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT_DIR / "data" / "corpus"
_VECTORSTORE_BASE_DIR = ROOT_DIR / "data" / "vectorstore"

# --- Provider --------------------------------------------------------------
# "ollama" (local, gratuit) ou "openai" (payant, plus fiable pour une démo live)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower().strip()

# Important : chaque provider a son propre espace d'index vectoriel, car les
# embeddings Ollama et OpenAI ne sont PAS compatibles entre eux (dimensions
# et espace vectoriel différents). Mélanger les deux casserait la recherche.
VECTORSTORE_DIR = _VECTORSTORE_BASE_DIR / LLM_PROVIDER

# --- Modèles -------------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

if LLM_PROVIDER == "openai":
    LLM_MODEL = "gpt-4o-mini"
    EMBEDDING_MODEL = "text-embedding-3-small"
elif LLM_PROVIDER == "ollama":
    # Modèles choisis pour tourner sur une machine modeste (<= 8 Go RAM,
    # pas de GPU dédié). Si la machine dispose de plus de ressources,
    # "llama3.1:8b" donnera de meilleurs résultats.
    LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:3b")
    EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
else:
    raise ValueError(
        f"LLM_PROVIDER invalide : '{LLM_PROVIDER}'. Utilisez 'ollama' ou 'openai'."
    )

LLM_TEMPERATURE = 0.2  # faible température : on privilégie la fidélité aux sources

# --- Découpage des documents (chunking) ----------------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# --- Recherche documentaire ------------------------------------------------
TOP_K = 4  # nombre de passages renvoyés par la recherche vectorielle

# --- Langue ---------------------------------------------------------------
# Le POC répond uniquement en français pour l'instant (cf. fiche de poste :
# "français indispensable" ; le wolof/pulaar sera une itération ultérieure,
# cf. section "Limites connues" du README).
LANGUAGE = "français"
