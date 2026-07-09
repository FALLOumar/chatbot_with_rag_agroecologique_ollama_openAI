"""
Interface Streamlit du POC — chatbot RAG en français sur l'agroécologie.

Lancement : `streamlit run src/app.py`

Provider contrôlé par LLM_PROVIDER dans .env :
- "ollama" (par défaut) : nécessite qu'Ollama tourne en local
  (`ollama serve`, généralement lancé automatiquement à l'installation).
- "openai" : nécessite OPENAI_API_KEY dans .env.
"""

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Permet `streamlit run src/app.py` depuis la racine du projet
sys.path.append(str(Path(__file__).resolve().parent.parent))

load_dotenv()

from src import config  # noqa: E402  (après load_dotenv, pour lire LLM_PROVIDER à jour)
from src.ingestion import build_vectorstore  # noqa: E402
from src.rag_chain import build_rag_chain  # noqa: E402

st.set_page_config(page_title="Assistant Agroécologie (POC)", page_icon="🌱")
st.title("🌱 Assistant Agroécologie — POC RAG")
st.caption(
    f"Prototype de démonstration (LangChain + Chroma) — provider actuel : **{config.LLM_PROVIDER}** — "
    "répond uniquement à partir des documents indexés et cite ses sources."
)


def check_provider_ready() -> tuple[bool, str]:
    """Vérifie que le provider configuré est utilisable avant de lancer l'app."""
    if config.LLM_PROVIDER == "openai":
        import os

        if not os.getenv("OPENAI_API_KEY"):
            return False, (
                "Aucune clé OPENAI_API_KEY détectée. Ajoutez-la dans .env, "
                "ou passez en local avec LLM_PROVIDER=ollama."
            )
        return True, ""
    else:  # ollama
        import requests

        try:
            requests.get(config.OLLAMA_BASE_URL, timeout=2)
            return True, ""
        except requests.exceptions.ConnectionError:
            return False, (
                f"Impossible de joindre Ollama sur {config.OLLAMA_BASE_URL}. "
                "Lancez le service avec `ollama serve` (souvent déjà actif en arrière-plan "
                "après installation), puis vérifiez que les modèles sont bien téléchargés : "
                f"`ollama pull {config.LLM_MODEL}` et `ollama pull {config.EMBEDDING_MODEL}`."
            )


ready, error_message = check_provider_ready()
if not ready:
    st.error(error_message)
    st.stop()


@st.cache_resource(show_spinner="Chargement de l'index documentaire...")
def get_vectorstore():
    return build_vectorstore()


try:
    vectorstore = get_vectorstore()
except Exception as e:
    st.error(f"Erreur lors de la construction de l'index : {e}")
    st.stop()

rag_chain, retriever = build_rag_chain(vectorstore)

with st.sidebar:
    st.subheader("À propos de ce POC")
    st.markdown(
        f"""
- **Provider** : `{config.LLM_PROVIDER}`
- **Corpus** : `{config.CORPUS_DIR.name}/` ({len(list(config.CORPUS_DIR.glob('*')))} document(s) de démonstration)
- **Découpage** : chunks de {config.CHUNK_SIZE} caractères, chevauchement {config.CHUNK_OVERLAP}
- **Embeddings** : `{config.EMBEDDING_MODEL}`
- **LLM** : `{config.LLM_MODEL}` (température {config.LLM_TEMPERATURE})
- **Recherche** : top-{config.TOP_K} passages les plus proches (similarité cosinus)
- **Langue** : {config.LANGUAGE} uniquement pour cette itération
        """
    )
    if config.LLM_PROVIDER == "ollama":
        st.caption(
            "💡 Modèle local gratuit — qualité et vitesse dépendent de la machine. "
            "Pour une démo en direct plus fiable, basculez LLM_PROVIDER=openai dans .env."
        )
    st.info(
        "⚠️ POC de démonstration : le corpus est volontairement restreint "
        "(3 documents synthétiques). Voir README.md pour les limites connues."
    )
    if st.button("🔄 Reconstruire l'index depuis le corpus"):
        st.cache_resource.clear()
        build_vectorstore(force_rebuild=True)
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Bonjour ! Posez-moi une question sur l'agroécologie "
            "(compostage, associations de cultures, gestion de l'eau...) "
            "et je répondrai à partir des documents indexés, avec mes sources.",
        }
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if question := st.chat_input("Votre question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    st.chat_message("user").write(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents et génération de la réponse..."):
            source_docs = retriever.invoke(question)
            answer = rag_chain.invoke(question)
            st.markdown(answer)

            with st.expander("📄 Documents sources utilisés"):
                if not source_docs:
                    st.write("Aucun document pertinent trouvé.")
                for doc in source_docs:
                    source_name = doc.metadata.get("source", "inconnue").split("/")[-1]
                    st.markdown(f"**{source_name}**")
                    st.text(doc.page_content[:400] + ("..." if len(doc.page_content) > 400 else ""))

    st.session_state.messages.append({"role": "assistant", "content": answer})
