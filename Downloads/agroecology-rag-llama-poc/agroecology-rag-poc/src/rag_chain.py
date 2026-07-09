"""
Construction de la chaîne RAG (Retrieval-Augmented Generation) avec LangChain
(API LCEL moderne), en français, avec citation obligatoire des sources.

Compatible avec deux fournisseurs de LLM (cf. src/config.py) :
- Ollama (local, gratuit) : llama3.2:3b par défaut.
- OpenAI (payant) : gpt-4o-mini par défaut.

Principe :
1. La question de l'utilisateur est envoyée au retriever (recherche vectorielle
   Chroma) qui renvoie les k passages les plus pertinents du corpus.
2. Ces passages sont injectés comme contexte dans le prompt envoyé au LLM.
3. Le LLM doit répondre UNIQUEMENT à partir de ce contexte et indiquer,
   pour chaque affirmation, de quel document elle provient. S'il ne trouve
   pas la réponse dans le contexte, il doit le dire explicitement plutôt
   que d'halluciner — exigence centrale de la fiche de poste CREATES
   ("traçabilité", "prudence", "documenter les hallucinations").

Note sur les petits modèles locaux (ex. llama3.2:3b) : ils suivent moins
fidèlement des instructions complexes qu'un modèle comme GPT-4o-mini. Le
prompt ci-dessous reste volontairement simple et répétitif pour maximiser
les chances qu'un modèle 3B respecte le format de citation demandé.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from . import config

SYSTEM_PROMPT = """Tu es un assistant documentaire spécialisé en agroécologie, au service \
d'acteurs de terrain (agriculteurs, chercheurs, techniciens) au Sénégal.

Règles strictes, à respecter à chaque réponse :
1. Réponds UNIQUEMENT à partir du contexte fourni ci-dessous. N'utilise jamais de \
connaissances externes non présentes dans ce contexte.
2. Si le contexte ne permet pas de répondre à la question, réponds exactement : \
"Je ne trouve pas cette information dans les documents disponibles." Ne devine jamais.
3. Cite le document source de chaque affirmation importante, sous la forme exacte : \
(Source : nom_du_fichier).
4. Réponds en français, de façon claire et concise (3 à 6 phrases maximum).

Contexte :
{context}
"""

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


def get_llm():
    """
    Renvoie l'objet LLM de chat selon le provider configuré
    (LLM_PROVIDER dans .env : "ollama" ou "openai").
    """
    if config.LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.LLM_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
        )
    else:  # "openai"
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)


def _format_docs(docs) -> str:
    """Met en forme les documents récupérés avec leur source, pour le prompt."""
    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "source inconnue")
        source_name = source.split("/")[-1]
        blocks.append(f"[Document : {source_name}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def build_rag_chain(vectorstore):
    """
    Construit la chaîne RAG complète et renvoie aussi le retriever, afin de
    pouvoir exposer séparément les documents sources dans l'interface (pour
    la traçabilité demandée dans la fiche de poste).
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})
    llm = get_llm()

    rag_chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | _PROMPT
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


def ask(question: str, vectorstore) -> dict:
    """
    Fonction utilitaire simple : pose une question et renvoie la réponse
    ainsi que les documents sources utilisés (pour affichage/traçabilité).
    """
    rag_chain, retriever = build_rag_chain(vectorstore)
    source_docs = retriever.invoke(question)
    answer = rag_chain.invoke(question)
    return {"answer": answer, "source_documents": source_docs}
