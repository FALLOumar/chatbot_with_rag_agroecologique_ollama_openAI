# 🌱 Assistant Agroécologie — POC RAG (LangChain + Chroma + OpenAI)

Prototype (Proof of Concept) d'un assistant conversationnel basé sur une architecture
**Retrieval-Augmented Generation (RAG)**, développé pour explorer les enjeux techniques
du projet *"Bridging Agroecology and AI"* : diffusion de connaissances agroécologiques
contextualisées, réponses sourcées et traçables, base documentaire structurée.

Ce POC répond **uniquement en français** dans cette première itération. Il est conçu
comme point de départ discutable — les choix, limites et pistes d'évolution (notamment
vers le wolof et le pulaar) sont documentés explicitement ci-dessous.

## 1. Architecture

```
┌──────────────┐     ┌───────────────┐     ┌────────────────┐     ┌─────────────┐
│  data/corpus │ --> │  Ingestion    │ --> │  Vectorstore    │ --> │  Retriever   │
│  (.md/.pdf/  │     │  (chunking +  │     │  Chroma (local, │     │  top-k       │
│   .docx/.txt)│     │  embeddings)  │     │  persistant)    │     │  similarité  │
└──────────────┘     └───────────────┘     └────────────────┘     └──────┬──────┘
                                                                          │
                                                                          v
                                                          ┌───────────────────────────┐
                                                          │  Prompt RAG + LLM         │
                                                          │  (contexte + citation     │
                                                          │  obligatoire des sources) │
                                                          └──────────────┬────────────┘
                                                                         v
                                                          ┌───────────────────────────┐
                                                          │  Interface Streamlit      │
                                                          │  (réponse + sources)      │
                                                          └───────────────────────────┘
```

| Étape | Fichier | Rôle |
|---|---|---|
| Ingestion | `src/ingestion.py` | Charge les documents (`.md`, `.txt`, `.pdf`, `.docx`), les découpe en chunks, calcule les embeddings, persiste l'index Chroma sur disque. |
| Génération | `src/rag_chain.py` | Construit la chaîne RAG (LCEL) : récupération des passages pertinents → prompt strict (réponse uniquement à partir du contexte, citation des sources, aveu d'ignorance si nécessaire) → LLM. |
| Interface | `src/app.py` | Chatbot Streamlit : pose une question, affiche la réponse et un panneau dépliable listant les documents sources utilisés. |
| Configuration | `src/config.py` | Tous les paramètres (modèles, taille des chunks, top-k...) centralisés et commentés. |

## 2. Pourquoi ces choix techniques

- **Chroma en local plutôt qu'un service managé** : suffisant pour un POC, aucune
  dépendance externe payante, facilite la démo en entretien. Migration vers pgvector/Qdrant
  envisageable si le corpus grossit significativement.
- **LangChain (LCEL)** plutôt que l'ancienne `ConversationalRetrievalChain` (dépréciée) :
  code plus explicite, chaque étape (retriever → formatage → prompt → LLM) est visible et
  testable séparément — important pour la traçabilité et le debug demandés dans la fiche
  de poste.
- **Prompt strict avec obligation de citer les sources et d'admettre l'absence de réponse** :
  répond directement à l'exigence "documenter les hallucinations, erreurs, ambiguïtés et
  limites du prototype" de la fiche de poste.
- **Provider hybride Ollama/OpenAI** : `LLM_PROVIDER` dans `.env` bascule entre
  `llama3.2:3b` + `nomic-embed-text` en local (gratuit, via Ollama) et `gpt-4o-mini` +
  `text-embedding-3-small` (payant). Ce choix répond directement à l'enjeu de
  "souveraineté des savoirs" et de gestion responsable des coûts/quotas d'API mentionné
  dans la fiche de poste, tout en gardant une option plus fiable pour une démonstration
  en direct.

## 3. Installation et lancement

Ce POC fonctionne avec **deux providers interchangeables**, sans changement de code —
uniquement via la variable `LLM_PROVIDER` dans `.env` :

| Provider | Coût | Fiabilité | Usage recommandé |
|---|---|---|---|
| `ollama` (défaut) | Gratuit | Variable selon le matériel | Développement, tests répétés |
| `openai` | Payant (jetons) | Élevée | Démonstration live devant un jury |

### 3.1 Installation commune

```bash
git clone <url-du-repo>
cd agroecology-rag-poc
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 3.2a Option "ollama" (local, gratuit) — recommandé pour développer

```bash
# Installer Ollama si ce n'est pas déjà fait
curl -fsSL https://ollama.com/install.sh | sh

# Télécharger les modèles (une seule fois, ~2 Go au total)
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Dans `.env`, laisser `LLM_PROVIDER=ollama` (valeur par défaut). Puis :

```bash
streamlit run src/app.py
```

> Sur une machine avec ≤ 8 Go de RAM et pas de GPU dédié, `llama3.2:3b` est le bon
> compromis. Avec plus de RAM/un GPU, `OLLAMA_LLM_MODEL=llama3.1:8b` dans `.env`
> donnera de meilleures réponses.

### 3.2b Option "openai" (payant) — recommandé pour une démo live

Dans `.env`, changer `LLM_PROVIDER=openai` et renseigner `OPENAI_API_KEY`. Puis :

```bash
streamlit run src/app.py
```

**Important** : les index vectoriels des deux providers sont stockés séparément
(`data/vectorstore/ollama/` et `data/vectorstore/openai/`) car les embeddings des deux
fournisseurs ne sont pas compatibles entre eux. Basculer de provider reconstruit
automatiquement l'index au premier lancement.

Le premier lancement construit l'index vectoriel à partir de `data/corpus/` (3 documents
de démonstration rédigés pour ce POC : compostage, associations de cultures, gestion de
l'eau). Les lancements suivants rechargent l'index persisté ; un bouton "Reconstruire
l'index" est disponible dans la barre latérale.

### Ajouter ses propres documents

Déposez des fichiers `.md`, `.txt`, `.pdf` ou `.docx` dans `data/corpus/`, puis cliquez sur
"🔄 Reconstruire l'index" dans l'interface (ou supprimez `data/vectorstore/` et relancez).

### Tests

```bash
pytest tests/ -v
```

Les tests couvrent le chargement et le découpage des documents (pas d'appel API requis).
Ils ne testent pas la qualité des réponses générées — un jeu de questions-tests dédié
serait la prochaine étape naturelle (cf. section Limites).

## 4. Exemple de session

> **Question** : Comment adapter le compostage au contexte sénégalais ?
>
> **Réponse** : Dans les zones de savane et systèmes maraîchers du littoral (Mbour,
> Ngaparou), on peut utiliser les résidus de mil et d'arachide (riches en carbone), le
> fumier de petits ruminants et les résidus de cuisine. Un compost bien conduit peut être
> prêt en 2 à 4 mois en saison chaude (Source : compostage_agroecologique.md). [...]

## 5. Limites connues (assumées, à discuter en entretien)

- **Corpus très restreint** : 3 documents synthétiques rédigés pour la démonstration, non
  issus de sources scientifiques réelles à ce stade — un vrai déploiement nécessiterait une
  collecte et une validation documentaire rigoureuse (cf. fiche de poste, section
  "Structuration de la base de connaissances").
- **Une seule langue (français)** : le wolof et le pulaar ne sont pas encore gérés. Piste
  envisagée : glossaire terminologique bilingue + traduction du contexte récupéré avant
  génération, à tester avec des locuteurs natifs pour éviter les faux-sens (cf. fiche de
  poste, section "Localisation et langues locales").
- **Pas de mémoire conversationnelle** : chaque question est traitée indépendamment. Une
  itération suivante pourrait ajouter un historique de conversation (avec reformulation de
  question autonome), en gardant la citation des sources.
- **Pas d'évaluation automatisée de la qualité des réponses** : il manque un jeu de
  questions-tests avec réponses attendues pour mesurer objectivement la fiabilité et
  détecter les hallucinations dans la durée.
- **Qualité du provider local en retrait** : `llama3.2:3b` suit moins fidèlement les
  instructions strictes (format de citation, aveu d'ignorance) qu'un modèle comme
  GPT-4o-mini. C'est un compromis assumé pour permettre un développement et des tests
  illimités sans coût, avec la possibilité de basculer sur `openai` pour une démonstration
  plus fiable. Un modèle local plus gros (`llama3.1:8b` ou mieux) réduirait cet écart, au
  prix d'exigences matérielles plus élevées.

## 6. Prochaines étapes possibles

1. Constituer un vrai corpus documentaire (publications, fiches techniques, données de
   terrain) et le nettoyer.
2. Ajouter un jeu de questions-tests avec réponses de référence pour évaluer la fiabilité.
3. Tester une version multilingue (wolof) sur un sous-ensemble de glossaire.
4. Explorer une architecture Agentic RAG (recherche itérative, décomposition de questions
   complexes) si les besoins d'usage le justifient.

---

*POC développé pour préparer un entretien avec CREATES (candidature "Assistant·e de Projet
R&D en Intelligence Artificielle" — projet "Bridging Agroecology and AI").*
