# 🔍 Recherche Documentaire Vectorisée

Outil intelligent combinant structuration et chunking de documents techniques, génération d'embeddings, moteur de recherche sémantique vectoriel et IA générative (LLM), permettant des recherches rapides et contextualisées dans des corpus documentaires.

## 📋 Fonctionnalités

- **Traitement de documents** : Support de multiples formats (PDF, TXT, MD, CSV, DOC, DOCX)
- **Chunking intelligent** : Découpage optimisé des documents avec chevauchement
- **Génération d'embeddings** : Support HuggingFace et OpenAI
- **Recherche sémantique** : Moteur de recherche vectorielle (Chroma/FAISS)
- **IA générative** : Réponses contextualisées avec LLM (OpenAI ou Ollama local)
- **Interface Streamlit** : UI moderne et intuitive

## 🚀 Installation

### Prérequis

- Python 3.11 ou supérieur
- pip

### Installation des dépendances

```bash
cd recherche_vectorise
pip install -r requirements.txt
```

### Configuration

Créez un fichier `list.env` dans le répertoire parent (racine du projet) ou dans le répertoire courant :

```env
# Optionnel: Pour utiliser OpenAI
OPENAI_API_KEY=your_openai_api_key_here

# Optionnel: Pour utiliser OpenAI Embeddings
USE_OPENAI_EMBEDDINGS=false

# Optionnel: Pour utiliser un LLM local (Ollama)
USE_LOCAL_LLM=true
```

**Note** : Par défaut, le système utilise des modèles locaux (HuggingFace pour les embeddings, Ollama pour le LLM). Assurez-vous d'avoir Ollama installé et le modèle `llama3.2` disponible si vous utilisez le LLM local.

## 📖 Utilisation

### Interface Streamlit

Lancez l'application Streamlit depuis le répertoire `recherche_vectorise` :

```bash
cd recherche_vectorise
streamlit run app.py
```

L'interface vous permet de :
1. **Indexer des documents** : Téléchargez des fichiers ou spécifiez un répertoire
2. **Rechercher** : Entrez une question ou une requête
3. **Consulter les résultats** : Réponse générée + documents pertinents

### Utilisation en Python

```python
from vector_search import VectorSearchEngine

# Initialiser le moteur
engine = VectorSearchEngine(
    use_openai_embeddings=False,
    use_local_llm=True,
)

# Indexer des documents
engine.index_documents(
    file_paths=["document1.pdf", "document2.txt"],
    directory="./documents",
    texts=["Texte brut à indexer"],
)

# Rechercher
results = engine.search(
    query="Qu'est-ce que la recherche vectorielle?",
    k=5,
    generate_answer=True,
)

print(results["answer"])
for doc in results["documents"]:
    print(f"- {doc['metadata']['filename']}")
```

### Exemple d'utilisation

Exécutez le script d'exemple :

```bash
cd recherche_vectorise
python example_usage.py
```

## 🏗️ Architecture

```
recherche_vectorise/
├── vector_search/          # Package principal
│   ├── __init__.py
│   ├── config.py            # Configuration centralisée
│   ├── exceptions.py        # Exceptions personnalisées
│   ├── document_processor.py    # Traitement et chunking
│   ├── embedding_generator.py  # Génération d'embeddings
│   ├── vector_store.py     # Base de données vectorielle
│   ├── llm_integration.py   # Intégration LLM
│   └── search_engine.py     # Moteur de recherche complet
├── app.py                  # Application Streamlit
├── example_usage.py        # Exemple d'utilisation
├── tests/                  # Tests unitaires
├── data/                   # Répertoire pour les données
├── vector_db/              # Base de données vectorielle persistante
├── uploads/                # Fichiers uploadés
├── requirements.txt        # Dépendances
├── pytest.ini             # Configuration des tests
└── README.md              # Ce fichier
```

## 🧪 Tests

Exécutez les tests depuis le répertoire `recherche_vectorise` :

```bash
cd recherche_vectorise
pytest tests/ -v
```

Avec couverture :

```bash
pytest tests/ --cov=vector_search --cov-report=html
```

## 📝 Configuration

Les paramètres peuvent être modifiés dans `vector_search/config.py` :

- `CHUNK_SIZE` : Taille des chunks (défaut: 1000)
- `CHUNK_OVERLAP` : Chevauchement entre chunks (défaut: 200)
- `EMBEDDING_MODEL` : Modèle d'embedding HuggingFace
- `TOP_K_RESULTS` : Nombre de résultats par défaut
- `SIMILARITY_THRESHOLD` : Seuil de similarité minimum

## 🔧 Développement

### Formatage du code

```bash
cd recherche_vectorise
black vector_search/ app.py tests/
ruff check vector_search/ app.py tests/
mypy vector_search/ app.py
```

### Pré-commit hooks

Installez les hooks :

```bash
cd recherche_vectorise
pre-commit install
```

## 📄 Licence

Ce projet est fourni tel quel pour usage éducatif et de recherche.

## 🤝 Contribution

Les contributions sont les bienvenues ! Veuillez suivre les standards PEP8 et inclure des tests pour toute nouvelle fonctionnalité.
