# 🔧 Guide de Dépannage

## Problème: ModuleNotFoundError: No module named 'langchain.text_splitter'

### Solution

Le module `langchain.text_splitter` a été déplacé vers un package séparé dans les versions récentes de LangChain.

### Étapes de résolution:

1. **Installer le package manquant:**
```bash
cd recherche_vectorise
pip install langchain-text-splitters
```

2. **Ou réinstaller toutes les dépendances:**
```bash
cd recherche_vectorise
pip install -r requirements.txt
```

3. **Vérifier l'installation:**
```bash
python -c "from langchain_text_splitters import RecursiveCharacterTextSplitter; print('OK')"
```

## Autres problèmes courants

### ModuleNotFoundError pour d'autres modules

Si vous rencontrez d'autres erreurs `ModuleNotFoundError`, installez toutes les dépendances:

```bash
cd recherche_vectorise
pip install -r requirements.txt
```

### Erreur avec Ollama

Si vous utilisez le LLM local (Ollama), assurez-vous que:
1. Ollama est installé: https://ollama.ai
2. Le modèle `llama3.2` est téléchargé:
```bash
ollama pull llama3.2
```

### Erreur avec OpenAI

Si vous utilisez OpenAI, assurez-vous que:
1. Votre clé API est définie dans `list.env`:
```env
OPENAI_API_KEY=your_key_here
```

### Vérification complète

Exécutez le script de vérification:
```bash
cd recherche_vectorise
python install.py
```

## Structure des imports corrigés

- ❌ `from langchain.text_splitter import ...`
- ✅ `from langchain_text_splitters import ...`

- ❌ `from langchain.chat_models import ...`
- ✅ `from langchain_openai import ChatOpenAI` ou `from langchain_ollama import ChatOllama`
