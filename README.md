# Estimation du salaire des diplômés en Data Science — Optimisation

Application **Streamlit** autonome qui estime le salaire mensuel des diplômés en Data Science à partir de leurs caractéristiques (années d'études, stages, expérience, certifications, score technique), avec résolution de l'optimisation par **descente de gradient**, **équation normale**, **Ridge (L2)** et **Lasso (L1)**.

## 📄 Poster scientifique

Un poster synthétique résume le raisonnement d'optimisation, les formules clés et les critères de choix des méthodes :

![Poster scientifique — Estimation du salaire des diplômés en Data Science](poster_raisonnement_salaires.jpg)

Le poster détaille :
- Le problème et les features d'entrée
- Les formules clés (MSE, gradient, équation normale, Ridge, Lasso)
- L'arbre de décision pour choisir la bonne méthode
- La lecture des métriques et les limites du modèle

## Ce que fait le projet

- Charge un jeu de données fictif (`donnees_diplomes.csv`, 200 diplômés) ou génère des données synthétiques.
- Entraîne un modèle linéaire $\hat y = X\beta$ sur un jeu d'entraînement (80 %) et l'évalue sur un jeu de test (20 %).
- Compare quatre méthodes d'estimation des coefficients $\beta$ :
  - Équation normale (solution exacte, sans itération)
  - Descente de gradient (pas automatique $\alpha = 1/\lambda_{\max}$ ou manuel)
  - Ridge (régularisation L2, forme fermée)
  - Lasso (régularisation L1, descente proximale ISTA, sélection de variables)
- Affiche les métriques d'évaluation : MSE, RMSE, $R^2$ sur train et test.
- Visualise avec Plotly : évolution du coût pendant la descente, comparaison des coefficients, salaire réel vs prédit.
- Onglet **« 🔍 Profils similaires (FAISS) »** : recherche les profils les plus proches via l'index FAISS de Meta AI et affiche leurs salaires réels de référence.
- Bouton **« Expliquer avec Llama 3.1 »** : génère une explication textuelle en français de la prédiction (nécessite Ollama + `llama3.1:8b`).

L'application est pensée comme une démonstration du cours d'optimisation : modélisation, fonction de coût MSE, gradient, convergence, régularisation et limites (causalité vs corrélation, surapprentissage, jeu de données réduit).

## Prérequis

- Python 3.10+
- [conda](https://docs.conda.io/) (recommandé) ou `pip`
- [Ollama](https://ollama.com/) (uniquement pour la fonctionnalité d'explication Llama 3.1 : `ollama pull llama3.1:8b`)

## Installation

### Avec conda (recommandé)

```bash
# 1. Cloner le dépôt
git clone https://github.com/khadimshiny2-beep/estimation_salaires_datascience
cd estimation_salaires_datascience

# 2. Créer et activer l'environnement
conda env create -f environment.yml
conda activate projet_datascience_salaire

# 3. Lancer l'application Streamlit
streamlit run app_salaire.py
```

L'application s'ouvre dans votre navigateur sur `http://localhost:8501`.

### Avec pip

```bash
git clone https://github.com/khadimshiny2-beep/estimation_salaires_datascience
cd estimation_salaires_datascience
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# ou : .venv\Scripts\activate   # Windows

pip install -r requirements.txt
streamlit run app_salaire.py
```

### 🧠 Fonctionnalité IA supplémentaire (FAISS + Llama 3.1)

Deux fonctionnalités ont été ajoutées via des outils Meta :

- **FAISS** (recherche de similarité vectorielle, Facebook AI Similarity Search) : dans l'onglet **« 🔍 Profils similaires (FAISS) »**, l'application retrouve les profils les plus proches dans la base de données et affiche leurs salaires réels comme référence terrain à côté de la prédiction de la régression linéaire.
- **Llama 3.1** (grand modèle de langage de Meta, via Ollama) : un bouton **« Expliquer avec Llama 3.1 »** génère une explication textuelle en français de la prédiction de salaire (nécessite Ollama et le modèle `llama3.1:8b`).

Pour les activer :

**Méthode A — Ollama en arrière-plan (recommandé, un seul terminal) :**
```bash
# 1. Installez Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. Démarrez le service en arrière-plan
sudo systemctl enable --now ollama

# 3. Téléchargez le modèle (~4,7 Go, à faire une seule fois)
ollama pull llama3.1:8b

# 4. Lancez Streamlit dans ce même terminal
conda activate projet_datascience_salaire
streamlit run app_salaire.py
```

**Méthode B — `ollama serve` en avant-plan (deux terminaux) :**
```bash
# Terminal 1 : lancez le serveur Ollama (bloquant, laissez-le tourner)
ollama serve

# Terminal 2 : téléchargez le modèle et lancez l'application
conda activate projet_datascience_salaire
ollama pull llama3.1:8b
streamlit run app_salaire.py
```

⚠️ `ollama serve` occupe le terminal : ne lancez pas `ollama pull` ni `streamlit run` dans le même terminal, sinon ils ne s'exécuteront jamais.

Vérifiez que le modèle est bien présent :
```bash
ollama list
```

Les dépendances Python `faiss-cpu` et `requests` sont déjà listées dans `requirements.txt`.

## Utilisation

Dans la barre latérale de l'application :

- choisissez les données (CSV fictif ou synthétique),
- réglez la proportion du jeu de test,
- configurez la descente de gradient (alpha manuel ou automatique, nombre d'itérations),
- réglez les lambdas de régularisation Ridge et Lasso.

Puis naviguez entre les onglets : Données, Modèle & coût, Descente de gradient, Équation normale, Régularisation, Évaluation, Méthodes.

## Structure du dépôt

| Fichier | Rôle |
| --------- | ------ |
| `app_salaire.py` | Application Streamlit (interface multi-onglets, graphiques Plotly) |
| `main.py` | Version script (exécution en console, même logique de calcul) |
| `donnees_diplomes.csv` | Jeu de données fictif (200 diplômés, 5 features + salaire) |
| `requirements.txt` | Dépendances pip (`numpy`, `pandas`, `scipy`, `plotly>=5.24`, `streamlit`, `faiss-cpu`, `requests`) |
| `environment.yml` | Environnement conda `projet_datascience_salaire` |
| `RESOLUTION_PAS_A_PAS.md` | Détail de la résolution (questions 4 à 6 du projet) |

## Licence

Projet réalisé dans le cadre du cours d'optimisation pour la Data et l'IA (Semestre 2).

---
> Ce dossier est séparé du dossier `Resolution_avec_Python/` déjà présent dans le dépôt, comme demandé. Il ne contient que ce script de démonstration pour le projet final.
