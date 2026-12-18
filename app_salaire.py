# -*- coding: utf-8 -*-
"""
Estimation du salaire des diplômés en Data Science — Optimisation (Streamlit)

Lancer l'application :
    streamlit run app_salaire.py

Dans l'environnement conda :
    conda activate projet_datascience_salaire
    streamlit run app_salaire.py

Dépendances : streamlit, plotly>=5.24, pandas, numpy, scipy.
Les données peuvent être chargées depuis donnees_diplomes.csv (200 lignes fictives)
ou générées synthétiquement si le fichier est absent.
"""
from __future__ import annotations

from pathlib import Path
import json

try:
    import PyPDF2  # optionnel, pour lire les CV au format PDF
except Exception:
    PyPDF2 = None

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import linalg as sla
import faiss
import requests

BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "donnees_diplomes.csv"

# ------------------------------------------------------------------ CONFIG PAGE
st.set_page_config(
    page_title="Salaire des diplômés — Optimisation",
    layout="wide",
    page_icon="💰",
)
st.markdown(
    '<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/'
    'bootstrap.min.css" rel="stylesheet">', unsafe_allow_html=True
)
st.markdown("""
<style>
.block-container {padding-top: 1.0rem; padding-bottom: 2rem;}
div[data-testid="stMetricValue"] {font-size: 1.25rem;}
.small {font-size: 0.85rem;}
.card {margin-bottom: 1rem;}
.interp-box {background: #1b2a38; border: 1px solid #33455a; border-radius: 6px;
  padding: 12px 16px; margin: 1rem 0; color: #e8eef5;}
.interp-box .titre {font-weight: 700; color: #7fd1ff; margin-bottom: 0.5rem;
  display: block;}
</style>
""", unsafe_allow_html=True)


def tuile(titre: str, valeur: str, style: str = "primary") -> str:
    return (
        f'<div class="card text-bg-{style} mb-2"><div class="card-body p-3">'
        f'<div class="small">{titre}</div><div class="h5 mb-0">{valeur}</div></div></div>'
    )


def fmt(x: float, decimales: int = 1, suffixe: str = "") -> str:
    return f"{x:,.{decimales}f}".replace(",", " ") + suffixe


def interpretation(titre: str, texte: str) -> None:
    """Affiche une boîte d'interprétation stylisée (texte simple, sans LaTeX inline)."""
    st.markdown(
        f'<div class="interp-box"><span class="titre">💡 {titre}</span>{texte}</div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ DONNÉES
@st.cache_data(show_spinner=False)
def charger_donnees_csv(chemin: Path) -> pd.DataFrame:
    """Charge le CSV fictif des diplômés."""
    return pd.read_csv(chemin)


@st.cache_data(show_spinner=False)
def generer_donnees(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Génère un jeu de données synthétique si le CSV est absent."""
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "id": range(1, n + 1),
        "annees_etudes": rng.uniform(3, 7, n).round(2),
        "nombre_stages": rng.randint(0, 6, n),
        "duree_experience": rng.uniform(0, 8, n).round(2),
        "nb_certifications": rng.randint(0, 5, n),
        "score_technique": rng.uniform(60, 95, n).round(2),
    })
    bruit = rng.normal(0, 180, n)
    df["salaire_mensuel"] = (
        1500
        + 220 * df["annees_etudes"]
        + 180 * df["nombre_stages"]
        + 120 * df["duree_experience"]
        + 60 * df["nb_certifications"]
        + 18 * df["score_technique"]
        + bruit
    )
    df["salaire_mensuel"] = df["salaire_mensuel"].clip(lower=1800).round(2)
    return df


@st.cache_data(show_spinner=False)
def charger_donnees(chemin_csv: Path | None, n: int = 300, seed: int = 42) -> pd.DataFrame:
    if chemin_csv is not None and chemin_csv.exists():
        return charger_donnees_csv(chemin_csv)
    return generer_donnees(n=n, seed=seed)


# ------------------------------------------------------------------ CALCULS
def ajouter_intercepteur(X: np.ndarray) -> np.ndarray:
    """Ajoute une colonne de 1 (intercept beta_0) en première position."""
    return np.column_stack([np.ones(X.shape[0]), X])


def equation_normale(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """beta* = (X^T X)^{-1} X^T y (résolu par solve pour la stabilité)."""
    XtX = X.T @ X
    beta = sla.solve(XtX, X.T @ y, assume_a="sym")
    return beta


def descente_gradient(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float | None = None,
    n_iterations: int = 20000,
    tol: float = 1e-9,
):
    """
    beta^(k+1) = beta^(k) - alpha * grad J(beta)
    grad J = (1/n) X^T (X beta - y)
    Retourne beta_final, historique_du_cout, historique_des_beta, alpha_utilise.
    """
    n, p = X.shape
    beta = np.zeros(p)
    if alpha is None:
        H = (X.T @ X) / n
        alpha = 1.0 / np.linalg.eigvalsh(H)[-1]  # 1 / lambda_max, choix sûr

    historique_j = []
    historique_beta = [beta.copy()]

    for k in range(n_iterations):
        residus = X @ beta - y
        grad = (X.T @ residus) / n
        beta_new = beta - alpha * grad

        j = float(np.mean(residus ** 2) / 2)
        historique_j.append(j)
        historique_beta.append(beta_new.copy())

        if np.linalg.norm(beta_new - beta) < tol:
            break
        beta = beta_new

    return beta, historique_j, historique_beta, alpha


def ridge_ferme(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """beta* = (X^T X + n*lambda*I)^{-1} X^T y (intercept non pénalisé)."""
    n, p = X.shape
    I = np.eye(p)
    I[0, 0] = 0.0  # pas de pénalité sur l'intercept
    XtX = X.T @ X
    beta = sla.solve(XtX + n * lam * I, X.T @ y, assume_a="sym")
    return beta


def lasso_prox_gradient(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 0.1,
    alpha: float | None = None,
    n_iterations: int = 10000,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Lasso par descente proximale (ISTA).
    Minimise (1/2n)||X beta - y||^2 + lam * ||beta||_1.
    L'intercept (beta[0]) n'est pas pénalisé.
    """
    n, p = X.shape
    beta = np.zeros(p)
    if alpha is None:
        H = (X.T @ X) / n
        alpha = 1.0 / np.linalg.eigvalsh(H)[-1]

    for _ in range(n_iterations):
        residus = X @ beta - y
        grad = (X.T @ residus) / n
        beta_temp = beta - alpha * grad

        beta_new = np.zeros_like(beta_temp)
        beta_new[0] = beta_temp[0]  # intercept non pénalisé
        seuil = alpha * lam
        beta_new[1:] = np.sign(beta_temp[1:]) * np.maximum(
            0, np.abs(beta_temp[1:]) - seuil
        )

        if np.linalg.norm(beta_new - beta) < tol:
            break
        beta = beta_new
    return beta


def metriques(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"MSE": mse, "RMSE": rmse, "R2": r2}


# ------------------------------------------------------------------ FAISS (Meta AI)
def construire_index_faiss(X: np.ndarray) -> tuple:
    """Construit un index FAISS L2 sur les features normalisées (min-max)."""
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X_norm = (X - X_min) / (X_max - X_min + 1e-9)
    index = faiss.IndexFlatL2(X_norm.shape[1])
    index.add(X_norm.astype("float32"))
    return index, X_norm, X_min, X_max


def rechercher_voisins(index: faiss.IndexFlatL2, X_min: np.ndarray, X_max: np.ndarray,
                       x_query: np.ndarray, k: int = 5) -> tuple:
    """Retourne (distances, indices) des k profils les plus proches."""
    x_query_norm = (x_query - X_min) / (X_max - X_min + 1e-9)
    D, I = index.search(x_query_norm.astype("float32"), k)
    return D, I


def expliquer_avec_llama(features: dict, salaire_predit: float) -> str:
    """Demande à Llama 3.1 (via Ollama) d'expliquer la prédiction en français."""
    prompt = f"""
Tu es un conseiller RH. Explique simplement et honnêtement pourquoi ce profil
donne ce salaire estimé. Ne invente pas de chiffres. Réponds en français, en 3-4 phrases.

Profil : {features}
Salaire estimé par régression linéaire : {salaire_predit:,.0f} €

Contraintes :
- Ne confirme pas que c'est le "vrai" salaire, c'est une estimation.
- Ne mentionne pas de chiffres exacts que je ne t'ai pas donnés.
- Reste factuel.
    """
    ok, msg = verifier_ollama()
    if not ok:
        return msg

    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.1:8b", "prompt": prompt, "stream": False},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["response"].strip()
    except Exception as e:
        return f"Erreur Ollama : {e}"


def verifier_ollama() -> tuple[bool, str]:
    """Vérifie qu'Ollama est joignable et que le modèle llama3.1:8b est disponible."""
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        r.raise_for_status()
        tags = r.json().get("models", [])
        noms = [m.get("name", "") for m in tags]
        if any("llama3.1:8b" in n for n in noms):
            return True, "Ollama et llama3.1:8b disponibles."
        return False, (
            "Modèle llama3.1:8b non trouvé. Modèles disponibles : "
            f"{noms}. Faites `ollama pull llama3.1:8b`."
        )
    except Exception as e:
        return False, f"Ollama non joignable sur localhost:11434 ({e}). Lancez `ollama serve`."


# ------------------------------------------------------------------ CV FICTIFS ET LLAMA
def generer_cvs_fictifs(n: int = 200, seed: int = 42) -> list[dict]:
    """Génère n CV fictifs avec features synthétiques et texte par template."""
    rng = np.random.RandomState(seed)
    prenoms = ["Alice", "Bob", "Clara", "David", "Eva", "Felix", "Gemma", "Hugo",
               "Iris", "Jules", "Karla", "Leo", "Mina", "Noah", "Olivia", "Pablo",
               "Quentin", "Rosa", "Sam", "Tina", "Victor", "Wanda", "Xavier", "Yael", "Zoe"]
    noms = ["Martin", "Durand", "Dubois", "Petit", "Laurent", "Moreaux", "Rousseau",
            "Simon", "Bernard", "Thomas", "Petit", "Robert", "Richard", "Durand",
            "Moreau", "Laurent", "Leroy", "Roux", "David", "Bertrand", "Morel",
            "Fournier", "Girard", "Bonnet"]
    postes = ["Data Scientist", "Data Analyst", "ML Engineer", "Data Engineer",
              "BI Analyst", "Research Scientist", "NLP Engineer"]

    cvs = []
    for i in range(n):
        nom = f"{prenoms[i % len(prenoms)]} {noms[i % len(noms)]}"
        annees_etudes = float(rng.uniform(3, 7, 1)[0].round(1))
        nombre_stages = int(rng.randint(0, 6))
        duree_experience = float(rng.uniform(0, 8, 1)[0].round(1))
        nb_certifications = int(rng.randint(0, 6))
        score_technique = float(rng.uniform(55, 95, 1)[0].round(1))

        salaire = (1500 + 220 * annees_etudes + 180 * nombre_stages +
                   120 * duree_experience + 60 * nb_certifications +
                   18 * score_technique + rng.normal(0, 150))
        salaire = max(1800, round(salaire, 2))

        poste = postes[i % len(postes)]
        texte = (
            f"{poste}, {int(annees_etudes)} années d'études, {nombre_stages} stages, "
            f"{duree_experience} ans d'expérience, {nb_certifications} certifications, "
            f"score technique {score_technique}/100."
        )

        cvs.append({
            "nom": nom,
            "texte": texte,
            "annees_etudes": annees_etudes,
            "nombre_stages": nombre_stages,
            "duree_experience": duree_experience,
            "nb_certifications": nb_certifications,
            "score_technique": score_technique,
            "salaire_mensuel": salaire,
        })
    return cvs


CVS_FICTIFS = generer_cvs_fictifs(n=200)


def extraire_features_cv_avec_llama(cv_texte: str) -> dict:
    """Demande à Llama 3.1 d'extraire 5 features numériques d'un CV. Retourne un dict."""
    prompt = f"""
Tu es un extracteur de données RH. À partir du texte de CV suivant, extrais UNIQUEMENT ces 5 informations et réponds au format JSON brut (sans markdown, sans texte autour) :

{{
  "annees_etudes": nombre (float, ex: 5.0),
  "nombre_stages": nombre (int, ex: 3),
  "duree_experience": nombre (float, ex: 4.0),
  "nb_certifications": nombre (int, ex: 2),
  "score_technique": nombre (float, 0-100, ex: 85.0)
}}

Si une information est manquante, mets null.

CV :
{cv_texte}
    """
    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.1:8b", "prompt": prompt, "stream": False},
            timeout=60,
        )
        r.raise_for_status()
        reponse = r.json()["response"].strip()
    except Exception as e:
        return {"erreur": f"Erreur Ollama : {e}"}

    # Tentative d'extraction JSON robuste
    try:
        debut = reponse.find("{")
        fin = reponse.rfind("}") + 1
        if debut != -1 and fin != -1:
            json_str = reponse[debut:fin]
        else:
            json_str = reponse
        data = json.loads(json_str)
        for k in ["annees_etudes", "nombre_stages", "duree_experience", "nb_certifications", "score_technique"]:
            if k not in data:
                data[k] = None
        return data
    except Exception as e:
        return {"erreur": f"Impossible de parser la réponse de Llama : {e}\nRéponse brute : {reponse[:300]}"}


# ------------------------------------------------------------------ MAIN
def main() -> None:
    # -------------------------------- BARRE LATÉRALE
    st.sidebar.header("⚙️ Paramètres")

    use_csv = st.sidebar.checkbox(
        "Utiliser donnees_diplomes.csv",
        value=True,
        help="Cochez pour charger le CSV fictif. Décochez pour générer des données synthétiques.",
    )
    n_gen = st.sidebar.slider(
        "Nombre de diplômés (si synthétique)",
        50, 1000, 300, 50,
        help="Nombre de lignes générées si vous ne chargez pas le CSV.",
    )
    seed = st.sidebar.number_input(
        "Graine aléatoire", 0, 9999, 42, 1,
        help="Fixe le tirage aléatoire pour reproduire les mêmes résultats.",
    )
    test_size = st.sidebar.slider(
        "Proportion jeu de test", 0.1, 0.5, 0.2, 0.05,
        help="Part des données réservée pour l'évaluation (non vue pendant l'entraînement).",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Descente de gradient")
    alpha_man = st.sidebar.checkbox(
        "Choisir alpha manuellement", value=False,
        help="Si décoché, alpha est choisi automatiquement comme 1/lambda_max pour garantir la convergence.",
    )
    alpha_val = st.sidebar.number_input(
        "Alpha (pas)", 1e-6, 1.0, 0.001, 1e-6, format="%.6f",
        disabled=not alpha_man,
        help="Taille du pas de la descente. Trop petit = lent, trop grand = divergence.",
    )
    n_iter = st.sidebar.slider(
        "Itérations max GD", 1000, 100000, 20000, 1000,
        help="Nombre maximal d'itérations de la descente de gradient.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Régularisation")
    lam_ridge = st.sidebar.slider(
        "Ridge lambda (L2)", 0.0, 10.0, 1.0, 0.1,
        help="Force de la pénalité L2. Plus grand = coefficients plus rétrécis vers 0.",
    )
    lam_lasso = st.sidebar.slider(
        "Lasso lambda (L1)", 0.0, 5.0, 0.1, 0.05,
        help="Force de la pénalité L1. Plus grand = plus de coefficients annulés exactement à 0.",
    )

    # -------------------------------- CHARGEMENT
    chemin = CSV_PATH if use_csv else None
    df = charger_donnees(chemin, n=n_gen, seed=int(seed))

    feature_cols = ["annees_etudes", "nombre_stages", "duree_experience",
                    "nb_certifications", "score_technique"]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["salaire_mensuel"].to_numpy(dtype=float)

    n = X.shape[0]
    n_test = int(n * test_size)
    indices = np.random.RandomState(seed).permutation(n)
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    X_train_b = ajouter_intercepteur(X_train)
    X_test_b = ajouter_intercepteur(X_test)

    # -------------------------------- CALCULS
    beta_ne = equation_normale(X_train_b, y_train)
    beta_gd, hist_j, hist_beta, alpha_utilise = descente_gradient(
        X_train_b, y_train,
        alpha=alpha_val if alpha_man else None,
        n_iterations=n_iter,
    )
    beta_ridge = ridge_ferme(X_train_b, y_train, lam=lam_ridge)
    beta_lasso = lasso_prox_gradient(X_train_b, y_train, lam=lam_lasso)

    modeles = {
        "Équation normale": beta_ne,
        "Descente de gradient": beta_gd,
        f"Ridge (lambda={lam_ridge})": beta_ridge,
        f"Lasso (lambda={lam_lasso})": beta_lasso,
    }

    resultats = {}
    for nom, beta in modeles.items():
        y_pred_train = X_train_b @ beta
        y_pred_test = X_test_b @ beta
        m_train = metriques(y_train, y_pred_train)
        m_test = metriques(y_test, y_pred_test)
        resultats[nom] = {
            "beta": beta,
            "train": m_train,
            "test": m_test,
            "y_pred_test": y_pred_test,
        }

    # -------------------------------- EN-TÊTE
    st.title("💰 Estimation du salaire des diplômés en Data Science")
    st.markdown(
        '<span class="badge text-bg-info">Optimisation : MSE, équation normale, '
        'descente de gradient, Ridge/Lasso</span> '
        '<span class="badge text-bg-warning">Données : '
        + ("CSV fictif (200 diplômés)" if use_csv else "Synthétique") + "</span>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"{n} diplômés · {n_test} en test · "
        f"features : {', '.join(feature_cols)}"
    )

    # -------------------------------- TABS
    T1, T2, T3, T4, T5, T6, T7, T8, T9 = st.tabs([
        "🏠 Données", "📐 Modèle & coût", "⬇️ Descente de gradient",
        "🧮 Équation normale", "🛡️ Régularisation", "📊 Évaluation", "📚 Méthodes",
        "🔍 Profils similaires (FAISS)", "📄 CV & Profils (Llama + FAISS)"
    ])

    # ================================= T1 DONNÉES
    with T1:
        st.subheader("Aperçu des données")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(tuile("Diplômés", f"{n}", "primary"), unsafe_allow_html=True)
        c2.markdown(
            tuile("Salaire moyen", fmt(df["salaire_mensuel"].mean(), 0, " €"), "secondary"),
            unsafe_allow_html=True,
        )
        c3.markdown(
            tuile("Salaire médian", fmt(df["salaire_mensuel"].median(), 0, " €"), "success"),
            unsafe_allow_html=True,
        )
        c4.markdown(
            tuile("Écart-type", fmt(df["salaire_mensuel"].std(), 0, " €"), "info"),
            unsafe_allow_html=True,
        )

        st.dataframe(df.head(10), hide_index=True, width="stretch")
        interpretation(
            "Lecture du tableau",
            "Les 10 premières lignes montrent les caractéristiques de chaque diplômé "
            "(années d'études, stages, expérience, certifications, score technique) et son salaire mensuel réel. "
            "Ce sont ces données que le modèle va tenter d'expliquer.",
        )

        # Scatter 2D : années d'études vs salaire
        fig_hist = go.Figure(data=go.Scatter(
            x=df["annees_etudes"],
            y=df["salaire_mensuel"],
            mode="markers",
            marker=dict(
                size=8,
                color=df["score_technique"],
                colorscale="Viridis",
                opacity=0.7,
                colorbar=dict(title="Score tech.")
            ),
            text=[f"ID: {i}<br>Salaire: {s}€<br>Études: {e} ans<br>Score: {sc}" for i, s, e, sc in zip(df["id"], df["salaire_mensuel"], df["annees_etudes"], df["score_technique"])],
            hoverinfo="text"
        ))
        fig_hist.update_layout(
            title="Salaire mensuel vs années d'études (2D)",
            xaxis_title="Années d'études",
            yaxis_title="Salaire (€)",
            height=400,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig_hist, width="stretch")

        interpretation(
            "Lecture du scatter 2D",
            "Chaque point est un diplômé." +
            "\n- Axe X : années d'études, Axe Y : salaire mensuel." +
            "\n- La couleur indique le score technique (plus foncé = meilleur score)." +
            "\n- Observez si les points montent quand les années d'études augmentent (corrélation positive)." +
            "\n- Les points très écartés de la tendance sont des cas particuliers à interpréter.",
        )

        st.download_button(
            "⬇️ Télécharger les données (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            "donnees_diplomes.csv", "text/csv",
        )

    # ================================= T2 MODÈLE & COÛT
    with T2:
        st.subheader("1) Modèle linéaire de prédiction")
        st.latex(
            r"\hat y_i = \beta_0 + \beta_1 x_{i1} + \beta_2 x_{i2} + \beta_3 x_{i3} + \beta_4 x_{i4} + \beta_5 x_{i5}"
        )
        st.markdown(
            "- Le salaire prédit est une combinaison linéaire des caractéristiques."
        )
        interpretation(
            "Ce que signifie chaque paramètre",
            "beta_0 : salaire de base quand toutes les caractéristiques sont nulles (salaire de base théorique)." +
            "\n- beta_1 (années d'études) : augmentation estimée du salaire pour une année d'étude en plus." +
            "\n- beta_2 (stages) : augmentation estimée pour un stage supplémentaire." +
            "\n- beta_3 (expérience) : augmentation estimée pour une année d'expérience en plus." +
            "\n- beta_4 (certifications) : augmentation estimée pour une certification supplémentaire." +
            "\n- beta_5 (score technique) : augmentation estimée pour un point de score en plus."
        )
        st.divider()

        st.subheader("2) Fonction de coût (MSE)")
        st.latex(r"J(\beta) = \frac{1}{2n} \sum_{i=1}^{n} (\hat y_i - y_i)^2 = \frac{1}{2n} \| X\beta - y \|^2")
        st.markdown(
            "Le facteur 1/2 simplifie la dérivée. Le 1/n fait la moyenne sur les observations. "
            "L'objectif est de trouver beta qui minimise ce coût."
        )
        interpretation(
            "À quoi sert ce coût",
            "Le coût mesure l'erreur moyenne du modèle. Si les prédictions sont proches des vrais salaires, le coût est faible. "
            "Notre travail d'optimisation consiste à trouver les beta qui rendent ce coût aussi petit que possible."
        )
        st.divider()

        st.subheader("3) Gradient du coût")
        st.latex(r"\nabla_\beta J(\beta) = \frac{1}{n} X^T (X\beta - y)")
        st.markdown(
            "Le gradient indique la direction de la plus forte augmentation du coût. "
            "Pour minimiser, on se déplace dans la direction opposée."
        )
        interpretation(
            "Rôle du gradient",
            "Le gradient pointe vers la direction où l'erreur augmente le plus. Pour minimiser, on va dans le sens opposé "
            "(moins d'erreur). C'est le moteur de la descente de gradient."
        )

    # ================================= T3 DESCENTE DE GRADIENT
    with T3:
        st.subheader("Descente de gradient — itération par itération")
        st.latex(r"\beta^{(k+1)} = \beta^{(k)} - \alpha \nabla J(\beta^{(k)})")
        mode_label = (
            "manuel" if alpha_man else "automatique = 1/lambda_max"
        )
        st.markdown(
            f"Alpha utilisé : **{alpha_utilise:.6f}** "
            f"({mode_label}) · "
            f"Itérations effectuées : **{len(hist_j)}**"
        )
        interpretation(
            "Explication du paramètre alpha",
            "Alpha est le pas de la descente :" +
            "\n- Trop petit : la descente est très lente, il faut beaucoup d'itérations pour s'approcher du minimum." +
            "\n- Trop grand : l'algorithme saute par-dessus le minimum, le coût peut osciller ou même diverger (exploser)." +
            f"\n- Valeur choisie ici : {alpha_utilise:.6f}. Si vous l'avez réglé manuellement, observez si le coût descend bien de façon régulière."
        )

        # Graphique évolution du coût (3D : itération, coût, plan z=0)
        fig_gd = go.Figure()
        fig_gd.add_trace(go.Scatter3d(
            x=list(range(len(hist_j))),
            y=hist_j,
            z=[0] * len(hist_j),
            mode="lines",
            name="Coût J(beta)",
            line=dict(color="#0d6efd", width=4),
        ))
        fig_gd.update_layout(
            title="Évolution du coût MSE pendant la descente (3D)",
            scene=dict(
                xaxis_title="Itération k",
                yaxis_title="Coût J(β)",
                zaxis_title="",
                zaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
            ),
            height=400,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig_gd, width="stretch")

        interpretation(
            "Interprétation du graphe",
            "Le coût doit diminuer rapidement au début puis se stabiliser (plateau)." +
            "\n- Descente régulière : alpha est bien choisi, le modèle converge." +
            "\n- Oscillations ou remontées : alpha est trop grand, réduisez-le." +
            "\n- Presque plat dès le début : alpha est peut-être trop petit, ou le modèle a déjà convergé."
        )

        st.subheader("Coefficients obtenus (Descente de gradient)")
        beta_gd_df = pd.DataFrame({
            "Paramètre": ["beta_0 (intercept)"] + feature_cols,
            "Valeur": np.round(beta_gd, 4),
        })
        st.dataframe(beta_gd_df, hide_index=True, width="stretch")

        interpretation(
            "Interprétation des coefficients GD",
            "Chaque ligne donne l'effet estimé de la caractéristique correspondante sur le salaire :" +
            "\n- beta_0 (intercept) : salaire de base quand toutes les features sont nulles." +
            "\n- beta_1 (études) : si positif, plus d'études = salaire plus élevé." +
            "\n- beta_2 (stages) : impact d'un stage supplémentaire." +
            "\n- beta_3 (expérience) : impact d'une année d'expérience." +
            "\n- beta_4 (certifications) : impact d'une certification." +
            "\n- beta_5 (score technique) : impact d'un point de score." +
            "\nSi un coefficient est proche de 0, cette caractéristique a peu d'influence sur le salaire dans ce modèle."
        )

        st.info(
            "Plus alpha est petit, plus la descente est lente mais stable. "
            "Plus alpha est grand, plus on risque l'oscillation ou la divergence."
        )

    # ================================= T4 ÉQUATION NORMALE
    with T4:
        st.subheader("Résolution analytique — Équation normale")
        st.latex(r"\nabla_\beta J(\beta) = 0 \iff X^T(X\beta - y) = 0 \iff X^T X \beta = X^T y")
        st.latex(r"\boxed{\beta^* = (X^T X)^{-1} X^T y}")
        st.markdown(
            "Solution exacte en une opération matricielle, si X transpose X est inversible. "
            "Pas besoin d'itérer, pas de choix de alpha."
        )
        interpretation(
            "Quand utiliser l'équation normale",
            "C'est la méthode idéale quand le jeu de données est de taille modeste (quelques milliers de lignes au plus) "
            "et que la matrice X transpose X est bien conditionnée (features pas trop corrélées). "
            "Elle donne la solution exacte en une seule opération."
        )

        st.subheader("Coefficients obtenus (Équation normale)")
        beta_ne_df = pd.DataFrame({
            "Paramètre": ["beta_0 (intercept)"] + feature_cols,
            "Valeur": np.round(beta_ne, 4),
        })
        st.dataframe(beta_ne_df, hide_index=True, width="stretch")
        interpretation(
            "Interprétation des coefficients EN",
            "Même lecture que pour la descente de gradient, mais ici les coefficients sont la solution exacte (optimale) du problème de moindres carrés."
        )

        # Comparaison GD vs EN
        st.subheader("Comparaison : Équation normale vs Descente de gradient")
        comp_rows = []
        for nom in ["Équation normale", "Descente de gradient"]:
            b = modeles[nom]
            comp_rows.append({
                "Méthode": nom,
                "beta_0": round(b[0], 2),
                "beta_1 (études)": round(b[1], 2),
                "beta_2 (stages)": round(b[2], 2),
                "beta_3 (exp)": round(b[3], 2),
                "beta_4 (certif)": round(b[4], 2),
                "beta_5 (score)": round(b[5], 2),
            })
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")
        interpretation(
            "Comparaison des deux méthodes",
            "Les coefficients doivent être très proches entre les deux méthodes si la descente de gradient a bien convergé." +
            "\n- Grands écarts : alpha était mal choisi (trop grand ou pas assez d'itérations)." +
            "\n- Petits écarts : la descente de gradient a bienApproché la solution exacte."
        )

    # ================================= T5 RÉGULARISATION
    with T5:
        st.subheader("Régularisation pour éviter l'overfitting")
        st.markdown(
            "Quand les features sont corrélées ou peu nombreuses, X transpose X inverse peut être instable. "
            "On ajoute une pénalité dans le coût."
        )
        interpretation(
            "Pourquoi régulariser",
            "Sans régularisation, le modèle peut devenir trop complexe et mémoriser le bruit des données d'entraînement (overfitting). "
            "Il ferait alors de très bonnes prédictions sur les données d'entraînement mais de mauvaises sur de nouvelles données."
        )

        st.divider()
        st.subheader("Ridge (régularisation L2)")
        st.latex(r"J_{\text{Ridge}}(\beta) = \frac{1}{2n} \| X\beta - y \|^2 + \frac{\lambda}{2} \| \beta \|_2^2")
        st.latex(r"\beta^* = (X^T X + n\lambda I)^{-1} X^T y")
        st.markdown(
            f"Les coefficients sont rétrécis vers 0 mais rarement annulés exactement. "
            f"Lambda (ici {lam_ridge}) contrôle la force de la pénalité."
        )
        interpretation(
            "Effet de lambda (Ridge)",
            f"Avec lambda = {lam_ridge} :" +
            "\n- lambda = 0 : pas de pénalité, on retrouve l'équation normale classique." +
            "\n- lambda petit : légère réduction des coefficients, stabilise le modèle." +
            "\n- lambda grand : coefficients fortement rétrécis, le modèle est plus stable mais peut devenir trop simple (underfitting)."
        )
        st.dataframe(
            pd.DataFrame({
                "Paramètre": ["beta_0 (intercept)"] + feature_cols,
                "Valeur Ridge": np.round(beta_ridge, 4),
            }),
            hide_index=True,
            width="stretch",
        )

        st.divider()
        st.subheader("Lasso (régularisation L1)")
        st.latex(r"J_{\text{Lasso}}(\beta) = \frac{1}{2n} \| X\beta - y \|^2 + \lambda \| \beta \|_1")
        st.markdown(
            f"Peut mettre certains coefficients exactement à 0 (sélection de variables). "
            f"Résolu ici par descente proximale (ISTA), car pas de forme fermée simple. "
            f"Lambda = {lam_lasso}."
        )
        interpretation(
            "Effet de lambda (Lasso)",
            f"Avec lambda = {lam_lasso} :" +
            "\n- lambda = 0 : pas de pénalité." +
            "\n- lambda petit : quelques coefficients peuvent être annulés." +
            "\n- lambda grand : beaucoup de coefficients passent à exactement 0, ne gardant que les features les plus importantes."
        )
        st.dataframe(
            pd.DataFrame({
                "Paramètre": ["beta_0 (intercept)"] + feature_cols,
                "Valeur Lasso": np.round(beta_lasso, 4),
            }),
            hide_index=True,
            width="stretch",
        )

        # Graphique comparaison des coefficients (3D)
        methodes = ["Équation normale", "Descente de gradient", "Ridge", "Lasso"]
        betas = [beta_ne, beta_gd, beta_ridge, beta_lasso]
        noms_params = ["beta_0"] + feature_cols

        fig_coef = go.Figure()
        for i, (nom_methode, beta_vals) in enumerate(zip(methodes, betas)):
            fig_coef.add_trace(go.Scatter3d(
                x=list(range(len(noms_params))),
                y=list(beta_vals),
                z=[i] * len(noms_params),
                mode="lines+markers",
                name=nom_methode,
                marker=dict(size=6),
                line=dict(width=3),
            ))

        fig_coef.update_layout(
            title="Comparaison des coefficients selon la méthode (3D)",
            scene=dict(
                xaxis=dict(
                    title="Paramètre",
                    ticktext=noms_params,
                    tickvals=list(range(len(noms_params))),
                ),
                yaxis_title="Valeur du coefficient",
                zaxis=dict(
                    title="Méthode",
                    ticktext=methodes,
                    tickvals=list(range(len(methodes))),
                ),
            ),
            height=450,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig_coef, width="stretch")

        interpretation(
            "Interprétation du comparatif",
            "Ce graphe permet de voir comment chaque méthode traite les coefficients :" +
            "\n- Ridge : tous les coefficients sont présents mais rétrécis (valeurs plus proches de 0 que l'équation normale)." +
            "\n- Lasso : certains coefficients peuvent être exactement à 0 (barres absentes), ce qui fait de la sélection automatique de variables." +
            "\n- Descente de gradient : doit être très proche de l'équation normale si alpha est bien choisi."
        )

    # ================================= T6 ÉVALUATION
    with T6:
        st.subheader("Évaluation sur le jeu de test (données inédites)")
        st.markdown(
            "On sépare les données : 80 % pour l'entraînement, 20 % pour le test. "
            "Le modèle est estimé sur le train, puis mesuré sur le test."
        )
        interpretation(
            "Pourquoi séparer train / test",
            "Si on évalue sur les données d'entraînement, le modèle aura l'air parfait simplement parce qu'il les a mémorisées. "
            "Le jeu de test simule des données inédites pour mesurer la vraie capacité de prédiction."
        )

        # Tableau comparatif des métriques
        lignes = []
        for nom, r in resultats.items():
            lignes.append({
                "Méthode": nom,
                "MSE train": round(r["train"]["MSE"], 2),
                "RMSE train": round(r["train"]["RMSE"], 2),
                "R² train": round(r["train"]["R2"], 4),
                "MSE test": round(r["test"]["MSE"], 2),
                "RMSE test": round(r["test"]["RMSE"], 2),
                "R² test": round(r["test"]["R2"], 4),
            })
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        interpretation(
            "Interprétation des métriques",
            "- MSE : erreur quadratique moyenne. Plus bas = mieux. Unité en €² (peu interprétable directement)." +
            "\n- RMSE : racine carrée du MSE, même unité que le salaire (€). En moyenne, le modèle se trompe de X €." +
            "\n- R² : proportion de variance expliquée. 1 = prédiction parfaite, 0 = le modèle ne vaut pas mieux que de prédire la moyenne." +
            "\n- Écart train vs test : si l'erreur est très faible sur train mais élevée sur test, il y a surapprentissage (overfitting)."
        )

        # Scatter 2D : salaire réel vs prédit (Équation normale)
        st.subheader("Salaire réel vs Salaire prédit (Équation normale)")
        y_pred_test_ne = resultats["Équation normale"]["y_pred_test"]
        fig_scatter = go.Figure()
        fig_scatter.add_trace(go.Scatter(
            x=y_test,
            y=y_pred_test_ne,
            mode="markers",
            marker=dict(size=9, color="#0d6efd", opacity=0.7),
            name="Prédictions",
        ))
        fig_scatter.add_trace(go.Scatter(
            x=[y_test.min(), y_test.max()],
            y=[y_test.min(), y_test.max()],
            mode="lines",
            line=dict(color="#dc3545", dash="dash"),
            name="Idéal (y = ŷ)",
        ))
        fig_scatter.update_layout(
            xaxis_title="Salaire réel (€)",
            yaxis_title="Salaire prédit (€)",
            height=400,
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_scatter, width="stretch")

        interpretation(
            "Interprétation du scatter 2D",
            "Chaque point est un diplômé du jeu de test :" +
            "\n- Axe X : salaire réel, Axe Y : salaire prédit." +
            "\n- Points sur la ligne rouge pointillée : prédiction parfaite." +
            "\n- Points au-dessus : le modèle surestime le salaire." +
            "\n- Points en-dessous : le modèle sous-estime le salaire." +
            "\n- Nuage étroit autour de la ligne : bon modèle." +
            "\n- Nuage très dispersé : le modèle a du mal à prédire le salaire.",
        )

        # Métriques clés
        r_test = resultats["Équation normale"]["test"]
        c1, c2, c3 = st.columns(3)
        c1.markdown(tuile("MSE test", fmt(r_test["MSE"], 0, " €²"), "primary"), unsafe_allow_html=True)
        c2.markdown(tuile("RMSE test", fmt(r_test["RMSE"], 0, " €"), "secondary"), unsafe_allow_html=True)
        c3.markdown(tuile("R² test", fmt(r_test["R2"], 4), "success"), unsafe_allow_html=True)

        interpretation(
            "Que retenir des métriques clés",
            f"Avec un RMSE de {fmt(r_test['RMSE'], 0)} €, le modèle se trompe en moyenne de ce montant sur une prédiction de salaire. " +
            f"Un R² de {fmt(r_test['R2'], 4)} signifie que {fmt(r_test['R2']*100, 1)} % de la variation des salaires est expliquée par le modèle."
        )

        st.download_button(
            "⬇️ Télécharger les prédictions (CSV)",
            pd.DataFrame({
                "salaire_reel": y_test,
                "salaire_predit_EN": y_pred_test_ne,
            }).to_csv(index=False).encode("utf-8"),
            "predictions_salaire.csv", "text/csv",
        )

    # ================================= T7 MÉTHODES
    with T7:
        st.subheader("🧮 Relations mathématiques utilisées")
        st.latex(r"\hat y = X\beta \text{ avec } X \text{ contenant une colonne de 1 pour l'intercept.}")
        st.latex(r"J(\beta) = \frac{1}{2n} \| X\beta - y \|^2")
        st.latex(r"\nabla J(\beta) = \frac{1}{n} X^T (X\beta - y)")
        st.latex(r"\beta^* = (X^T X)^{-1} X^T y \text{ (solution exacte, sans itération)}")
        st.latex(r"\beta^{(k+1)} = \beta^{(k)} - \alpha \nabla J(\beta^{(k)})")
        st.latex(r"0 < \alpha < \frac{2}{\lambda_{\max}(X^T X / n)}")
        st.latex(r"\beta^* = (X^T X + n\lambda I)^{-1} X^T y \text{ (Ridge)}")
        st.markdown(
            "- MSE, RMSE, R² sur jeu de test."
        )

        st.subheader("⚠️ Limites")
        st.markdown(
            "- Le lien expérience-salaire n'est pas forcément linéaire partout." +
            "\n- Variables manquantes : secteur, entreprise, ville, conjoncture, pouvoir de négociation." +
            "\n- Avec peu de données, l'estimation de beta est instable." +
            "\n- Ce modèle ne remplace pas une étude de rémunération réelle."
        )

        st.download_button(
            "⬇️ Télécharger le rapport des résultats (CSV)",
            pd.DataFrame([
                {"Méthode": k, **v["test"], **v["train"]}
                for k, v in resultats.items()
            ]).to_csv(index=False).encode("utf-8"),
            "resultats_modeles.csv", "text/csv",
        )

    # ================================= T8 PROFILS SIMILAIRES (FAISS)
    with T8:
        st.subheader("🔍 Trouver des profils similaires (FAISS — Meta AI)")
        st.markdown(
            "Saisissez un profil ci-dessous. L'index FAISS retrouve les profils les plus proches "
            "dans la base de données et affiche leurs salaires réels. "
            "C'est une référence terrain pour vérifier la prédiction du modèle linéaire."
        )

        # État persistant entre les clics (Streamlit rerun à chaque interaction)
        if "faiss_pred_ne" not in st.session_state:
            st.session_state.faiss_pred_ne = None
        if "faiss_feats" not in st.session_state:
            st.session_state.faiss_feats = None

        X_all = df[feature_cols].to_numpy(dtype=float)
        index, _, X_min, X_max = construire_index_faiss(X_all)

        st.markdown("### Votre profil")
        c1, c2, c3 = st.columns(3)
        with c1:
            annees_etudes = st.number_input("Années d'études", 3.0, 7.0, 5.0, 0.1)
            nombre_stages = st.number_input("Nombre de stages", 0, 10, 2, 1)
        with c2:
            duree_experience = st.number_input("Durée expérience (années)", 0.0, 10.0, 3.0, 0.1)
            nb_certifications = st.number_input("Nombre de certifications", 0, 10, 1, 1)
        with c3:
            score_technique = st.number_input("Score technique", 0.0, 100.0, 75.0, 0.1)

        k = st.slider("Nombre de profils similaires à afficher", 1, 10, 5)

        if st.button("Chercher des profils similaires", key="btn_faiss"):
            x_query = np.array([[annees_etudes, nombre_stages, duree_experience,
                                 nb_certifications, score_technique]], dtype=float)

            # Prédiction modèle linéaire (équation normale déjà calculée dans main)
            x_query_b = ajouter_intercepteur(x_query)
            pred_ne = float((x_query_b @ beta_ne).item())

            D, I = rechercher_voisins(index, X_min, X_max, x_query, k=k)
            voisins = df.iloc[I[0]].copy()
            voisins["distance"] = D[0]

            m1, m2 = st.columns(2)
            m1.metric("Prédiction régression linéaire", f"{pred_ne:,.0f} €".replace(",", " "))
            m2.metric("Salaire médian des voisins", f"{voisins['salaire_mensuel'].median():,.0f} €".replace(",", " "))

            st.dataframe(
                voisins[feature_cols + ["salaire_mensuel", "distance"]],
                hide_index=True, width="stretch"
            )
            interpretation(
                "Comment lire ce tableau",
                "Les profils listés sont les plus proches du vôtre selon les 5 caractéristiques "
                "(distance L2 après normalisation min-max). Leurs salaires réels donnent une fourchette "
                "de référence. Si la prédiction de la régression s'en écarte beaucoup, le profil est "
                "peut-être atypique ou le modèle linéaire atteint ses limites."
            )

            # Mémoriser pour le bouton Llama (persiste entre les reruns Streamlit)
            st.session_state.faiss_pred_ne = pred_ne
            st.session_state.faiss_feats = {
                "années_études": annees_etudes,
                "stages": nombre_stages,
                "expérience": duree_experience,
                "certifications": nb_certifications,
                "score_technique": score_technique,
            }

        st.divider()
        if st.button("Expliquer avec Llama 3.1", key="btn_llama_expliquer"):
            if st.session_state.faiss_pred_ne is None:
                st.warning("Veuillez d'abord chercher des profils similaires.")
            else:
                with st.spinner("Llama 3.1 réfléchit..."):
                    explication = expliquer_avec_llama(
                        st.session_state.faiss_feats,
                        st.session_state.faiss_pred_ne,
                    )
                st.info(explication)

    # ================================= T9 CV & PROFILS (LLAMA + FAISS)
    with T9:
        st.subheader("📄 CV & Profils Data Science (Llama 3.1 + FAISS)")
        st.markdown(
            "Cet onglet combine **Llama 3.1** (compréhension de texte) et **FAISS** "
            "(recherche de similarité vectorielle) pour travailler sur des CV de data scientists."
        )

        # --- Classement des profils existants ---
        st.markdown("### 🏆 Classement des profils existants (par salaire)")
        tris = sorted(CVS_FICTIFS, key=lambda c: c["salaire_mensuel"], reverse=True)
        df_cvs = pd.DataFrame(tris)
        st.dataframe(
            df_cvs[["nom", "annees_etudes", "nombre_stages", "duree_experience",
                    "nb_certifications", "score_technique", "salaire_mensuel"]],
            hide_index=True, width="stretch"
        )
        st.caption("Profils fictifs classés du plus rémunéré au moins rémunéré.")

        st.divider()

        # --- Analyse d'un CV saisi ou importé ---
        st.markdown("### 🔍 Analyser un CV et trouver des profils similaires")

        # Import de fichier CV
        fichier_cv = st.file_uploader(
            "Ou importez un fichier CV (.txt, .pdf)",
            type=["txt", "pdf"],
            key="uploader_cv",
        )
        texte_fichier = ""
        if fichier_cv is not None:
            if fichier_cv.name.lower().endswith(".pdf"):
                if PyPDF2 is None:
                    st.error(
                        "PyPDF2 n'est pas installé. Faites `pip install PyPDF2` "
                        "pour lire les fichiers PDF."
                    )
                else:
                    try:
                        reader = PyPDF2.PdfReader(fichier_cv)
                        texte_fichier = "\n".join(
                            (page.extract_text() or "") for page in reader.pages
                        )
                    except Exception as e:
                        st.error(f"Erreur lors de la lecture du PDF : {e}")
            else:
                try:
                    texte_fichier = fichier_cv.read().decode("utf-8")
                except Exception as e:
                    st.error(f"Erreur lors de la lecture du fichier : {e}")

        cv_texte = st.text_area(
            "Collez le texte d'un CV (ou décrivez le profil)",
            height=200,
            value=texte_fichier,
            placeholder="Ex: Ingénieur diplômé avec 5 ans d'études, 3 stages, 4 ans d'expérience, 2 certifications AWS et Python, score technique 85/100...",
        )

        col_cv1, col_cv2 = st.columns(2)
        with col_cv1:
            k_cv = st.slider("Nombre de profils similaires", 1, 10, 3, key="k_cv")
        with col_cv2:
            bouton_cv = st.button("Analyser le CV", key="btn_analyser_cv")

        if bouton_cv:
            if not cv_texte.strip():
                st.warning("Veuillez saisir un texte de CV.")
            else:
                ok, msg = verifier_ollama()
                if not ok:
                    st.error(msg)
                else:
                    with st.spinner("Llama 3.1 analyse le CV..."):
                        features = extraire_features_cv_avec_llama(cv_texte)
                    if "erreur" in features:
                        st.error(features["erreur"])
                    else:
                        st.success("Features extraites par Llama 3.1 :")
                        st.json(features)

                        # Matrice des CV fictifs pour FAISS
                        X_cvs = np.array([
                            [c["annees_etudes"], c["nombre_stages"], c["duree_experience"],
                             c["nb_certifications"], c["score_technique"]]
                            for c in CVS_FICTIFS
                        ], dtype=float)

                        index_cvs, _, X_min_cvs, X_max_cvs = construire_index_faiss(X_cvs)

                        x_query = np.array([[
                            features["annees_etudes"],
                            features["nombre_stages"],
                            features["duree_experience"],
                            features["nb_certifications"],
                            features["score_technique"],
                        ]], dtype=float)

                        D, I = rechercher_voisins(index_cvs, X_min_cvs, X_max_cvs, x_query, k=k_cv)
                        similaires = [CVS_FICTIFS[i] for i in I[0]]

                        st.markdown("### Profils les plus similaires dans la base fictive")
                        df_sim = pd.DataFrame(similaires)
                        df_sim["distance"] = D[0]
                        st.dataframe(
                            df_sim[["nom", "annees_etudes", "nombre_stages", "duree_experience",
                                    "nb_certifications", "score_technique", "salaire_mensuel", "distance"]],
                            hide_index=True, width="stretch"
                        )
                        interpretation(
                            "Lecture des résultats",
                            "Llama 3.1 a extrait les 5 caractéristiques numériques du CV saisi. "
                            "FAISS a ensuite trouvé les profils fictifs les plus proches dans l'espace "
                            "des features. Le salaire affiché est le salaire de référence du profil similaire."
                        )

if __name__ == "__main__":
    main()
