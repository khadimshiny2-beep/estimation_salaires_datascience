# -*- coding: utf-8 -*-
"""
Estimation du salaire des diplômés en Data Science — Optimisation (version script)

Lancer l'application :
    python main.py

Dans l'environnement conda :
    conda activate projet_datascience_salaire
    python main.py

Dépendances : numpy, pandas, scipy.
Les données sont lues depuis donnees_diplomes.csv (200 lignes fictives)
ou générées synthétiquement si le fichier est absent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg as sla

BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "donnees_diplomes.csv"

FEATURE_COLS = ["annees_etudes", "nombre_stages", "duree_experience",
                "nb_certifications", "score_technique"]
PARAM_NAMES = ["beta_0 (intercept)"] + FEATURE_COLS


# ------------------------------------------------------------------ Données
def charger_donnees_csv(chemin: Path) -> pd.DataFrame:
    """Charge le CSV fictif des diplômés."""
    return pd.read_csv(chemin)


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


def charger_donnees(chemin_csv: Path | None, n: int = 300, seed: int = 42) -> pd.DataFrame:
    if chemin_csv is not None and chemin_csv.exists():
        return charger_donnees_csv(chemin_csv)
    return generer_donnees(n=n, seed=seed)


# ------------------------------------------------------------------ Calculs
def ajouter_intercepteur(X: np.ndarray) -> np.ndarray:
    """Ajoute une colonne de 1 (intercept beta_0) en première position."""
    return np.column_stack([np.ones(X.shape[0]), X])


def equation_normale(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """beta* = (X^T X)^{-1} X^T y (résolu par solve pour la stabilité)."""
    XtX = X.T @ X
    return sla.solve(XtX, X.T @ y, assume_a="sym")


def descente_gradient(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float | None = None,
    n_iterations: int = 20000,
    tol: float = 1e-9,
) -> tuple[np.ndarray, list[float], float]:
    """
    beta^(k+1) = beta^(k) - alpha * grad J(beta)
    grad J = (1/n) X^T (X beta - y)
    Retourne (beta_final, historique_du_cout, alpha_utilise).
    """
    n, p = X.shape
    beta = np.zeros(p)
    if alpha is None:
        H = (X.T @ X) / n
        alpha = 1.0 / np.linalg.eigvalsh(H)[-1]  # 1 / lambda_max, choix sûr

    historique = []
    for k in range(n_iterations):
        residus = X @ beta - y
        grad = (X.T @ residus) / n
        beta_new = beta - alpha * grad
        j = float(np.mean(residus ** 2) / 2)
        historique.append(j)
        if np.linalg.norm(beta_new - beta) < tol:
            break
        beta = beta_new
    return beta, historique, alpha


def ridge_ferme(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """beta* = (X^T X + n*lambda*I)^{-1} X^T y (intercept non pénalisé)."""
    n, p = X.shape
    I = np.eye(p)
    I[0, 0] = 0.0
    XtX = X.T @ X
    return sla.solve(XtX + n * lam * I, X.T @ y, assume_a="sym")


def lasso_prox_gradient(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 0.1,
    alpha: float | None = None,
    n_iterations: int = 10000,
    tol: float = 1e-8,
) -> np.ndarray:
    """Lasso par descente proximale (ISTA). L'intercept n'est pas pénalisé."""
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


def metriques(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return mse, rmse, r2


def fmt(x: float, decimales: int = 1, suffixe: str = "") -> str:
    return f"{x:,.{decimales}f}".replace(",", " ") + suffixe


# ------------------------------------------------------------------ Affichage
def afficher_coefficients(titre: str, beta: np.ndarray) -> None:
    print(f"\n{titre}")
    print("-" * 50)
    for i, nom in enumerate(PARAM_NAMES):
        print(f"  {nom:<22} = {beta[i]:>10.4f}")


def afficher_comparaison_beta(beta_a: np.ndarray, beta_b: np.ndarray,
                              nom_a: str, nom_b: str) -> None:
    print(f"\nComparaison {nom_a} vs {nom_b}")
    print("-" * 70)
    print(f"  {'Parametre':<22} | {nom_a:>12} | {nom_b:>12} | {'Ecart':>10}")
    print("-" * 70)
    for i, nom in enumerate(PARAM_NAMES):
        ecart = abs(beta_a[i] - beta_b[i])
        print(f"  {nom:<22} | {beta_a[i]:>12.4f} | {beta_b[i]:>12.4f} | {ecart:>10.6f}")


# ------------------------------------------------------------------ Main
def main() -> None:
    print("=" * 70)
    print("ESTIMATION DU SALAIRE DES DIPLÔMÉS EN DATA SCIENCE")
    print("=" * 70)

    # --- PARAMÈTRES (valeurs par défaut, comme dans app_salaire.py)
    use_csv = True
    n_gen = 300
    seed = 42
    test_size = 0.2

    alpha_man = False
    alpha_val = 0.001
    n_iter = 20000

    lam_ridge = 1.0
    lam_lasso = 0.1

    print("\nParamètres :")
    print(f"  Fichier CSV        : {'Oui' if use_csv else 'Non (synthétique)'}")
    print(f"  Nombre de diplômés : {n_gen}")
    print(f"  Graine aléatoire   : {seed}")
    print(f"  Taille jeu test    : {test_size * 100:.0f} %")
    print(f"  Alpha (pas GD)     : {'manuel ' + fmt(alpha_val, 6) if alpha_man else 'auto (1/lambda_max)'}")
    print(f"  Itérations max GD  : {n_iter}")
    print(f"  Ridge lambda       : {lam_ridge}")
    print(f"  Lasso lambda       : {lam_lasso}")

    # --- CHARGEMENT
    chemin = CSV_PATH if use_csv else None
    df = charger_donnees(chemin, n=n_gen, seed=seed)

    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df["salaire_mensuel"].to_numpy(dtype=float)
    n = X.shape[0]

    # Découpage train / test (80 / 20)
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n)
    n_test = int(n * test_size)
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    X_train_b = ajouter_intercepteur(X_train)
    X_test_b = ajouter_intercepteur(X_test)

    print(f"\nJeu d'entraînement : {len(y_train)} observations")
    print(f"Jeu de test      : {len(y_test)} observations")

    # --- CALCULS
    beta_ne = equation_normale(X_train_b, y_train)
    beta_gd, hist_j, alpha_utilise = descente_gradient(
        X_train_b, y_train,
        alpha=alpha_val if alpha_man else None,
        n_iterations=n_iter,
    )
    beta_ridge = ridge_ferme(X_train_b, y_train, lam=lam_ridge)
    beta_lasso = lasso_prox_gradient(X_train_b, y_train, lam=lam_lasso)

    modeles = {
        "Équation normale": beta_ne,
        "Descente de gradient": beta_gd,
        f"Ridge (λ={lam_ridge})": beta_ridge,
        f"Lasso (λ={lam_lasso})": beta_lasso,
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

    # --- EN-TÊTE
    print(f"\n{'=' * 70}")
    print(f"Données : {'CSV fictif (200 diplômés)' if use_csv else 'Synthétique'}")
    print(f"{n} diplômés · {n_test} en test · features : {', '.join(FEATURE_COLS)}")
    print(f"{'=' * 70}")

    # --- Q4 : ÉQUATION NORMALE vs DESCENTE DE GRADIENT
    print(f"\n{'=' * 70}")
    print("QUESTION 4 : Résoudre l'équation normale et comparer")
    print(f"{'=' * 70}")
    print(f"Pas alpha utilisé (auto = 1/lambda_max) : {alpha_utilise:.6f}")
    print(f"Itérations effectuées : {len(hist_j)}")

    afficher_coefficients("Coefficients - Équation normale", beta_ne)
    afficher_coefficients("Coefficients - Descente de gradient", beta_gd)
    afficher_comparaison_beta(beta_ne, beta_gd, "Eq. normale", "Descente GD")

    y_pred_train_ne = X_train_b @ beta_ne
    y_pred_train_gd = X_train_b @ beta_gd
    mse_ne = float(np.mean((y_train - y_pred_train_ne) ** 2) / 2)
    mse_gd = float(np.mean((y_train - y_pred_train_gd) ** 2) / 2)
    print(f"\nCoût MSE/2 sur l'entraînement - Équation normale : {mse_ne:.2f}")
    print(f"Coût MSE/2 sur l'entraînement - Descente de gradient : {mse_gd:.2f}")

    print("\nInterprétation Q4 :")
    print("  - L'équation normale donne la solution exacte en une opération matricielle.")
    print("  - La descente de gradient s'en approche par succès de pas.")
    print("  - Si alpha est bien choisi et le nombre d'itérations suffisant, les deux")
    print("    méthodes donnent (quasi) les mêmes coefficients.")
    print("  - Un écart significatif signale un alpha trop grand ou trop peu d'itérations.")

    # --- Q5 : RÉGULARISATION
    print(f"\n{'=' * 70}")
    print("QUESTION 5 : Régularisation L1 (Lasso) et L2 (Ridge) - effet de lambda")
    print(f"{'=' * 70}")

    lambdas = [0.0, 0.1, 1.0, 10.0, 100.0]
    print(f"\n  {'Lambda':>8} | {'Méthode':<8} | " +
          " | ".join(f"{c:>10}" for c in PARAM_NAMES))
    print("  " + "-" * 85)

    resultats_ridge = []
    resultats_lasso = []
    for lam in lambdas:
        b_ridge = ridge_ferme(X_train_b, y_train, lam)
        b_lasso = lasso_prox_gradient(X_train_b, y_train, lam)
        resultats_ridge.append((lam, b_ridge))
        resultats_lasso.append((lam, b_lasso))

        ligne_ridge = (f"  {lam:>8.1f} | {'Ridge':<8} | " +
                       " | ".join(f"{v:>10.2f}" for v in b_ridge))
        ligne_lasso = (f"  {lam:>8.1f} | {'Lasso':<8} | " +
                       " | ".join(f"{v:>10.2f}" for v in b_lasso))
        print(ligne_ridge)
        print(ligne_lasso)

    print("\nInterprétation de l'effet de lambda :")
    print("  Ridge (L2) : quand lambda augmente, TOUS les coefficients se rétrécissent")
    print("    progressivement vers 0, mais rarement exactement à 0 (shrinkage continu).")
    print("  Lasso (L1) : quand lambda augmente, certains deviennent EXACTEMENT nuls")
    print("    (sélection automatique de variables).")

    coeffs_nuls = [PARAM_NAMES[i] for i, v in enumerate(resultats_lasso[-1][1])
                   if abs(v) < 1e-6]
    if coeffs_nuls:
        print(f"  - Avec lambda = 100, Lasso annule exactement : {', '.join(coeffs_nuls)}")
    else:
        print("  - Avec lambda = 100, aucun coefficient n'est exactement nul "
              "(lambda pas assez grand ou données peu éparses).")

    print("\n  Choix de lambda :")
    print("    - lambda trop petit : peu de régularisation, risque d'overfitting.")
    print("    - lambda trop grand : modèle trop simple (underfitting).")
    print("    - Chercher un compromis (souvent par validation croisée).")

    # --- Q6 : ÉVALUATION
    print(f"\n{'=' * 70}")
    print("QUESTION 6 : Évaluation sur le jeu de test et discussion des limites")
    print(f"{'=' * 70}")

    modeles_eval = {
        "Équation normale": beta_ne,
        "Descente de gradient": beta_gd,
        f"Ridge (λ={lam_ridge})": resultats_ridge[2][1],
        f"Lasso (λ={lam_lasso})": resultats_lasso[2][1],
    }

    print(f"\n  {'Modèle':<26} | {'MSE train':>10} | {'RMSE train':>10} | {'R² train':>8} | "
          f"{'MSE test':>10} | {'RMSE test':>10} | {'R² test':>8}")
    print("  " + "-" * 95)

    resultats_eval = {}
    for nom, beta in modeles_eval.items():
        y_pred_train = X_train_b @ beta
        y_pred_test = X_test_b @ beta
        mse_tr, rmse_tr, r2_tr = metriques(y_train, y_pred_train)
        mse_te, rmse_te, r2_te = metriques(y_test, y_pred_test)
        resultats_eval[nom] = {"train": (mse_tr, rmse_tr, r2_tr),
                               "test": (mse_te, rmse_te, r2_te)}
        print(f"  {nom:<26} | {mse_tr:>10.2f} | {rmse_tr:>10.2f} | {r2_tr:>8.4f} | "
              f"{mse_te:>10.2f} | {rmse_te:>10.2f} | {r2_te:>8.4f}")

    print("\nInterprétation des métriques :")
    print("  - MSE : erreur quadratique moyenne. Plus bas = mieux. Unité : €².")
    print("  - RMSE : racine carrée du MSE, même unité que le salaire (€).")
    print("  - R² : proportion de variance expliquée. 1 = parfait, 0 = prédire la moyenne.")

    meilleur = max(resultats_eval.items(), key=lambda kv: kv[1]["test"][2])
    print(f"\n  Meilleur modèle sur le test (R² le plus élevé) : {meilleur[0]} "
          f"(R² = {meilleur[1]['test'][2]:.4f})")

    print("\nDiscussion des limites :")
    print("  1. Causalité vs corrélation : le modèle relie des features au salaire,")
    print("     mais n'établit pas de lien de cause à effet.")
    print("  2. Variables manquantes : secteur, entreprise, ville, pouvoir de négociation,")
    print("     conjoncture économique.")
    print("  3. Non-linéarité : le lien expérience-salaire n'est pas linéaire partout.")
    print("  4. Jeu de données réduit : avec 200 diplômés, l'estimation de beta est instable.")
    print("  5. Surapprentissage : si MSE train << MSE test, le modèle a mémorisé le bruit.")
    print("     La régularisation (Ridge/Lasso) réduit la variance au prix d'un léger biais.")

    print(f"\n{'=' * 70}")
    print("FIN DE LA RÉSOLUTION")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
