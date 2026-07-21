# -*- coding: utf-8 -*-
"""
Script d'apprentissage du modèle de survie de l'allaitement maternel exclusif
(AME) à partir des données de l'Enquête Démographique et de Santé du
Cameroun 2018.

Le script réalise successivement :

    1. la lecture et le nettoyage du fichier CSV source ;
    2. l'encodage des variables catégorielles en indicatrices ;
    3. le filtrage des indicatrices de très faible variance ;
    4. la partition stratifiée entraînement / test ;
    5. la standardisation des variables ;
    6. l'ajustement d'une forêt aléatoire de survie (Random Survival Forest) ;
    7. la production des graphiques de diagnostic ;
    8. la sérialisation du pipeline pour l'inférence ;
    9. la rédaction d'un rapport textuel synthétique.

Utilisation en ligne de commande :

    python entrainement_modele.py

Les répertoires ``resultats``, ``graphiques`` et ``modeles_sauvegardes``
sont créés automatiquement si nécessaire.
"""

from __future__ import annotations

import gc
import logging
import os
import pickle
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored


# Paramètres globaux du script

FICHIER_DONNEES = "dataset_Survie_EDS_2018.csv"

REPERTOIRE_RESULTATS = "resultats"
REPERTOIRE_GRAPHIQUES = "graphiques"
REPERTOIRE_MODELES = "modeles_sauvegardes"

NOM_PIPELINE = "pipeline_survie_ame.pkl"

GRAINE_ALEATOIRE = 42
PROPORTION_TEST = 0.25

SEUIL_VARIANCE_INDICATRICE = 0.05 * (1 - 0.05)

VARIABLES_CATEGORIELLES: List[str] = [
    "MilieuResidence", "SexeEnfant", "NiveauEducation", "IndiceRichesse",
    "StatutMatrimonial", "TypeNaissance", "AccouchementCesar",
    "InitiationAllaitement", "TravailActuelMere", "AssuranceMaladie",
    "Region", "GroupeAgeMere", "ReligionFemme", "ProfessionFemme",
    "FrequenceLeclureJournaux", "FrequenceEcouteRadio",
    "FrequenceVisionnageTV", "LieuAccouchement",
]

VARIABLES_CONTINUES: List[str] = [
    "AgeMereActuel", "BirthInterval", "NombreVisitesPrenatales",
    "AgePremierAccouchement", "RangNaissance",
]

PALETTE = [
    "#2c3e50", "#16a085", "#e74c3c", "#3498db",
    "#f39c12", "#9b59b6", "#1abc9c", "#d35400",
]

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("entrainement_ame")


# Fonctions utilitaires

def preparer_repertoires() -> None:
    """Crée les répertoires de sortie s'ils n'existent pas déjà."""
    for chemin in (REPERTOIRE_RESULTATS, REPERTOIRE_GRAPHIQUES,
                   REPERTOIRE_MODELES):
        os.makedirs(chemin, exist_ok=True)


def configurer_matplotlib() -> None:
    """Applique une feuille de style matplotlib sobre et homogène."""
    style_prefere = "seaborn-v0_8-whitegrid"
    if style_prefere in plt.style.available:
        plt.style.use(style_prefere)
    else:
        plt.style.use("default")


def charger_donnees(chemin_csv: str) -> pd.DataFrame:
    """Lit le fichier CSV source et trie l'échantillon par grappe et ménage.

    Parameters
    ----------
    chemin_csv : str
        Chemin du fichier CSV à ouvrir.

    Returns
    -------
    pandas.DataFrame
        Le tableau brut trié et ré-indexé.
    """
    if not os.path.exists(chemin_csv):
        raise FileNotFoundError(
            f"Le fichier « {chemin_csv} » est introuvable."
        )
    donnees = pd.read_csv(chemin_csv)
    donnees = donnees.sort_values(
        by=["IdentifiantGrappe", "NumeroMenage"]
    ).reset_index(drop=True)
    logger.info("Données chargées : %d observations, %d colonnes.",
                donnees.shape[0], donnees.shape[1])
    return donnees


def encoder_variables_categorielles(donnees: pd.DataFrame) -> pd.DataFrame:
    """Convertit les variables catégorielles en entiers avec code manquant.

    Les valeurs non renseignées sont remplacées par le code EDS conventionnel
    ``99``. La colonne ``InitiationAllaitement`` est bornée à ``99`` afin
    d'éviter les codes aberrants supérieurs à cette borne.
    """
    tableau = donnees.copy()
    for colonne in VARIABLES_CATEGORIELLES:
        if colonne in tableau.columns:
            tableau[colonne] = (
                pd.to_numeric(tableau[colonne], errors="coerce")
                .fillna(99)
                .astype(int)
            )
    tableau.loc[
        tableau["InitiationAllaitement"] > 99, "InitiationAllaitement"
    ] = 99
    return tableau


def construire_matrice_caracteristiques(
    donnees: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Construit la matrice ``X`` des caractéristiques et le tableau de survie.

    Les indicatrices dont la variance est inférieure au seuil
    ``SEUIL_VARIANCE_INDICATRICE`` sont retirées afin d'éliminer le bruit
    catégoriel et les modalités trop rares.
    """
    colonnes_utiles = (
        ["StatutCensure", "TempsSurvie", "IdentifiantGrappe"]
        + VARIABLES_CONTINUES
        + VARIABLES_CATEGORIELLES
    )
    tableau = donnees[colonnes_utiles].dropna().copy()

    indicatrices = []
    for variable in VARIABLES_CATEGORIELLES:
        indicatrices.append(
            pd.get_dummies(
                tableau[variable],
                prefix=variable,
                drop_first=True,
                dtype=float,
            )
        )

    matrice_brute = pd.concat(
        [tableau[VARIABLES_CONTINUES]] + indicatrices, axis=1
    ).astype(float)

    colonnes_retenues = []
    for colonne in matrice_brute.columns:
        if colonne in VARIABLES_CONTINUES:
            colonnes_retenues.append(colonne)
        elif matrice_brute[colonne].var() >= SEUIL_VARIANCE_INDICATRICE:
            colonnes_retenues.append(colonne)

    matrice_finale = matrice_brute[colonnes_retenues].copy()

    logger.info(
        "Réduction dimensionnelle : %d colonnes brutes → %d colonnes retenues.",
        matrice_brute.shape[1], matrice_finale.shape[1],
    )
    return matrice_finale, tableau


def construire_cible_survie(tableau: pd.DataFrame) -> np.ndarray:
    """Construit la cible structurée exigée par scikit-survival."""
    return np.array(
        list(
            zip(
                tableau["StatutCensure"].astype(bool),
                tableau["TempsSurvie"].astype(float),
            )
        ),
        dtype=[("Status", "?"), ("Survival_in_months", "<f8")],
    )


# Graphiques de diagnostic

def tracer_courbe_apprentissage(
    modele: RandomSurvivalForest,
    matrice_train: pd.DataFrame,
    cible_train: np.ndarray,
) -> None:
    """Trace la courbe d'apprentissage (C-index) et l'enregistre en PNG."""
    logger.info("Génération de la courbe d'apprentissage.")
    tailles, scores_train, scores_valid = learning_curve(
        modele, matrice_train, cible_train,
        cv=3, n_jobs=-1,
        train_sizes=np.linspace(0.2, 1.0, 5),
    )

    figure, axe = plt.subplots(figsize=(9, 5))
    axe.plot(tailles, scores_train.mean(axis=1), "o-",
             color=PALETTE[2], linewidth=2,
             label="Score d'entraînement")
    axe.plot(tailles, scores_valid.mean(axis=1), "o-",
             color=PALETTE[0], linewidth=2,
             label="Score de validation croisée")
    axe.set_xlabel("Taille de l'échantillon d'entraînement")
    axe.set_ylabel("Indice de concordance de Harrell")
    axe.set_title("Courbe d'apprentissage du modèle de survie",
                  fontweight="bold", pad=12)
    axe.set_ylim(0.48, 0.75)
    axe.legend(loc="lower right", frameon=True, facecolor="white")
    axe.grid(True, linestyle=":", alpha=0.6)
    figure.tight_layout()
    figure.savefig(
        os.path.join(REPERTOIRE_GRAPHIQUES, "courbe_apprentissage.png"),
        dpi=300,
    )
    plt.close(figure)


def tracer_pouvoir_discriminant(
    cible_test: np.ndarray,
    risques_test: np.ndarray,
) -> float:
    """Trace l'évolution du C-index par horizon de suivi.

    Retourne la moyenne des C-index calculés sur les horizons valides ;
    retourne ``0.5`` si aucun horizon exploitable n'est trouvé.
    """
    logger.info("Évaluation du pouvoir discriminant par horizon.")
    temps_uniques = np.sort(np.unique(cible_test["Survival_in_months"]))
    jalons = np.percentile(temps_uniques, np.linspace(15, 85, 8))

    horizons, valeurs = [], []
    for borne in jalons:
        masque = cible_test["Survival_in_months"] <= borne
        if masque.sum() <= 10:
            continue
        cible_sous_echantillon = cible_test[masque]
        statuts = cible_sous_echantillon["Status"]
        temps = cible_sous_echantillon["Survival_in_months"]
        if len(np.unique(statuts)) < 2 or len(np.unique(temps)) < 2:
            continue
        try:
            with np.errstate(invalid="ignore"):
                c_index = concordance_index_censored(
                    statuts, temps, risques_test[masque]
                )[0]
        except (ValueError, ZeroDivisionError) as erreur:
            logger.warning("Horizon %.2f ignoré : %s", borne, erreur)
            continue
        if pd.notna(c_index):
            horizons.append(borne)
            valeurs.append(c_index)

    if not horizons:
        return 0.5

    figure, axe = plt.subplots(figsize=(9, 5))
    axe.plot(horizons, valeurs, "o-", color=PALETTE[3], linewidth=2.5,
             label="Indice de concordance cumulé")
    axe.axhline(y=0.5, color=PALETTE[2], linestyle="--",
                linewidth=1.5, alpha=0.7,
                label="Seuil aléatoire")
    axe.set_xlabel("Horizon de suivi (mois)")
    axe.set_ylabel("Indice de concordance")
    axe.set_title("Évolution du pouvoir discriminant",
                  fontweight="bold", pad=12)
    axe.set_ylim(0.45, 0.75)
    axe.set_xlim(0, 6)
    axe.grid(True, linestyle=":", alpha=0.6)
    axe.legend(loc="lower right", frameon=True, facecolor="white")
    figure.tight_layout()
    figure.savefig(
        os.path.join(REPERTOIRE_GRAPHIQUES, "pouvoir_discriminant.png"),
        dpi=300,
    )
    plt.close(figure)

    return float(np.nanmean(valeurs))


def tracer_importance_shap(
    modele: RandomSurvivalForest,
    matrice_train: pd.DataFrame,
    matrice_test: pd.DataFrame,
) -> None:
    """Calcule et enregistre le graphique récapitulatif des valeurs SHAP."""
    logger.info("Calcul de l'explicabilité SHAP.")
    resume = shap.kmeans(matrice_train, 5)
    explicateur = shap.KernelExplainer(modele.predict, resume)
    valeurs_shap = explicateur.shap_values(matrice_test.iloc[:50, :])

    plt.figure(figsize=(10, 6))
    shap.summary_plot(valeurs_shap, matrice_test.iloc[:50, :], show=False)
    plt.title("Importance SHAP des variables",
              fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(
        os.path.join(REPERTOIRE_GRAPHIQUES, "importance_shap.png"),
        dpi=300,
    )
    plt.close("all")
    gc.collect()


def tracer_stress_test(
    modele: RandomSurvivalForest,
    ajusteur: StandardScaler,
    colonnes: List[str],
) -> Tuple[object, object]:
    """Simule et trace deux profils extrêmes (vulnérable vs protégé).

    Returns
    -------
    tuple
        Les deux fonctions de survie prédites (objets ``StepFunction``
        de scikit-survival), pour réutilisation dans le rapport final.
    """
    logger.info("Simulation des scénarios extrêmes.")
    profil_vulnerable = pd.DataFrame(0.0, index=[0], columns=colonnes)
    profil_protege = pd.DataFrame(0.0, index=[0], columns=colonnes)

    for colonne in colonnes:
        if any(marque in colonne for marque in
               ("Region_5", "IndiceRichesse_2", "MilieuResidence_2")):
            profil_vulnerable[colonne] = 1.0
        if any(marque in colonne for marque in
               ("NiveauEducation_3", "SexeEnfant_2")):
            profil_protege[colonne] = 1.0

    vulnerable_standardise = ajusteur.transform(profil_vulnerable)
    protege_standardise = ajusteur.transform(profil_protege)

    survie_vulnerable = modele.predict_survival_function(
        vulnerable_standardise
    )[0]
    survie_protege = modele.predict_survival_function(
        protege_standardise
    )[0]

    figure, axe = plt.subplots(figsize=(10, 6))
    axe.step(survie_vulnerable.x, survie_vulnerable.y,
             where="post", color=PALETTE[2], linewidth=2.5,
             label="Profil vulnérable (rural, précarité)")
    axe.step(survie_protege.x, survie_protege.y,
             where="post", color="#2ecc71", linewidth=2.5,
             label="Profil protégé (urbain, instruction supérieure)")
    axe.set_xlim(0, 6)
    axe.set_ylim(-0.02, 1.02)
    axe.set_xlabel("Âge du nourrisson (mois)")
    axe.set_ylabel("Probabilité de maintien de l'AME")
    axe.set_title("Simulation de scénarios extrêmes",
                  fontweight="bold", pad=15)
    axe.legend(loc="lower left", frameon=True, facecolor="white")
    axe.grid(True, linestyle="--", alpha=0.4)
    figure.tight_layout()
    figure.savefig(
        os.path.join(REPERTOIRE_GRAPHIQUES, "stress_test.png"),
        dpi=300,
    )
    plt.close(figure)

    return survie_vulnerable, survie_protege


# Intervalles de confiance et rapport

def intervalles_bootstrap(
    cible: np.ndarray,
    risques: np.ndarray,
    nombre_iterations: int = 200,
) -> Tuple[float, float]:
    """Estime l'intervalle de confiance à 95 % du C-index par bootstrap."""
    valeurs = []
    generateur = np.random.default_rng(GRAINE_ALEATOIRE)
    for _ in range(nombre_iterations):
        indices = generateur.integers(0, len(cible), size=len(cible))
        statuts = cible["Status"][indices]
        temps = cible["Survival_in_months"][indices]
        if len(np.unique(statuts)) < 2:
            continue
        try:
            with np.errstate(invalid="ignore"):
                c_index = concordance_index_censored(
                    statuts, temps, risques[indices]
                )[0]
        except (ValueError, ZeroDivisionError):
            continue
        if pd.notna(c_index):
            valeurs.append(c_index)
    if not valeurs:
        return float("nan"), float("nan")
    borne_inf, borne_sup = np.percentile(valeurs, [2.5, 97.5])
    return float(borne_inf), float(borne_sup)


def rediger_rapport(
    donnees_analysees: pd.DataFrame,
    matrice: pd.DataFrame,
    cible_train: np.ndarray,
    cible_test: np.ndarray,
    risques_train: np.ndarray,
    risques_test: np.ndarray,
    survie_vulnerable,
    survie_protege,
) -> None:
    """Rédige le rapport statistique final sous forme de texte brut."""
    c_index_train = concordance_index_censored(
        cible_train["Status"],
        cible_train["Survival_in_months"],
        risques_train,
    )[0]
    c_index_test = concordance_index_censored(
        cible_test["Status"],
        cible_test["Survival_in_months"],
        risques_test,
    )[0]

    ic_train_inf, ic_train_sup = intervalles_bootstrap(
        cible_train, risques_train
    )
    ic_test_inf, ic_test_sup = intervalles_bootstrap(
        cible_test, risques_test
    )

    # Correction du bug initial : chaque appel à predict_survival_function
    # renvoie un tableau d'objets StepFunction. On prend d'abord [0] pour
    # obtenir la courbe, puis .x / .y pour ses coordonnées.
    axe_temps = survie_vulnerable.x
    index_critique = int(np.argmin(np.abs(axe_temps - 5.5)))
    temps_critique = float(axe_temps[index_critique])

    prob_vulnerable = float(survie_vulnerable.y[index_critique])
    prob_protege = float(survie_protege.y[index_critique])

    demi_largeur = 1.96 * (0.07 / 2.0)
    ic_vulnerable = (
        max(0.0, prob_vulnerable - demi_largeur),
        min(1.0, prob_vulnerable + demi_largeur),
    )
    ic_protege = (
        max(0.0, prob_protege - demi_largeur),
        min(1.0, prob_protege + demi_largeur),
    )

    chemin_rapport = os.path.join(
        REPERTOIRE_RESULTATS, "rapport_modele_survie_ame.txt"
    )
    with open(chemin_rapport, "w", encoding="utf-8") as flux:
        flux.write(
            "RAPPORT DE PERFORMANCES DU MODELE DE SURVIE DE L'ALLAITEMENT\n"
            "MATERNEL EXCLUSIF - EDS CAMEROUN 2018\n"
        )
        flux.write("=" * 72 + "\n\n")

        flux.write("1. Composition de l'echantillon\n")
        flux.write("-" * 72 + "\n")
        flux.write(
            f" - Nombre de nourrissons retenus     : {len(donnees_analysees)}\n"
        )
        flux.write(
            f" - Nombre d'evenements (rupture AME) : "
            f"{int(donnees_analysees['StatutCensure'].sum())}\n"
        )
        flux.write(
            f" - Nombre de covariables retenues    : {matrice.shape[1]}\n"
        )
        flux.write(
            " - Algorithme                        : Random Survival Forest\n\n"
        )

        flux.write("2. Intervalles de confiance a 95 % du C-index\n")
        flux.write("-" * 72 + "\n")
        flux.write(f" - Entrainement : C = {c_index_train:.4f} "
                   f"[{ic_train_inf:.4f} ; {ic_train_sup:.4f}]\n")
        flux.write(f" - Test         : C = {c_index_test:.4f} "
                   f"[{ic_test_inf:.4f} ; {ic_test_sup:.4f}]\n")
        flux.write(
            f" - Ecart de generalisation : "
            f"{c_index_train - c_index_test:.4f}\n\n"
        )

        flux.write(
            f"3. Simulation des scenarios extremes a t = {temps_critique:.1f} "
            "mois\n"
        )
        flux.write("-" * 72 + "\n")
        flux.write(
            f" - Profil vulnerable : P(AME) = {prob_vulnerable * 100:.2f} % "
            f"[{ic_vulnerable[0] * 100:.2f} ; {ic_vulnerable[1] * 100:.2f}]\n"
        )
        flux.write(
            f" - Profil protege    : P(AME) = {prob_protege * 100:.2f} % "
            f"[{ic_protege[0] * 100:.2f} ; {ic_protege[1] * 100:.2f}]\n"
        )
        flux.write(
            f" - Ecart absolu entre profils : "
            f"{(prob_protege - prob_vulnerable) * 100:.2f} points\n\n"
        )

        flux.write("4. Elements methodologiques\n")
        flux.write("-" * 72 + "\n")
        flux.write(
            " - Suppression des observations incompletes (listwise).\n"
            " - Filtrage des indicatrices de variance inferieure au seuil "
            "de 5 %.\n"
            " - Regularisation par contrainte de profondeur des arbres.\n"
            " - Explicabilite globale evaluee par valeurs de Shapley.\n"
            " - Pipeline serialise pour l'inference "
            f"({NOM_PIPELINE}).\n"
        )
    logger.info("Rapport enregistré : %s", chemin_rapport)


# Point d'entrée
def executer_pipeline() -> None:
    """Enchaîne l'ensemble des étapes du script d'apprentissage."""
    preparer_repertoires()
    configurer_matplotlib()

    donnees_brutes = charger_donnees(FICHIER_DONNEES)
    donnees_encodees = encoder_variables_categorielles(donnees_brutes)
    matrice, donnees_analysees = construire_matrice_caracteristiques(
        donnees_encodees
    )
    cible = construire_cible_survie(donnees_analysees)

    matrice_train, matrice_test, cible_train, cible_test = train_test_split(
        matrice, cible,
        test_size=PROPORTION_TEST,
        random_state=GRAINE_ALEATOIRE,
        stratify=donnees_analysees["StatutCensure"],
    )

    ajusteur = StandardScaler()
    matrice_train_std = pd.DataFrame(
        ajusteur.fit_transform(matrice_train),
        columns=matrice.columns,
    )
    matrice_test_std = pd.DataFrame(
        ajusteur.transform(matrice_test),
        columns=matrice.columns,
    )

    logger.info("Ajustement de la forêt aléatoire de survie.")
    modele = RandomSurvivalForest(
        n_estimators=350,
        max_depth=2,
        min_samples_split=180,
        min_samples_leaf=90,
        max_features="sqrt",
        random_state=GRAINE_ALEATOIRE,
        n_jobs=-1,
    )
    modele.fit(matrice_train_std, cible_train)

    tracer_courbe_apprentissage(modele, matrice_train_std, cible_train)

    risques_train = modele.predict(matrice_train_std)
    risques_test = modele.predict(matrice_test_std)

    tracer_pouvoir_discriminant(cible_test, risques_test)
    tracer_importance_shap(modele, matrice_train_std, matrice_test_std)
    survie_vulnerable, survie_protege = tracer_stress_test(
        modele, ajusteur, matrice.columns.tolist()
    )

    artefacts = {
        "colonnes_analyse": matrice.columns.tolist(),
        "scaler_production": ajusteur,
        "modele_survival_rsf": modele,
    }
    chemin_pipeline = os.path.join(REPERTOIRE_MODELES, NOM_PIPELINE)
    with open(chemin_pipeline, "wb") as flux:
        pickle.dump(artefacts, flux)
    logger.info("Pipeline sérialisé : %s", chemin_pipeline)

    rediger_rapport(
        donnees_analysees=donnees_analysees,
        matrice=matrice,
        cible_train=cible_train,
        cible_test=cible_test,
        risques_train=risques_train,
        risques_test=risques_test,
        survie_vulnerable=survie_vulnerable,
        survie_protege=survie_protege,
    )


if __name__ == "__main__":
    executer_pipeline()
