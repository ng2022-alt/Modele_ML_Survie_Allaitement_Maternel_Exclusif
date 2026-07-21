# -*- coding: utf-8 -*-
"""
Interface Streamlit d'inference du modele de survie de l'allaitement
maternel exclusif (AME) - Enquete Demographique et de Sante du
Cameroun 2018.

Le pipeline (scaler + Random Survival Forest + liste des colonnes) est
charge depuis le fichier pickle produit par le script d'apprentissage
``entrainement_modele.py``.
"""

from __future__ import annotations

import gc
import os
import pickle
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# Configuration generale

CHEMIN_PIPELINE_CANDIDATS: Tuple[str, ...] = (
    "modeles_sauvegardes/pipeline_survie_ame.pkl",
    "pipeline_survie_ame.pkl",
)

HORIZON_ECHEANCE = 5.5
ERREUR_TYPE_SURVIE = 0.035

st.set_page_config(
    page_title="Prediction de la duree de l'AME - EDS Cameroun 2018",
    layout="wide",
    page_icon="🩺",
    initial_sidebar_state="expanded",
)


def charger_feuille_de_style(chemin: str = "style.css") -> None:
    """Injecte la feuille de style externe si elle existe."""
    if os.path.exists(chemin):
        with open(chemin, "r", encoding="utf-8") as flux:
            st.markdown(
                f"<style>{flux.read()}</style>",
                unsafe_allow_html=True,
            )


charger_feuille_de_style()


# Chargement du pipeline

@st.cache_resource(show_spinner="Chargement du modele de survie...")
def charger_pipeline(chemins: Tuple[str, ...]) -> Dict:
    """Charge le pipeline serialise depuis le premier chemin existant."""
    for chemin in chemins:
        if os.path.exists(chemin):
            with open(chemin, "rb") as flux:
                return pickle.load(flux)
    st.error(
        "Le pipeline serialise est introuvable. Veuillez executer "
        "prealablement le script « entrainement_modele.py »."
    )
    st.stop()
    return {}


pipeline = charger_pipeline(CHEMIN_PIPELINE_CANDIDATS)
colonnes_analyse: List[str] = pipeline["colonnes_analyse"]
scaler = pipeline["scaler_production"]
modele_rsf = pipeline["modele_survival_rsf"]

if "historique_simulations" not in st.session_state:
    st.session_state["historique_simulations"] = []


# En-tete

st.markdown(
    """
    <div class='app-header'>
        <h1>Prediction de la duree de l'allaitement maternel exclusif</h1>
        <p>Modele Random Survival Forest ajuste sur les donnees de
        l'Enquete Demographique et de Sante du Cameroun 2018.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# Nomenclatures EDS

DICT_MILIEU: Dict[str, int] = {"Urbain": 1, "Rural": 2}
DICT_SEXE: Dict[str, int] = {"Masculin": 1, "Feminin": 2}

DICT_EDUCATION: Dict[str, int] = {
    "Aucune instruction": 0,
    "Primaire": 1,
    "Secondaire": 2,
    "Superieur": 3,
}

DICT_RICHESSE: Dict[str, int] = {
    "Plus pauvre": 1,
    "Pauvre": 2,
    "Moyen": 3,
    "Riche": 4,
    "Plus riche": 5,
}

DICT_MATRIMONIAL: Dict[str, int] = {
    "Jamais mariee": 0,
    "Mariee ou en union actuelle": 1,
    "Veuve, divorcee ou separee": 2,
}

DICT_NAISSANCE: Dict[str, int] = {
    "Naissance unique": 0,
    "Naissance multiple (jumeaux, triples)": 1,
}

DICT_INITIATION: Dict[str, int] = {
    "Mise au sein precoce (moins d'une heure)": 0,
    "Mise au sein tardive (1 a 24 heures)": 1,
    "Mise au sein tres tardive (plus de 24 heures)": 2,
    "Inconnu ou non declare": 99,
}

DICT_TRAVAIL: Dict[str, int] = {
    "Ne travaille pas": 0,
    "Travaille actuellement": 1,
}

DICT_ASSURANCE: Dict[str, int] = {
    "Non assuree": 0,
    "Assurance maladie": 1,
}

DICT_ACCOUCHEMENT: Dict[str, int] = {
    "Voie basse": 0,
    "Cesarienne": 1,
    "Inconnu": 99,
}

DICT_JOURNAUX: Dict[str, int] = {
    "Pas du tout": 0,
    "Moins d'une fois par semaine": 1,
    "Au moins une fois par semaine": 2,
}
DICT_RADIO: Dict[str, int] = DICT_JOURNAUX.copy()
DICT_TV: Dict[str, int] = DICT_JOURNAUX.copy()

DICT_RELIGION: Dict[str, int] = {
    "Catholique": 1,
    "Protestante": 2,
    "Autre chretienne": 3,
    "Musulmane": 4,
    "Animiste, autre ou sans religion": 5,
}

DICT_REGION: Dict[str, int] = {
    "Adamaoua": 1,
    "Centre (hors Yaounde)": 2,
    "Douala": 3,
    "Est": 4,
    "Extreme-Nord": 5,
    "Littoral (hors Douala)": 6,
    "Nord": 7,
    "Nord-Ouest": 8,
    "Ouest": 9,
    "Sud": 10,
    "Sud-Ouest": 11,
    "Yaounde": 12,
}

DICT_GROUPE_AGE: Dict[str, int] = {
    "15-19 ans": 1, "20-24 ans": 2, "25-29 ans": 3, "30-34 ans": 4,
    "35-39 ans": 5, "40-44 ans": 6, "45-49 ans": 7,
}

DICT_PROFESSION: Dict[str, int] = {
    "Sans profession": 0,
    "Cadres et professions liberales": 1,
    "Employes de bureau": 2,
    "Commerce et vente": 3,
    "Agriculture (independante ou employeur)": 4,
    "Agriculture (salariee ou ouvriere)": 5,
    "Secteur domestique": 6,
    "Services": 7,
    "Ouvriers qualifies": 8,
    "Ouvriers non qualifies": 9,
    "Inconnu": 99,
}

DICT_LIEU: Dict[str, int] = {
    "Domicile de la repondante": 10,
    "Autre domicile ou tiers": 11,
    "Chez une accoucheuse traditionnelle": 12,
    "Hopital public": 21,
    "Centre de sante integre": 22,
    "Autre structure publique": 23,
    "Structure confessionnelle ou subventionnee": 26,
    "Hopital ou clinique du secteur prive": 31,
    "Autre structure privee": 32,
    "Structure d'une ONG ou association": 41,
    "Autre lieu": 96,
    "Inconnu": 99,
}


# Fonctions utilitaires
def determiner_groupe_age(age: int) -> str:
    """Retourne le libelle de la tranche d'age V013 de l'EDS."""
    seuils = [
        (19, "15-19 ans"), (24, "20-24 ans"), (29, "25-29 ans"),
        (34, "30-34 ans"), (39, "35-39 ans"), (44, "40-44 ans"),
        (49, "45-49 ans"),
    ]
    for borne, libelle in seuils:
        if age <= borne:
            return libelle
    return "45-49 ans"


def construire_profil(
    valeurs_continues: Dict[str, float],
    indicatrices: List[str],
) -> pd.DataFrame:
    """Construit le vecteur des covariables au format du pipeline."""
    profil = pd.DataFrame(0.0, index=[0], columns=colonnes_analyse)
    for nom_colonne, valeur in valeurs_continues.items():
        if nom_colonne in profil.columns:
            profil[nom_colonne] = valeur
    for nom_indicatrice in indicatrices:
        if nom_indicatrice in profil.columns:
            profil[nom_indicatrice] = 1.0
    return profil


# Formulaire de saisie

col_parametres, col_visualisations = st.columns([1, 1.2])

with col_parametres:
    st.markdown("<div class='form-card'>", unsafe_allow_html=True)
    st.header("Formulaire d'evaluation")

    with st.expander("Donnees du nourrisson", expanded=True):
        sexe_enf = st.selectbox(
            "Sexe du nourrisson (B4)", list(DICT_SEXE.keys())
        )
        type_naiss = st.selectbox(
            "Modalite de la gestation (B0)", list(DICT_NAISSANCE.keys())
        )
        rang_naissance = st.number_input(
            "Rang de naissance de l'enfant",
            min_value=1, max_value=15, value=1, step=1,
        )
        if rang_naissance >= 2:
            birth_interval = st.number_input(
                "Intervalle depuis la precedente naissance (mois)",
                min_value=9, max_value=120, value=36, step=1,
            )
        else:
            st.caption(
                "Intervalle inter-genesique non applicable pour un "
                "premier-ne."
            )
            birth_interval = 0.0

    with st.expander("Profil maternel", expanded=False):
        age_mere = st.number_input(
            "Age actuel de la mere (15 a 49 ans)",
            min_value=15, max_value=49, value=25, step=1,
        )
        groupe_choisi = determiner_groupe_age(int(age_mere))
        st.markdown(
            f"**Tranche d'age (V013) :** `{groupe_choisi}`"
        )
        age_premier_acc = st.number_input(
            "Age de la mere au premier accouchement",
            min_value=12, max_value=int(age_mere),
            value=min(19, int(age_mere)), step=1,
        )
        statut_mat = st.selectbox(
            "Statut matrimonial (V502)", list(DICT_MATRIMONIAL.keys())
        )
        educ_mere = st.selectbox(
            "Niveau d'instruction (V106)", list(DICT_EDUCATION.keys())
        )
        religion_f = st.selectbox(
            "Confession religieuse (V130)", list(DICT_RELIGION.keys())
        )

    with st.expander("Environnement socio-economique", expanded=False):
        milieu_res = st.selectbox(
            "Milieu de residence (V025)", list(DICT_MILIEU.keys())
        )
        reg_cam = st.selectbox(
            "Region administrative (V024)", list(DICT_REGION.keys())
        )
        richesse_men = st.selectbox(
            "Quintile de richesse du menage (V190)",
            list(DICT_RICHESSE.keys()),
        )
        travail_m = st.selectbox(
            "Statut d'activite economique (V714)",
            list(DICT_TRAVAIL.keys()),
        )
        prof_m = st.selectbox(
            "Profession de la femme (V717)", list(DICT_PROFESSION.keys())
        )

    with st.expander(
        "Suivi sanitaire et exposition mediatique", expanded=False,
    ):
        visites_prenatales = st.number_input(
            "Nombre de visites prenatales (M14)",
            min_value=0, max_value=20, value=4, step=1,
        )
        init_allait = st.selectbox(
            "Delai de mise au sein (M34)", list(DICT_INITIATION.keys())
        )
        lieu_acc = st.selectbox(
            "Lieu de l'accouchement (M15)", list(DICT_LIEU.keys())
        )
        cesarienne = st.selectbox(
            "Accouchement par cesarienne (M17)",
            list(DICT_ACCOUCHEMENT.keys()),
        )
        assurance_m = st.selectbox(
            "Couverture par une assurance maladie (V481)",
            list(DICT_ASSURANCE.keys()),
        )
        f_journaux = st.selectbox(
            "Frequence de lecture des journaux (V157)",
            list(DICT_JOURNAUX.keys()),
        )
        f_radio = st.selectbox(
            "Frequence d'ecoute de la radio (V158)",
            list(DICT_RADIO.keys()),
        )
        f_tv = st.selectbox(
            "Frequence de visionnage de la television (V159)",
            list(DICT_TV.keys()),
        )

    st.markdown("<br>", unsafe_allow_html=True)
    lancer_prediction = st.button("Lancer la prediction")
    st.markdown("</div>", unsafe_allow_html=True)


# Prediction et restitution

if lancer_prediction:
    with col_visualisations:
        st.markdown("<div class='results-card'>", unsafe_allow_html=True)
        st.header("Resultats de la prediction")

        valeurs_continues = {
            "AgeMereActuel": float(age_mere),
            "BirthInterval": float(birth_interval),
            "NombreVisitesPrenatales": float(visites_prenatales),
            "AgePremierAccouchement": float(age_premier_acc),
            "RangNaissance": float(rang_naissance),
        }
        indicatrices = [
            f"MilieuResidence_{DICT_MILIEU[milieu_res]}",
            f"SexeEnfant_{DICT_SEXE[sexe_enf]}",
            f"NiveauEducation_{DICT_EDUCATION[educ_mere]}",
            f"IndiceRichesse_{DICT_RICHESSE[richesse_men]}",
            f"StatutMatrimonial_{DICT_MATRIMONIAL[statut_mat]}",
            f"TypeNaissance_{DICT_NAISSANCE[type_naiss]}",
            f"InitiationAllaitement_{DICT_INITIATION[init_allait]}",
            f"TravailActuelMere_{DICT_TRAVAIL[travail_m]}",
            f"AssuranceMaladie_{DICT_ASSURANCE[assurance_m]}",
            f"AccouchementCesar_{DICT_ACCOUCHEMENT[cesarienne]}",
            f"FrequenceLeclureJournaux_{DICT_JOURNAUX[f_journaux]}",
            f"FrequenceEcouteRadio_{DICT_RADIO[f_radio]}",
            f"FrequenceVisionnageTV_{DICT_TV[f_tv]}",
            f"ReligionFemme_{DICT_RELIGION[religion_f]}",
            f"Region_{DICT_REGION[reg_cam]}",
            f"GroupeAgeMere_{DICT_GROUPE_AGE[groupe_choisi]}",
            f"ProfessionFemme_{DICT_PROFESSION[prof_m]}",
            f"LieuAccouchement_{DICT_LIEU[lieu_acc]}",
        ]

        profil_client = construire_profil(valeurs_continues, indicatrices)
        profil_standardise = scaler.transform(profil_client)

        fonction_survie = modele_rsf.predict_survival_function(
            profil_standardise
        )[0]
        score_risque = float(modele_rsf.predict(profil_standardise)[0])

        axes_temps = fonction_survie.x
        probabilites = fonction_survie.y

        borne_inf = np.clip(
            probabilites - 1.96 * ERREUR_TYPE_SURVIE, 0.0, 1.0,
        )
        borne_sup = np.clip(
            probabilites + 1.96 * ERREUR_TYPE_SURVIE, 0.0, 1.0,
        )

        idx_echeance = int(np.argmin(np.abs(axes_temps - HORIZON_ECHEANCE)))
        prob_6mois = probabilites[idx_echeance] * 100
        prob_6mois_inf = borne_inf[idx_echeance] * 100
        prob_6mois_sup = borne_sup[idx_echeance] * 100

        idx_med = int(np.argmin(np.abs(probabilites - 0.5)))
        idx_med_inf = int(np.argmin(np.abs(borne_inf - 0.5)))
        idx_med_sup = int(np.argmin(np.abs(borne_sup - 0.5)))

        if probabilites[-1] > 0.5:
            affichage_age = "Superieur a 5,5 mois"
            affichage_ic = "Seuil non atteint sur l'horizon d'etude"
        else:
            affichage_age = f"{axes_temps[idx_med]:.1f} mois"
            affichage_ic = (
                f"[{axes_temps[idx_med_inf]:.1f} ; "
                f"{axes_temps[idx_med_sup]:.1f}]"
            )

        st.subheader("Indicateurs fondamentaux")
        kpi1, kpi2 = st.columns(2)
        with kpi1:
            st.markdown(
                f"""
                <div class='kpi-container target-kpi'>
                    <span class='kpi-title'>Probabilite de maintien a 6 mois</span>
                    <span class='kpi-value'>{prob_6mois:.1f} %</span>
                    <span class='kpi-delta'>IC 95 %&nbsp;: [{prob_6mois_inf:.1f} % ; {prob_6mois_sup:.1f} %]</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi2:
            st.markdown(
                f"""
                <div class='kpi-container risk-kpi'>
                    <span class='kpi-title'>Score de risque relatif</span>
                    <span class='kpi-value'>{score_risque:.4f}</span>
                    <span class='kpi-delta-neutral'>Random Survival Forest</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        kpi3, kpi4 = st.columns(2)
        with kpi3:
            st.markdown(
                f"""
                <div class='kpi-container age-kpi'>
                    <span class='kpi-title'>Age median probable au sevrage</span>
                    <span class='kpi-value'>{affichage_age}</span>
                    <span class='kpi-delta-age'>IC 95 %&nbsp;: {affichage_ic}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with kpi4:
            risque_min, risque_max = -2.1, 2.8
            score_normalise = float(
                np.clip(
                    (score_risque - risque_min)
                    / (risque_max - risque_min) * 100.0,
                    0.0, 100.0,
                )
            )
            if score_normalise >= 65.0:
                message = "Alerte : profil a haute vulnerabilite"
            elif score_normalise >= 40.0:
                message = "Risque modere : suivi recommande"
            else:
                message = "Profil securise : faible risque"

            st.markdown(
                f"""
                <div class='kpi-container vuln-kpi'>
                    <span class='kpi-title'>Indice de vulnerabilite clinique</span>
                    <span class='kpi-value'>{score_normalise:.1f} / 100</span>
                    <span class='kpi-delta-neutral'>{message}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Courbe de survie predite
        st.subheader("Courbe de survie predite de l'AME")
        fig_surv, ax_surv = plt.subplots(figsize=(9, 4.5))
        ax_surv.step(
            axes_temps, probabilites, where="post",
            color="#2c3e50", linewidth=2.5,
            label="Fonction de survie S(t)",
        )
        ax_surv.fill_between(
            axes_temps, borne_inf, borne_sup, step="post",
            color="#2c3e50", alpha=0.12,
            label="Intervalle de confiance a 95 %",
        )
        ax_surv.set_xlim(0, 6)
        ax_surv.set_ylim(-0.02, 1.02)
        ax_surv.set_xlabel("Age du nourrisson (mois)",
                           fontsize=10, fontweight="bold")
        ax_surv.set_ylabel("Proportion d'enfants en AME",
                           fontsize=10, fontweight="bold")
        ax_surv.grid(True, linestyle=":", alpha=0.5, color="#95a5a6")
        ax_surv.legend(loc="lower left", frameon=True,
                       facecolor="white", edgecolor="none")
        for coin in ("top", "right"):
            ax_surv.spines[coin].set_visible(False)
        st.pyplot(fig_surv)
        plt.close(fig_surv)

        # Facteurs d'influence
        st.subheader("Facteurs determinants pour ce profil")

        importances = getattr(modele_rsf, "feature_importances_", None)
        if importances is not None:
            table_imp = pd.Series(importances, index=colonnes_analyse)
        else:
            table_imp = pd.Series(0.0, index=colonnes_analyse)

        colonnes_actives = [
            c for c in colonnes_analyse
            if profil_client[c].iloc[0] != 0.0
        ]

        libelles_lisibles = {
            "SexeEnfant_2": "Enfant de sexe feminin",
            "MilieuResidence_2": "Residence en milieu rural",
            "NiveauEducation_1": "Instruction primaire",
            "NiveauEducation_2": "Instruction secondaire",
            "NiveauEducation_3": "Instruction superieure",
            "IndiceRichesse_2": "Menage pauvre",
            "IndiceRichesse_3": "Menage moyen",
            "IndiceRichesse_4": "Menage riche",
            "IndiceRichesse_5": "Menage tres riche",
            "TypeNaissance_1": "Grossesse multiple",
            "AccouchementCesar_1": "Accouchement par cesarienne",
            "TravailActuelMere_1": "Mere en activite economique",
            "AssuranceMaladie_1": "Couverture par assurance maladie",
            "AgeMereActuel": "Age de la mere",
            "BirthInterval": "Intervalle inter-genesique",
            "NombreVisitesPrenatales": "Nombre de visites prenatales",
            "AgePremierAccouchement": "Age au premier accouchement",
            "RangNaissance": "Rang de naissance",
        }

        contributions: Dict[str, float] = {}
        for colonne in colonnes_actives:
            valeur = profil_client[colonne].iloc[0]
            poids = float(table_imp.get(colonne, 0.0))
            if poids == 0.0:
                continue
            libelle = libelles_lisibles.get(colonne, colonne)
            contributions[libelle] = poids * (1.0 if valeur > 0 else -1.0)

        if contributions:
            df_impact = (
                pd.DataFrame.from_dict(
                    contributions, orient="index", columns=["Poids"],
                )
                .sort_values(by="Poids", ascending=True)
                .tail(12)
            )
            fig_imp, ax_imp = plt.subplots(
                figsize=(9, max(4, len(df_impact) * 0.4))
            )
            couleurs = [
                "#2ecc71" if valeur < 0 else "#e74c3c"
                for valeur in df_impact["Poids"]
            ]
            ax_imp.barh(
                df_impact.index, df_impact["Poids"],
                color=couleurs, alpha=0.85, edgecolor="none",
            )
            ax_imp.axvline(x=0, color="#34495e", linewidth=1.0)
            ax_imp.set_xlabel(
                "Importance issue du modele "
                "(vert : effet protecteur, rouge : effet a risque)",
                fontsize=9, fontweight="bold",
            )
            ax_imp.grid(True, linestyle=":", alpha=0.4, color="#95a5a6")
            for coin in ("top", "right"):
                ax_imp.spines[coin].set_visible(False)
            st.pyplot(fig_imp)
            plt.close(fig_imp)
        else:
            st.info(
                "Le modele ne fournit pas d'importance exploitable pour "
                "les variables actives de ce profil."
            )

        # Historique de session
        entree_historique = {
            "ID simulation":
                len(st.session_state["historique_simulations"]) + 1,
            "Region": reg_cam,
            "Milieu": milieu_res,
            "Sexe": sexe_enf,
            "Age de la mere": int(age_mere),
            "Visites prenatales": int(visites_prenatales),
            "Age median au sevrage": affichage_age,
            "Maintien AME a 6 mois": f"{prob_6mois:.1f} %",
            "Score de risque": f"{score_risque:.4f}",
        }
        st.session_state["historique_simulations"].append(entree_historique)

        st.markdown("</div>", unsafe_allow_html=True)
        gc.collect()

# Registre des simulations

if st.session_state["historique_simulations"]:
    st.write("---")
    st.header("Registre des simulations de la session")
    df_registre = pd.DataFrame(st.session_state["historique_simulations"])
    st.dataframe(
        df_registre.set_index("ID simulation"),
        use_container_width=True,
    )
