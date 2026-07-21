# Tests de normalites des variables continues, analyses statistiques et 
# visualisations de la distribution des donnees

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# Configuration des parametre plot de design general de graphiques 
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.titlesize": 14,
    }
)

# Creation des dossiers pour sauvegarder les resultats et les graphiques
os.makedirs("statdesc", exist_ok=True)
os.makedirs("statviz", exist_ok=True)

# Chargement du jeu de données nettoye
df = pd.read_csv("dataset_Survie_EDS_2018.csv")

# Variables quantitatives continues (Métriques de survie, temporelles et démographiques pures)
vars_continues = [
    "TempsSurvie", 
    "AgeMereActuel", 
    "BirthInterval", 
    "NombreVisitesPrenatales", 
    "AgePremierAccouchement", 
    "RangNaissance"
]

# Variables qualitatives et catégorielles (Censure, structurelles, socio-économiques et médicales)
vars_categorielles = [
    "StatutCensure",
    "GroupeAgeMere",
    "StatutMatrimonial",
    "TypeNaissance",
    "InitiationAllaitement",
    "Region",
    "MilieuResidence",
    "NiveauEducation",
    "IndiceRichesse",
    "SexeEnfant",
    "LieuAccouchement",
    "AccouchementCesar",
    "TravailActuelMere",
    "AssuranceMaladie",
    "ReligionFemme",
    "ProfessionFemme",
    "FrequenceLeclureJournaux",
    "FrequenceEcouteRadio",
    "FrequenceVisionnageTV"
]

libelles_mapping = {
    "StatutCensure": {
        0: "Toujours allaité (Censuré)",
        1: "Arrêt de l'AME (Événement)"
    },
    "GroupeAgeMere": {
        1: "15-19 ans",
        2: "20-24 ans",
        3: "25-29 ans",
        4: "30-34 ans",
        5: "35-39 ans",
        6: "40-44 ans",
        7: "45-49 ans"
    },
    "StatutMatrimonial": {
        0: "Jamais mariée",
        1: "Mariée / En union actuelle",
        2: "Rupture d'union (Veuve/Divorcée/Séparée)"
    },
    "TypeNaissance": {
        0: "Naissance unique",
        1: "Naissance multiple (Jumeaux/Triplés)"
    },
    "InitiationAllaitement": {
        0: "Mise au sein précoce (<1 heure)",
        1: "Mise au sein tardive (1 à 24 heures)",
        2: "Mise au sein très tardive (>24 heures)",
        99: "Non déclaré / Inconnu"
    },
    "Region": {
        1: "Adamaoua",
        2: "Centre (Hors Yaoundé)",
        3: "Douala",
        4: "Est",
        5: "Extrême-Nord",
        6: "Littoral (Hors Douala)",
        7: "Nord",
        8: "Nord-Ouest",
        9: "Ouest",
        10: "Sud",
        11: "Sud-Ouest",
        12: "Yaoundé"
    },
    "MilieuResidence": {
        1: "Urbain",
        2: "Rural"
    },
    "NiveauEducation": {
        0: "Aucun niveau d'instruction",
        1: "Primaire",
        2: "Secondaire",
        3: "Supérieur"
    },
    "IndiceRichesse": {
        1: "Plus pauvre",
        2: "Pauvre",
        3: "Moyen",
        4: "Riche",
        5: "Plus riche"
    },
    "SexeEnfant": {
        1: "Masculin",
        2: "Féminin"
    },
    "LieuAccouchement": {
        10: "Domicile de la répondante",
        11: "Autre domicile / tiers",
        12: "Chez une accoucheuse traditionnelle",
        21: "Hôpital public (Général/Central/Régional/District)",
        22: "Centre de santé intégré (CSI public)",
        23: "Autre structure publique",
        26: "Structure confessionnelle / Subventionnée",
        31: "Hôpital / Clinique du secteur privé médical",
        32: "Autre structure privée",
        41: "Structure d'une ONG / Association",
        96: "Autre lieu",
        99: "Non déclaré / Inconnu"
    },
    "AccouchementCesar": {
        0: "Voie basse",
        1: "Césarienne",
        99: "Non déclaré / Inconnu"
    },
    "TravailActuelMere": {
        0: "Ne travaille pas",
        1: "Travaille actuellement"
    },
    "AssuranceMaladie": {
        0: "Non assurée",
        1: "Couverte par une assurance maladie"
    },
    "ReligionFemme": {
        1: "Catholique",
        2: "Protestante",
        3: "Autre chrétienne",
        4: "Musulmane",
        5: "Animiste / Autre / Sans religion"
    },
    "ProfessionFemme": {
        0: "Sans profession / Ne travaille pas",
        1: "Cadres et Professions libérales",
        2: "Employés de bureau",
        3: "Commerce et Vente",
        4: "Agriculture (Indépendante / Employeur)",
        5: "Agriculture (Salariée / Ouvrière)",
        6: "Secteur domestique",
        7: "Services",
        8: "Ouvriers qualifiés",
        9: "Ouvriers non qualifiés",
        99: "Non déclaré / Inconnu"
    },
    "FrequenceLeclureJournaux": {
        0: "Pas du tout",
        1: "Moins d'une fois par semaine",
        2: "Au moins une fois par semaine"
    },
    "FrequenceEcouteRadio": {
        0: "Pas du tout",
        1: "Moins d'une fois par semaine",
        2: "Au moins une fois par semaine"
    },
    "FrequenceVisionnageTV": {
        0: "Pas du tout",
        1: "Moins d'une fois par semaine",
        2: "Au moins une fois par semaine"
    }
}

# Section Quantitative : Tests de normalité, statistiques descriptives et histogrammes de distributions

rapport_normalite = []
stats_continues = []

for var in vars_continues:
    valeurs = df[var].dropna()

    val_moyenne = valeurs.mean()
    val_mediane = valeurs.median()

    # Approche 1 : Test de normalité de Shapiro-Wilk (Échantillon de 5000 max suivant documentation SciPy)
    if len(valeurs) <= 5000:
        _, p_sw = stats.shapiro(valeurs)
    else:
        _, p_sw = stats.shapiro(valeurs.sample(5000, random_state=42))

    # Approche 2 : Test de D'Agostino-Pearson (Basé sur le Skewness et Kurtosis)
    _, p_dag = stats.normaltest(valeurs)

    forme_dist = (
        "Normale (Symétrique)"
        if (p_sw > 0.05 and p_dag > 0.05)
        else "Non Normale (Asymétrique)"
    )

    rapport_normalite.append(
        {
            "Variable": var,
            "Shapiro_p": p_sw,
            "DAgostino_p": p_dag,
            "Forme": forme_dist,
        }
    )

    # Resume de Statistiques descriptives 
    stats_continues.append(
        {
            "Variable": var,
            "Effectif": len(valeurs),
            "Moyenne": val_moyenne,
            "EcartType": valeurs.std(),
            "Min": valeurs.min(),
            "Q1": valeurs.quantile(0.25),
            "Mediane": val_mediane,
            "Q3": valeurs.quantile(0.75),
            "Max": valeurs.max(),
        }
    )

    seuil_proximite = 1.0
    if abs(val_moyenne - val_mediane) < seuil_proximite:
        titre_axe_x = f"{var}\n(Moyenne ≈ Médiane ≈ {val_mediane:.1f})"
    else:
        titre_axe_x = (
            f"{var}\n(Médiane: {val_mediane:.1f} | Moyenne: {val_moyenne:.1f})"
        )

    # Tracé des graphiques des histogrammes de distributions continues
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(
        valeurs,
        kde=True,
        stat="density",
        color="#1f77b4",
        alpha=0.5,
        edgecolor="white",
        ax=ax,
    )

    # Ajout des lignes verticales physiques de repère de la moyenne et mediane
    ax.axvline(
        val_mediane,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Médiane: {val_mediane:.1f}",
    )
    ax.axvline(
        val_moyenne,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.8,
        label=f"Moyenne: {val_moyenne:.1f}",
    )

    # Ajout du titre des graphiques 
    ax.set_title(
        f"Distribution univariée de la variable : {var}",
        fontweight="bold",
        pad=15,
        loc="center",
    )
    fig.text(
        0.5,
        0.91,
        f"Forme de distribution : {forme_dist} | Lignes repères indicateurs tendance centrale",
        ha="center",
        color="gray",
        fontsize=10,
    )

    ax.set_xlabel(titre_axe_x, fontweight="bold", labelpad=8)
    ax.set_ylabel("Densité des observations d'enfants")
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(
        f"statviz/Distribution_Univ_Continue_{var}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

# Sauvegarde des resultats d'analyses statistiques
pd.DataFrame(rapport_normalite).to_csv(
    "statdesc/Tableau_Tests_Normalite.csv", index=False
)
pd.DataFrame(stats_continues).to_csv(
    "statdesc/Tableau_Descriptive_Continue.csv",
    index=False,
)

# SECTION Variables Categorielles: Distributions de frequences

with open(
    "statdesc/Synthese_Descriptive_Categorielles.txt", "w"
) as f_out:

    for var in vars_categorielles:
        # Exclusion des cellules vides ou valeur textuelles "NA"
        colonne_nettoyee = df[var].dropna()
        colonne_nettoyee = colonne_nettoyee[
            ~colonne_nettoyee.astype(str)
            .str.strip()
            .isin(["NA", "na", "", "nan", "NaN"])
        ]

        # Calcul des fréquences et des pourcentages associés a chaque categorie
        counts = colonne_nettoyee.value_counts()
        proportions = colonne_nettoyee.value_counts(normalize=True) * 100

        # DataFrame de structure ordonné par le poids des pourcentages
        df_freq = pd.DataFrame(
            {"Effectif": counts, "Pourcentage": proportions}
        ).reset_index()
        df_freq.columns = ["Code", "Effectif", "Pourcentage"]

        # Application du dictionnaire pour récupérer les libellés des categories
        df_freq["Libelle"] = df_freq["Code"].map(libelles_mapping[var])
        df_freq = df_freq.dropna(subset=["Libelle"])

        f_out.write(f"Repartition Fréquentielle (ordre decroissant) : {var} \n")
        f_out.write(
            df_freq[["Code", "Libelle", "Effectif", "Pourcentage"]].to_string(
                index=False
            )
        )
        f_out.write("\n\n")

        # Graphe univarié de diagramme en bandes de la distribution
        fig, ax = plt.subplots(figsize=(8, 5.2))
        bars = ax.bar(
            df_freq["Libelle"],
            df_freq["Pourcentage"],
            color="#1f77b4",
            alpha=0.8,
            width=0.45,
        )

        # Ajout des étiquettes de pourcentage sur le sommet de chaque barre
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.8,
                f"{height:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9.5,
            )

        # Titre des graphiques
        ax.set_title(
            f"Proportion de l'échantillon selon : {var}",
            fontweight="bold",
            pad=15,
            loc="center",
        )
        ax.set_xlabel(
            "Catégories", fontweight="bold"
        )
        ax.set_ylabel("Proportion (%)")
        ax.set_ylim(0, max(df_freq["Pourcentage"]) + 7)

        
        plt.xticks(rotation=20, ha="right")

        # Ajustement des marges et sauvegarde en haute définition (300 DPI)
        plt.tight_layout()
        plt.savefig(
            f"statviz/Univ_Categorielle_{var}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

os.makedirs("statviz/Normalisation", exist_ok=True)

with open(
    "statdesc/Tests_Normalite_Apres_Transformation.txt",
    "w",
    encoding="utf-8",
) as f_out:

    for var in vars_continues:
        # Extraction de la série de données initiale
        x_initial = df[var].dropna()

        x_positif = x_initial + 1 if x_initial.min() <= 0 else x_initial
        x_transforme, lmbda = stats.boxcox(x_positif)

        # Tests de normalite des distributions apres transformation
        # Test 1 : Shapiro-Wilk (Sécurité SciPy limitée à 5000 observations)
        if len(x_transforme) <= 5000:
            _, p_shapiro = stats.shapiro(x_transforme)
        else:
            _, p_shapiro = stats.shapiro(
                pd.Series(x_transforme).sample(5000, random_state=42)
            )

        # Test 2 : D'Agostino-Pearson
        _, p_dagostino = stats.normaltest(x_transforme)

        forme_finale = (
            "Symetrique ou normale (p > 0.05)"
            if (p_shapiro > 0.05 or p_dagostino > 0.05)
            else "Asymétrie réduite"
        )

        f_out.write(f"Variable Analysée : {var} \n")
        f_out.write(f"   * Paramètre Lambda (λ) optimal : {lmbda:.4f}\n")
        f_out.write(f"   * Test de Shapiro-Wilk p-value : {p_shapiro:.4e}\n")
        f_out.write(
            f"   * Test de D'Agostino-Pearson p-value : {p_dagostino:.4e}\n"
        )
        f_out.write(f"   * Forme finale de la distribution : {forme_finale}\n\n")

        # --- CONSTRUCTION DU DASHBOARD 
        fig, axes = plt.subplots(3, 2, figsize=(13, 14))

        # [CADRAN 1] - BOXPLOT DES DONNÉES INITIALES ASYMETRIQUES
        sns.boxplot(
            x=x_initial,
            ax=axes[0, 0],
            color="#d62728",
            width=0.3,
            showmeans=True,
            meanprops={
                "marker": "o",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
            },
        )
        axes[0, 0].set_title(
            f"Boxplot de {var}",
            fontweight="bold",
        )
        axes[0, 0].set_xlabel(f"{var} (Valeurs d'origine)")

        # [CADRAN 2] - QQ-PLOT DES DONNÉES INITIALES ASYMETRIQUES
        ax_qq_init = axes[0, 1]
        stats.probplot(x_initial, dist="norm", plot=ax_qq_init)
        ax_qq_init.get_lines()[0].set_color("#d62728")  # Points en rouge
        ax_qq_init.get_lines()[0].set_alpha(0.4)
        ax_qq_init.get_lines()[1].set_color("black")  # Ligne idéale
        ax_qq_init.set_title(
            f"QQ-Plot de {var} ",
            fontweight="bold",
        )
        ax_qq_init.set_xlabel("Quantiles Théoriques")
        ax_qq_init.set_ylabel("Quantiles Observés")

        # [CADRAN 3] - HISTOGRAMME & COURBE DE DENSITÉ APRÈS TRANSFORMATION
        sns.histplot(
            x_transforme,
            kde=True,
            stat="density",
            color="#2ca02c",
            alpha=0.5,
            edgecolor="white",
            ax=axes[1, 0],
        )
        axes[1, 0].axvline(
            np.median(x_transforme),
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=f"Médiane: {np.median(x_transforme):.1f}",
        )
        axes[1, 0].set_title(
            f"Distribution après Transformation (Box-Cox λ = {lmbda:.2f})",
            fontweight="bold",
        )
        axes[1, 0].set_xlabel(f"{var} transformée")
        axes[1, 0].set_ylabel("Densité")
        axes[1, 0].legend()

        # [CADRAN 4] - QQ-PLOT APRÈS TRANSFORMATION (Sécurisation de l'affichage)
        ax_qq_trans = axes[1, 1]
        stats.probplot(x_transforme, dist="norm", plot=ax_qq_trans)
        ax_qq_trans.get_lines()[0].set_color("#2ca02c")  # Points en vert
        ax_qq_trans.get_lines()[0].set_alpha(0.4)
        ax_qq_trans.get_lines()[1].set_color("black")  # Ligne idéale
        ax_qq_trans.set_title(
            "QQ-Plot après Transformation",
            fontweight="bold",
        )
        ax_qq_trans.set_xlabel("Quantiles Théoriques")
        ax_qq_trans.set_ylabel("Quantiles Transformés")

        # [CADRAN 5] - BOXPLOT APRÈS TRANSFORMATION DE NORMALITÉ
        sns.boxplot(
            x=x_transforme,
            ax=axes[2, 0],
            color="#2ca02c",
            width=0.3,
            showmeans=True,
            meanprops={
                "marker": "o",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
            },
        )
        axes[2, 0].set_title(
            "Boxplot après Transformation (Variance Stabilisée)",
            fontweight="bold",
        )
        axes[2, 0].set_xlabel(f"{var} transformée")

        # [CADRAN 6] - ZONE TEXTUELLE DE SYNTHÈSE STATISTIQUE
        axes[2, 1].axis("off")  # Masquage de la grille pour écrire proprement
        texte_synthese = (
            f"Resume de la transformation de normalite \n\n"
            f"Variable d'Origine : {var}\n"
            f"Effectif Analysé : {len(x_initial)} enfants\n\n"
            f"Règle de Transformation :\n"
            f"Box-Cox avec Lambda (λ) = {lmbda:.3f}\n\n"
            f"Tests après Transformation :\n"
            f" - Shapiro-Wilk p : {p_shapiro:.3e}\n"
            f" - D'Agostino-Pearson p : {p_dagostino:.3e}\n\n"
            f"Conclusion Data Storytelling :\n"
            f"{forme_finale}"
        )
        axes[2, 1].text(
            0.05,
            0.15,
            texte_synthese,
            fontsize=10.5,
            family="monospace",
            bbox=dict(
                boxstyle="round,pad=0.6",
                facecolor="#f8f9fa",
                edgecolor="gray",
                alpha=0.8,
            ),
        )

        plt.suptitle(
            f"Normalisation de la Variable Quantitative : {var}\n",
            fontsize=13,
            fontweight="bold",
            y=0.98,
            x=0.5,
            ha="center",
        )

        # Ajustement des espacements et sauvegarde locale
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(
            f"statviz/Normalisation/Distribution_Normalisee_{var}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()


# Comparaison de l'approche Box-Cox et Yeo-Johnson pour la normalite des distributions numeriques

with open(
    "statdesc/Comparaison_BoxCox_vs_YeoJohnson.txt",
    "w",
    encoding="utf-8",
) as f_out:

    for var in vars_continues:
        # Extraction de la série de données réelles valides en format numpy array
        x_initial = df[var].dropna().to_numpy()

        # A. EXPÉRIMENTATION BOX-COX (Ajustement +1 si présence de zéros)
        x_positif_bc = x_initial + 1 if x_initial.min() <= 0 else x_initial
        x_boxcox, lmbda_bc = stats.boxcox(x_positif_bc)

        # B. EXPÉRIMENTATION YEO-JOHNSON (Nativement stable avec les zéros)
        x_yeojohnson, lmbda_yj = stats.yeojohnson(x_initial)

        # C. CALCUL DES TESTS DE NORMALITÉ POUR LA COMPARAISON
        # 1. Tests sur les données Initiales Brutes
        if len(x_initial) <= 5000:
            _, p_sw_init = stats.shapiro(x_initial)
        else:
            _, p_sw_init = stats.shapiro(
                pd.Series(x_initial).sample(5000, random_state=42)
            )
        _, p_dag_init = stats.normaltest(x_initial)

        # 2. Tests après l'approche Box-Cox
        if len(x_boxcox) <= 5000:
            _, p_sw_bc = stats.shapiro(x_boxcox)
        else:
            _, p_sw_bc = stats.shapiro(
                pd.Series(x_boxcox).sample(5000, random_state=42)
            )
        _, p_dag_bc = stats.normaltest(x_boxcox)

        # 3. Tests après l'approche Yeo-Johnson
        if len(x_yeojohnson) <= 5000:
            _, p_sw_yj = stats.shapiro(x_yeojohnson)
        else:
            _, p_sw_yj = stats.shapiro(
                pd.Series(x_yeojohnson).sample(5000, random_state=42)
            )
        _, p_dag_yj = stats.normaltest(x_yeojohnson)

        # Écriture des résultats textuels
        f_out.write(f"--- VARIABLE ANALYSÉE : {var} ---\n")
        f_out.write(
            f"   * ÉTAT INITIAL : Shapiro-Wilk p = {p_sw_init:.4e} | D'Agostino p = {p_dag_init:.4e}\n"
        )
        f_out.write(
            f"   * BOX-COX (λ = {lmbda_bc:.3f}) : Shapiro-Wilk p = {p_sw_bc:.4e} | D'Agostino p = {p_dag_bc:.4e}\n"
        )
        f_out.write(
            f"   * YEO-JOHNSON (λ = {lmbda_yj:.3f}) : Shapiro-Wilk p = {p_sw_yj:.4e} | D'Agostino p = {p_dag_yj:.4e}\n\n"
        )

        fig, axes = plt.subplots(3, 2, figsize=(20, 14))

        # LIGNE 1 : ÉTAT INITIAL DE RÉFÉRENCE
        # 1. Distribution Initiale brute
        sns.histplot(
            x_initial,
            kde=True,
            stat="density",
            color="#9467bd",
            alpha=0.4,
            ax=axes[0, 0],
            edgecolor="white",
        )
        axes[0, 0].set_title(
            "Distribution Brute initiale (Asymétrique)", fontweight="bold"
        )
        axes[0, 0].set_xlabel(f"{var} (Valeurs brutes)")

        # QQ-Plot Initial distribution asymetrique
        stats.probplot(x_initial, dist="norm", plot=axes[0, 1])
        axes[0, 1].get_lines()[0].set_color("#9467bd")  # Points en violet
        axes[0, 1].get_lines()[0].set_alpha(0.4)
        axes[0, 1].get_lines()[1].set_color("black")  # Ligne idéale
        axes[0, 1].set_title(
            f"QQ-Plot initial de {var}", fontweight="bold"
        )

        # LIGNE 2 : L'APPROCHE DE NORMALITE BOX-COX 
        # Distribution Box-Cox 
        sns.histplot(
            x_boxcox,
            kde=True,
            stat="density",
            color="#1f77b4",
            alpha=0.4,
            ax=axes[1, 0],
            edgecolor="white",
        )
        axes[1, 0].set_title(
            f"Distribution après Box-Cox (λ = {lmbda_bc:.2f})",
            fontweight="bold",
        )
        axes[1, 0].set_xlabel(f"{var} transformée")

        # 4. QQ-Plot Box-Cox 
        stats.probplot(x_boxcox, dist="norm", plot=axes[1, 1])
        axes[1, 1].get_lines()[0].set_color("#1f77b4")  # Points en bleu
        axes[1, 1].get_lines()[0].set_alpha(0.4)
        axes[1, 1].get_lines()[1].set_color("black")
        axes[1, 1].set_title(
            "QQ-Plot de l'Ajustement Box-Cox", fontweight="bold"
        )

        # LIGNE 3 : L'APPROCHE DE NORMALITE YEO-JOHNSON
        # Distribution Yeo-Johnson 
        sns.histplot(
            x_yeojohnson,
            kde=True,
            stat="density",
            color="#2ca02c",
            alpha=0.4,
            ax=axes[2, 0],
            edgecolor="white",
        )
        axes[2, 0].set_title(
            f"Distribution après Yeo-Johnson (λ = {lmbda_yj:.2f})",
            fontweight="bold",
        )
        axes[2, 0].set_xlabel(f"{var} transformée")

        # 6. QQ-Plot Yeo-Johnson
        stats.probplot(x_yeojohnson, dist="norm", plot=axes[2, 1])
        axes[2, 1].get_lines()[0].set_color("#2ca02c")  # Points en vert
        axes[2, 1].get_lines()[0].set_alpha(0.4)
        axes[2, 1].get_lines()[1].set_color("black")
        axes[2, 1].set_title(
            "QQ-Plot de l'Ajustement Yeo-Johnson", fontweight="bold"
        )

    
        for i in range(3):
            axes[i, 1].set_xlabel("Quantiles Théoriques")
            axes[i, 1].set_ylabel("Quantiles Observés")

        # Titre du graphique
        plt.suptitle(
            f"Comparaison_Box-Cox_VS_Yeo-Johnson pour la Variable : {var}\n",
            fontsize=13,
            fontweight="bold",
            y=0.98,
            x=0.5,
            ha="center",
        )

        # Sauvegarde sécurisée du tableau de bord complet
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(
            f"statviz/Normalisation/Comparaison_Box-Cox_VS_Yeo-Johnson_{var}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
