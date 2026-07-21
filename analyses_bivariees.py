import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Configuration esthétique globale pour le Data Storytelling
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9
})


os.makedirs("statviz", exist_ok=True)
os.makedirs("statviz/Analyses_Bivariees/", exist_ok=True)

df = pd.read_csv("dataset_Survie_EDS_2018.csv")

# Listes officielles exhaustives des variables du protocole bivarié
vars_quantitatives = [
    "AgeMereActuel", 
    "BirthInterval", 
    "NombreVisitesPrenatales", 
    "AgePremierAccouchement", 
    "RangNaissance"
]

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

# Dictionnaire de correspondance exhaustif pour l'affichage des analyses bivariées
libelles_mapping = {
    "StatutCensure": {
        0: "Toujours Allaité (Censuré)", 
        1: "Sevrage Terminé (Événement)"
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
        1: "En union / Mariée", 
        2: "Veuve/Divorcée/Séparée"
    },
    "TypeNaissance": {
        0: "Unique", 
        1: "Jumeau / Naissance Multiple"
    },
    "InitiationAllaitement": {
        0: "< 1 heure (Précoce)", 
        1: "1 à 24 heures (Tardive)", 
        2: "> 24 heures (Très tardive)",
        99: "Inconnu"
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
        0: "Aucune instruction", 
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
        10: "Domicile répondante", 
        11: "Autre Domicile", 
        12: "Accoucheuse Traditionnelle", 
        21: "Hôpital Public", 
        22: "CSI / CMA Public", 
        23: "Autre Public", 
        26: "Confessionnel / Subventionné", 
        31: "Clinique Privée Médicale", 
        32: "Autre Privé", 
        41: "Structure ONG",
        96: "Autre lieu",
        99: "Inconnu"
    },
    "AccouchementCesar": {
        0: "Voie Basse", 
        1: "Césarienne",
        99: "Inconnu"
    },
    "TravailActuelMere": {
        0: "Sans emploi", 
        1: "Employée / En activité"
    },
    "AssuranceMaladie": {
        0: "Non assurée", 
        1: "Assurée"
    },
    "ReligionFemme": {
        1: "Catholique", 
        2: "Protestante", 
        3: "Autre Chrétienne", 
        4: "Musulmane", 
        5: "Animiste / Autre / Sans"
    },
    "ProfessionFemme": {
        0: "Ne travaille pas", 
        1: "Cadres / Prof. Libérales", 
        2: "Employés de bureau", 
        3: "Commerce / Vente", 
        4: "Agriculture Indépendante", 
        5: "Agriculture Salariée", 
        6: "Domestique", 
        7: "Services", 
        8: "Manuel qualifié", 
        9: "Manuel non qualifié", 
        99: "Inconnu"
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

# Fonction mathématique pour calculer le V de Cramer
def calculer_cramer_v(confusion_matrix):
    chi2 = stats.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    r, k = confusion_matrix.shape
    if n == 0 or min(r, k) <= 1:
        return 0
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))

# Ouverture du rapport textuel bivarié global en UTF-8
with open("statdesc/Rapport_Analyses_Bivariees_Classiques.txt", "w", encoding="utf-8") as f_out:

    # CROISEMENT 1 : VARIABLES CATÉGORIELLES VS STATUTCENSURE (CHI2 & CRAMER)
    f_out.write(" ÉTUDE DES COVARIABLES CATÉGORIELLES VS STATUT DE CENSURE \n")
    
    for var in vars_categorielles:
        table_contingence = pd.crosstab(df[var], df["StatutCensure"])
        chi2, p_chi2, _, _ = stats.chi2_contingency(table_contingence)
        v_cramer = calculer_cramer_v(table_contingence)
        
        f_out.write(f"Variable : {var} vs StatutCensure\n")
        f_out.write(f"   -> Chi-deux = {chi2:.2f} | p-value = {p_chi2:.4e} | V de Cramer = {v_cramer:.4f}\n")
        f_out.write(f"   -> Conclusion : " + ("Significatif (p < 0.05)" if p_chi2 < 0.05 else "Non significatif") + "\n\n")
        
        # Graphique Storytelling : Barres empilées à 100%
        table_prop = pd.crosstab(df[var], df["StatutCensure"], normalize='index') * 100
        table_prop.index = table_prop.index.map(libelles_mapping[var])
        table_prop = table_prop.rename(columns=libelles_mapping["StatutCensure"])
        
        fig, ax = plt.subplots(figsize=(8, 5))
        table_prop.plot(kind="bar", stacked=True, color=["#9467bd", "#ff7f0e"], ax=ax, width=0.45, edgecolor="none")
        
        # Ajout des étiquettes de pourcentage
        for p in ax.patches:
            width, height = p.get_width(), p.get_height()
            if height > 5:
                x, y = p.get_xy()
                ax.text(x + width/2, y + height/2, f"{height:.1f}%", ha="center", va="center", fontweight="bold", color="white", fontsize=9)
                
        ax.set_title(f"Profil de l'allaitement (Sevrage vs Censure) selon : {var}", fontweight="bold", pad=15, loc="center")
        fig.text(0.5, 0.92, f"Chi2 p-value = {p_chi2:.3e} | V de Cramer = {v_cramer:.4f}", ha="center", color="gray", fontsize=10)
        ax.set_xlabel(f"Modalités de {var}")
        ax.set_ylabel("Proportion (%)")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=True)
        plt.xticks(rotation=20, ha="right")
        
        plt.tight_layout()
        plt.savefig(f"statviz/Analyses_Bivariees/Biv_Categorielles_vs_Censure_{var}.png", dpi=300, bbox_inches="tight")
        plt.close()

    # CROISEMENT 2 : VARIABLES CATÉGORIELLES VS TEMPSSURVIE (KRUSKAL-WALLIS)
    f_out.write("\n ÉTUDE DES COVARIABLES CATÉGORIELLES VS TEMPS DE SURVIE \n")
    
    for var in vars_categorielles:
        groupes_temps = [group["TempsSurvie"].values for _, group in df.groupby(var)]
        stat_kw, p_kw = stats.kruskal(*groupes_temps)
        
        f_out.write(f"Variable : TempsSurvie selon {var}\n")
        f_out.write(f" - Test de Kruskal-Wallis : H-Stat = {stat_kw:.2f} | p-value = {p_kw:.4e}\n")
        f_out.write(f" - Conclusion : " + ("Significatif" if p_kw < 0.05 else "Non significatif") + "\n\n")
        
        # Boxplots paralleles
        df_temp_box = df[[var, "TempsSurvie"]].copy()
        df_temp_box[var] = df_temp_box[var].map(libelles_mapping[var])
        
        fig, ax = plt.subplots(figsize=(8, 5.5))
        sns.boxplot(data=df_temp_box, x=var, y="TempsSurvie", ax=ax, color="#1f77b4", width=0.4, showmeans=True,
                    meanprops={"marker":"o", "markerfacecolor":"white", "markeredgecolor":"black", "markersize":5})
        
        ax.set_title(f"Variabilité de la durée d'allaitement selon : {var}", fontweight="bold", pad=15, loc="center")
        fig.text(0.5, 0.92, f"Test de Kruskal-Wallis : p-value = {p_kw:.3e} | Le point blanc indique la moyenne", ha="center", color="gray", fontsize=10)
        ax.set_xlabel(f"Modalités de {var}")
        ax.set_ylabel("Durée de l'allaitement (en mois)")
        plt.xticks(rotation=20, ha="right")
        
        plt.tight_layout()
        plt.savefig(f"statviz/Analyses_Bivariees/Biv_Categorielles_vs_Temps_{var}.png", dpi=300, bbox_inches="tight")
        plt.close()

    # CROISEMENT 3 : VARIABLES QUANTITATIVES VS TEMPSSURVIE (SPEARMAN)
    f_out.write("\n ÉTUDE DES COVARIABLES QUANTITATIVES VS TEMPS DE SURVIE \n")
    
    for var in vars_quantitatives:
        rho_spearman, p_spearman = stats.spearmanr(df[var], df["TempsSurvie"])
        
        f_out.write(f"Variable : TempsSurvie vs {var}\n")
        f_out.write(f"   -> Coefficient de Spearman (rho) : {rho_spearman:.4f} | p-value = {p_spearman:.4e}\n\n")
        
        # Graphique Storytelling : Nuage de points avec régression
        fig, ax = plt.subplots(figsize=(8, 5.5))
        sns.scatterplot(data=df, x=var, y="TempsSurvie", hue="StatutCensure", palette={0: "#9467bd", 1: "#ff7f0e"}, alpha=0.4, ax=ax, edgecolor="none")
        sns.regplot(data=df, x=var, y="TempsSurvie", scatter=False, ax=ax, color="#d62728", line_kws={"linewidth": 2})
        
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles, ["Toujours Allaité", "Sevrage Terminé"], title="Statut de l'enfant", loc="upper right")
        
        ax.set_title(f"Analyse de la tendance entre : TempsSurvie et {var}", fontweight="bold", pad=15, loc="center")
        fig.text(0.5, 0.92, f"Corrélation de Spearman (rho) = {rho_spearman:.3f} | p-value = {p_spearman:.3e}", ha="center", color="gray", fontsize=10)
        ax.set_xlabel(f"Variable Continue : {var}")
        ax.set_ylabel("Durée cumulée d'allaitement (mois)")
        
        plt.tight_layout()
        plt.savefig(f"statviz/Analyses_Bivariees/Biv_Numeriques_vs_Temps_{var}.png", dpi=300, bbox_inches="tight")
        plt.close()

        # SECTION D : COLINEARITÉ GLOBALE - MATRICE DE CORRÉLATION & VIF
        f_out.write(
            "\n MATRICE DE CORRÉLATION BIVARIÉE & VIF \n"
        )

        # 4.1 Préparation et encodage complet des variables
        df_vif_prep = df[vars_quantitatives + vars_categorielles].copy()
        df_vif_encoded = df_vif_prep.replace([np.inf, -np.inf], np.nan)

        # Supprimer définitivement toutes les lignes contenant des NaN résiduels (Listwise Deletion)
        df_vif_encoded = df_vif_encoded.dropna()

        # Supprimer de sécurité les colonnes constantes qui n'ont aucune variance 
        # car une division par 0 sous-jacente crée des infinis lors de l'OLS
        df_vif_encoded = df_vif_encoded.loc[:, df_vif_encoded.var() > 0.001]

        # Réinitialisation de l'index pour garantir la cohérence de la boucle numérique
        df_vif_encoded = df_vif_encoded.reset_index(drop=True)

        # 4.2 Calcul de la Matrice de Corrélation de Pearson
        # Utile pour documenter l'association linéaire bivariée de toutes les dimensions
        matrice_corr_globale = df_vif_encoded.corr(method="pearson")

        f_out.write(
            "Matrice de corrélation linéaire bivariée de Pearson (Extrait des fortes liaisons > 0.4) :\n"
        )
        # Isoler et lister uniquement les couples fortement corrélés
        corr_stack = (
            matrice_corr_globale.abs().unstack().sort_values(ascending=False)
        )
        corr_fortes = corr_stack[
            (corr_stack > 0.4) & (corr_stack < 1.0)
        ].drop_duplicates()

        if not corr_fortes.empty:
            f_out.write(corr_fortes.to_string())
        else:
            f_out.write("Aucune liaison bivariée linéaire forte (> 0.4) détectée.\n")
        f_out.write("\n\n")

        # Heatmap des corrélations globales
        fig, ax = plt.subplots(figsize=(12, 10))
        # Masque pour masquer la partie supérieure symétrique de la heatmap
        mask_triangle = np.triu(np.ones_like(matrice_corr_globale, dtype=bool))

        sns.heatmap(
            matrice_corr_globale,
            mask=mask_triangle,
            cmap="RdBu_r",
            vmax=1,
            vmin=-1,
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.7, "label": "Coefficient de Pearson (r)"},
            ax=ax,
        )

        ax.set_title(
            "Heatmap des corrélations linéaires entre les caractéristiques",
            fontweight="bold",
            pad=20,
            loc="center",
        )
        fig.text(
            0.5,
            0.94,
            "Analyse bivariée de Pearson : l'absence de zones bleu foncé ou rouge foncé valide la structure",
            ha="center",
            color="gray",
            fontsize=10,
        )
        plt.xticks(rotation=45, ha="right")

        plt.tight_layout()
        plt.savefig(
            "statviz/Analyses_Bivariees/Biv_Global_Heatmap_Correlation.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 4.3 CALCUL MULTIVARIÉ DU VIF (Variance Inflation Factor)
        # Ajout obligatoire de la constante d'interception pour l'algorithme statsmodels
        df_vif_encoded["Intercept"] = 1.0

        vif_data = pd.DataFrame()
        vif_data["Variable"] = df_vif_encoded.columns

        vif_data["VIF"] = [
            variance_inflation_factor(df_vif_encoded.values, i)
            for i in range(df_vif_encoded.shape[1])
        ]

        # Retirer l'intercept du rapport final
        vif_data = vif_data[vif_data["Variable"] != "Intercept"].reset_index(
            drop=True
        )

        f_out.write("Résultats détaillés du VIF par variable et modalité :\n")
        f_out.write(vif_data.to_string(index=False))
        f_out.write("\n\n")

        # Analyse et décision automatique basée sur les seuils académiques
        max_vif_val = vif_data["VIF"].max()
        if max_vif_val < 5.0:
            decision_vif = "VALIDÉE (Pas de colinéarité critique, tous les VIF sont strictement inférieurs à 5)"
        else:
            decision_vif = "ATTENTION (Présence de colinéarité élevée > 5, certaines modalités partagent de la variance)"

        f_out.write(
            f"Conclusion du diagnostic de colinéarité : {decision_vif} | VIF maximum observé = {max_vif_val:.2f}\n"
        )

# Enregistrement des tables au format CSV de sauvegarde du projet
vif_data.to_csv("statdescTableau_Diagnostic_VIF.csv", index=False)
matrice_corr_globale.to_csv(
    "statdesc/Tableau_Matrice_Correlation_Pearson.csv"
)
