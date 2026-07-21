import os
import numpy as np
import pandas as pd

# Chargement du fichier Enfants (KR) de l'EDS Cameroun 2018
dfraw = pd.read_csv("CMKR71FL.csv", low_memory=False)
dfraw.columns = dfraw.columns.str.upper()

# Population cible stricte : Nourrissons vivants (B5 == 1) âgés de 0 à 5 mois révolus
dftarget = dfraw[(dfraw["B19"] <= 5) & (dfraw["B5"] == 1)].copy()

# Remplacement initial des codes d'absence de réponse/inconnus par de vrais NaN
# Note : On exclut structurellement M4, V404 et M34 de ce nettoyage brut pour préserver leurs codes
codesinconnus = [99, 98, 97, "99", "98", "97", "9", "NA", "na", " ", ""]
for col in dftarget.columns:
    if col not in ["M4", "V404", "M34"]:
        dftarget[col] = dftarget[col].replace(codesinconnus, np.nan)

# Calcul du poids de sondage national normalisé (Standard DHS)
dftarget["POIDSNORMALISE"] = pd.to_numeric(dftarget["V005"]) / 1000000

# Âge continu en mois (Évite le biais d'arrondi et le plantage mathématique à 0)
dftarget["AGEMOISCONTINU"] = pd.to_numeric(dftarget["V008"]) - pd.to_numeric(dftarget["B3"])

# Plancher de sécurité de 1 jour (0.03 mois) pour éviter le temps zéro ou négatif
dftarget["AGEMOISCONTINU"] = dftarget["AGEMOISCONTINU"].apply(lambda x: 0.03 if x <= 0 else x)

# Capture exhaustive de la co-alimentation des dernières 24 heures (Normes OMS / DHS)
varsliquides = ["V409", "V409A", "V410", "V410A", "V411", "V411A", "V412", "V413"]
varssolides = [col for col in dftarget.columns if col.startswith("V414")]
varscoalimentationtotale = varsliquides + varssolides

dftarget["ARECUAUTRECHOSE"] = 0

for col in varscoalimentationtotale:
    if col in dftarget.columns:
        consonum = pd.to_numeric(dftarget[col], errors="coerce").fillna(0)
        # Dans le standard DHS, un code entre 1 et 7 atteste de la consommation d'un aliment
        dftarget.loc[(consonum >= 1) & (consonum <= 7), "ARECUAUTRECHOSE"] = 1

# Conversion numérique de sécurité pour les variables clés de décision
dftarget["V404NUM"] = pd.to_numeric(dftarget["V404"], errors="coerce").fillna(0)
dftarget["M4NUM"] = pd.to_numeric(dftarget["M4"], errors="coerce").fillna(0)

# Matrice de décision du statut actuel de survie (Current Status Data)
dftarget["STATUTCENSURE"] = np.nan
dftarget["TEMPSSURVIE"] = dftarget["AGEMOISCONTINU"]

# Cas 1 : L'enfant n'a jamais été allaité au sein (M4 == 94 ou M4 == 96)
# Événement immédiat (StatutCensure = 1), temps de survie minimal fixé à 0.01 mois (~8 heures)
maskcas1 = dftarget["M4NUM"].isin([94, 96])
dftarget.loc[maskcas1, "STATUTCENSURE"] = 1
dftarget.loc[maskcas1, "TEMPSSURVIE"] = 0.01

# Cas 2 : L'allaitement au sein est totalement sevré / arrêté à l'enquête (V404 == 0)
# Événement survenu (StatutCensure = 1), Temps = Âge précis à l'enquête
maskcas2 = (dftarget["STATUTCENSURE"].isna()) & (dftarget["V404NUM"] == 0)
dftarget.loc[maskcas2, "STATUTCENSURE"] = 1

# Cas 3 : Allaité actuellement mais rupture de l'AME constatée hier (ARECUAUTRECHOSE == 1)
# Événement survenu (StatutCensure = 1), Temps = Âge précis à l'enquête
maskcas3 = (dftarget["STATUTCENSURE"].isna()) & (dftarget["V404NUM"] == 1) & (dftarget["ARECUAUTRECHOSE"] == 1)
dftarget.loc[maskcas3, "STATUTCENSURE"] = 1

# Cas 4 : Allaité actuellement et aucun autre aliment reçu hier (AME Strict en cours)
# Donnée censurée à droite (StatutCensure = 0), Temps = Âge précis à l'enquête
maskcas4 = (dftarget["STATUTCENSURE"].isna()) & (dftarget["V404NUM"] == 1) & (dftarget["ARECUAUTRECHOSE"] == 0)
dftarget.loc[maskcas4, "STATUTCENSURE"] = 0

# Cas 5 : Sécurité résiduelle (Par précaution méthodologique)
maskcas5 = dftarget["STATUTCENSURE"].isna()
dftarget.loc[maskcas5, "STATUTCENSURE"] = 1

# Alignement structurel du rang de naissance (Vérification B12 vers BORD)
if "BORD" not in dftarget.columns and "B12" in dftarget.columns:
    dftarget["BORD"] = dftarget["B12"]

# Correction critique : Nettoyage de l'Initiation à l'Allaitement (Variable M34)
# Évite que les codes de structure de santé issus d'autres questions ne polluent la variable
dftarget["M34NUM"] = pd.to_numeric(dftarget["M34"], errors="coerce")
# Dans le standard DHS : 0 = Immédiat (<1h), 1 = Tardif (>=1h), 2+ jours ou 99 = Inconnu
dftarget["M34_CLEAN"] = dftarget["M34NUM"].apply(lambda x: x if x in [0, 1] else 99)

# Catégorisation explicite Inconnu (Code 99) pour les variables médicales sensibles
# Évite le biais d'imputation artificielle par le mode qui écrase la variance réelle
varscomportementales = ["M15", "M17"]
for var in varscomportementales:
    if var in dftarget.columns:
        dftarget[var] = pd.to_numeric(dftarget[var], errors="coerce")
        dftarget[var] = dftarget[var].fillna(99).astype(int)

# Préservation des valeurs manquantes (NaN) sur le reste des covariables socio-économiques
# Permet une Listwise Deletion propre et transparente lors de l'ajustement du modèle de Cox
# Note : Suppression de V201 (NombreNaissancesVivantes) pour éliminer la colinéarité parfaite avec BORD
varsautres = [
    "V001", "V002", "V023", "V012", "V013", "V502", "B0", "V024", "M14", "B11",
    "V025", "V106", "V190", "B4", "V212", "V481", "V130", "V717", 
    "BORD", "V157", "V158", "V159", "V714"
]

for var in varsautres:
    if var in dftarget.columns:
        dftarget[var] = pd.to_numeric(dftarget[var], errors="coerce")

# Correspondance finale stricte (Zéro underscore dans les noms finaux des variables)
mappingfinal = {
    "CASEID": "IDEnfant", "V001": "IdentifiantGrappe", "V002": "NumeroMenage",
    "POIDSNORMALISE": "PoidsSondage", "V023": "StrateSondage", "TEMPSSURVIE": "TempsSurvie",
    "STATUTCENSURE": "StatutCensure", "V012": "AgeMereActuel", "V013": "GroupeAgeMere",
    "V502": "StatutMatrimonial", "B0": "TypeNaissance", "B11": "BirthInterval",
    "M34_CLEAN": "InitiationAllaitement", "V024": "Region", "V025": "MilieuResidence",
    "V106": "NiveauEducation", "V190": "IndiceRichesse", "B4": "SexeEnfant",
    "M14": "NombreVisitesPrenatales", "M15": "LieuAccouchement", "M17": "AccouchementCesar",
    "V714": "TravailActuelMere", "V212": "AgePremierAccouchement", "V481": "AssuranceMaladie",
    "V130": "ReligionFemme", "V717": "ProfessionFemme", "BORD": "RangNaissance",
    "V157": "FrequenceLeclureJournaux", "V158": "FrequenceEcouteRadio", "V159": "FrequenceVisionnageTV"
}

dffinal = dftarget[[col for col in mappingfinal.keys() if col in dftarget.columns]].rename(columns=mappingfinal)

# Transtypage final impératif pour sécuriser les formats
dffinal["TempsSurvie"] = pd.to_numeric(dffinal["TempsSurvie"]).astype(float)
dffinal["StatutCensure"] = dffinal["StatutCensure"].astype(int)

# Affichage du bilan de l'échantillon national généré
print("Bilan de l'échantillon de preprocessing finalisé :")
print(f"Jamais allaités (Cas 1) : {maskcas1.sum()}")
print(f"Totalement sevrés (Cas 2) : {maskcas2.sum()}")
print(f"Allaités avec coalimentation (Cas 3) : {maskcas3.sum()}")
print(f"Allaités exclusifs stricts (Cas 4) : {maskcas4.sum()}")
print(f"Sécurité résiduelle (Cas 5) : {maskcas5.sum()}")
print(f"Total des nourrissons inclus : {len(dffinal)}")

# Exportation finale du jeu de données nettoyé
dffinal.to_csv("dataset_Survie_EDS_2018.csv", index=False)
print("Fichier de preprocessing 'dataset_Survie_EDS_2018.csv' nettoye et prêt.")
