#!/usr/bin/env python
# coding: utf-8

# In[17]:


from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pandas as pd
import numpy as np
import re


# In[18]:


# 1. FONCTION POUR PRÉPARER LES DONNÉES D'ENTRAÎNEMENT (CORRIGÉE)
def preparer_donnees_entrainement():
    """
    Prépare un jeu de données d'entraînement complet basé sur vos données
    """
    data_entrainement = {
        'identifiant': [
            # FEMALES - Prénoms féminins (35 exemples)
            'alice.ndericimpaye', 'aline.nduwimana', 'albine.manirakiza',
            'jacqueline.niyokwizera', 'marie.nishimwe', 'rachel.butoyi',
            'venancia.haburuvugo', 'belie.nahimana', 'betty.nimbona',
            'cecile.bandyabaseka', 'denise.bucumi', 'emerita.ntirampeba',
            'lydia.icitegetse', 'peratte.ntezimana', 'racherie.niyibigira',
            'renilde.irankunda', 'sifora.nimbona', 'anasitasie.tangishaka',
            'ancila.ntakirutimana', 'angela.sinzumusi', 'angele.ndayisaba',
            'celenie.nibitanga', 'dalie.bapfekurera', 'annociatte.hakizimana',
            'clementine.tuyishimire', 'eugenie.gakobwa', 'gloriose.ndayiragije',
            'jeannine.tuyisenge', 'josephine.harimeshi', 'melanie.minani',
            'pelousse.ntirampeba', 'emmanueline.sindikubwabo', 'christine.kayobera',
            'solange.irakoze', 'perpetue.ndayikeza',
            
            # MALES - Prénoms masculins (35 exemples)
            'albert.nderambizi', 'alex.ndayishimiye', 'augustin.niyirera',
            'richard.ndikumana', 'thomas.bukuru', 'anastase.irankunda',
            'andre.niyirema', 'asiel.nyandwi', 'augistin.ngendakumana',
            'celestin.nizeyimana', 'chadrack.hagabimana', 'charles.njebarikanuye',
            'christophe.matata', 'cyriaque.irakoze', 'edouard.havyarimana',
            'etienne.ndagijimana', 'godatine.mpozemenshi', 'jean.ndikumana',
            'jonathan.bikorimana', 'julias.nimbona', 'juvenal.ntahomvukiye',
            'salvator.ngirimana', 'saveri.nyabenda', 'severin.sahinkuye',
            'sylvain.niyonkuru', 'therance.miburo', 'andreya.ndabanitse',
            'dieu.hakizimana', 'anatole.ngendakumana', 'anicet.bukuru',
            'antoine.hatungimana', 'athanase.ntiharirizwa', 'audace.bangurambona',
            'benie.ngendakumana', 'bosco.bambarayontazi'
        ],
        'genre': [
            # FEMALES (35 exemples)
            'Female', 'Female', 'Female', 'Female', 'Female', 'Female', 'Female',
            'Female', 'Female', 'Female', 'Female', 'Female', 'Female', 'Female',
            'Female', 'Female', 'Female', 'Female', 'Female', 'Female', 'Female',
            'Female', 'Female', 'Female', 'Female', 'Female', 'Female', 'Female',
            'Female', 'Female', 'Female', 'Female', 'Female', 'Female', 'Female',
            
            # MALES (35 exemples)
            'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male',
            'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male',
            'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male',
            'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male', 'Male'
        ]
    }
    return pd.DataFrame(data_entrainement)

# 2. FONCTION POUR ENTRÂINER LE MODÈLE
def entrainer_modele_genre():
    """
    Entraîne un modèle simple pour détecter le genre
    """
    df_entrainement = preparer_donnees_entrainement()
    
    print(f"Données d'entraînement : {len(df_entrainement)} exemples")
    print(f"Femmes : {len(df_entrainement[df_entrainement['genre'] == 'Female'])}")
    print(f"Hommes : {len(df_entrainement[df_entrainement['genre'] == 'Male'])}")
    
    # Vectoriser les identifiants (utilisation de caractères et n-grammes)
    vectorizer = CountVectorizer(analyzer='char', ngram_range=(2, 4), lowercase=True)
    X = vectorizer.fit_transform(df_entrainement['identifiant'])
    y = df_entrainement['genre']
    
    print(f"Features créées : {X.shape[1]} n-grammes")
    
    # Entraîner le modèle
    modele = MultinomialNB()
    modele.fit(X, y)
    
    # Évaluation rapide sur les données d'entraînement
    accuracy = modele.score(X, y)
    print(f"Accuracy sur données d'entraînement : {accuracy:.3f}")
    
    return modele, vectorizer

# 3. FONCTION DE PRÉDICTION
def predire_genre_ml(identifiant):
    """
    Prédit le genre avec le modèle ML
    """
    try:
        X_test = vectorizer.transform([str(identifiant)])
        prediction = modele.predict(X_test)[0]
        probabilites = modele.predict_proba(X_test)[0]
        confiance = max(probabilites)
        
        # Retourner la prédiction avec un niveau de confiance
        return prediction, round(confiance, 3)
    except Exception as e:
        return 'Inconnu', 0.0

# 4. INITIALISATION DU MODÈLE
print("=== ENTRAÎNEMENT DU MODÈLE ===")
modele, vectorizer = entrainer_modele_genre()
print("✓ Modèle entraîné avec succès!\n")

# 5. TEST AVEC VOS DONNÉES RÉELLES
print("=== TESTS AVEC VOS DONNÉES ===")

# Création d'un DataFrame de test avec vos données
donnees_test = [
    '13.minani', 'agricole5.nimbona', 'albert1.nderambizi', 'albine2.manirakiza',
    'alex11.ndayishimiye', 'alex2.bavuma', 'alex6.ndayishimiye', 'alexis34.ndereyimana',
    'alice2.ndericimpaye', 'aline161.nduwimana', 'aline242.nshimirimana',
    'anasitasie10.tangishaka', 'anastase1.irankunda', 'ancila1.ntakirutimana',
    'andre5.niyirema', 'andreya2.ndabanitse', 'angela1.sinzumusi', 'angele10.ndayisaba',
    'asiel2.nyandwi', 'augistin2.ngendakumana', 'augustin1.niyirera'
]

df_test = pd.DataFrame({'ID_Column': donnees_test})

# Application des prédictions
resultats = []
for identifiant in df_test['ID_Column']:
    prediction, confiance = predire_genre_ml(identifiant)
    resultats.append({
        'ID': identifiant,
        'Genre_Predit': prediction,
        'Confiance': confiance
    })

# Création du DataFrame des résultats
df_resultats = pd.DataFrame(resultats)
print(df_resultats.to_string(index=False))

# 6. STATISTIQUES DES PRÉDICTIONS
print("\n=== STATISTIQUES ===")
print(f"Total des prédictions : {len(df_resultats)}")
print(f"Female : {len(df_resultats[df_resultats['Genre_Predit'] == 'Female'])}")
print(f"Male : {len(df_resultats[df_resultats['Genre_Predit'] == 'Male'])}")
print(f"Inconnu : {len(df_resultats[df_resultats['Genre_Predit'] == 'Inconnu'])}")
print(f"Confiance moyenne : {df_resultats['Confiance'].mean():.3f}")

# 7. FONCTION POUR APPLIQUER SUR VOTRE VRAI DATAFRAME
def appliquer_modele_dataframe(df, colonne_id='ID_Column'):
    """
    Applique le modèle ML à un DataFrame complet
    """
    if colonne_id not in df.columns:
        print(f"❌ Colonne '{colonne_id}' non trouvée. Colonnes disponibles : {df.columns.tolist()}")
        return df
    
    predictions = []
    confiances = []
    
    for identifiant in df[colonne_id]:
        prediction, confiance = predire_genre_ml(identifiant)
        predictions.append(prediction)
        confiances.append(confiance)
    
    df['Genre_ML'] = predictions
    df['Confiance_ML'] = confiances
    
    print(f"✓ Prédictions appliquées à {len(df)} lignes")
    return df

# 8. TEST DE NOUVEAUX IDENTIFIANTS
def tester_nouveaux_identifiants():
    """
    Fonction pour tester rapidement de nouveaux identifiants
    """
    print("\n=== TEST RAPIDE ===")
    test_ids = [
        'jean25.bizimana',
        'marieclaire.niyonsaba', 
        'pascal.ishimwe',
        'annick.mukandoli'
    ]
    
    for test_id in test_ids:
        genre, confiance = predire_genre_ml(test_id)
        print(f"{test_id:30} → {genre:6} (confiance: {confiance:.3f})")

# Exécuter le test
tester_nouveaux_identifiants()



# In[19]:


# 9. EXEMPLE D'UTILISATION AVEC VOTRE VRAI DATAFRAME
print("\n=== INSTRUCTIONS POUR VOTRE DATAFRAME RÉEL ===")

# Pour utiliser avec votre vrai DataFrame :
df = pd.read_excel('Database.xlsx')


# In[20]:


print(df)


# In[21]:


# 2. Appliquez le modèle :
df_avec_genre = appliquer_modele_dataframe(df, 'UMVA ID')


# In[22]:


# 3. Affichez les résultats :
print(df_avec_genre[['UMVA ID', 'Genre_ML', 'Confiance_ML']].head(20))


# In[23]:


# 4. Sauvegardez :
df_avec_genre.to_excel('donnees_avec_genre_ml.xlsx', index=False)

