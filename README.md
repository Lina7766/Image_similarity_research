# Recherche d’images par similarité visuelle

Projet académique de recherche d’images par contenu, utilisant le jeu de données Caltech-101. L’objectif est de retrouver les images les plus proches d’une image de requête à partir de leurs caractéristiques visuelles.

## État du projet

L’application Streamlit utilise les signatures d’image MobileCLIP pour retrouver les trois images les plus similaires à la photo importée. Les notebooks détaillent et évaluent le pipeline HSV + LBP du cahier des charges.

L’indexation des signatures constitue la phase d’apprentissage du pipeline classique. MobileCLIP est préentraîné et calcule les signatures utilisées par l’application.

## Lancer l’application Streamlit

Depuis la racine du projet, dans ton environnement Python :

```powershell
python -m pip install -r requirements.txt
python build_index.py --semantic
python -m streamlit run app.py
```

Extrais d’abord Caltech-101 dans `data/101_ObjectCategories/`. La commande `--semantic` télécharge le [modèle MobileCLIP-S0 au format ONNX](https://huggingface.co/Xenova/mobileclip_s0) et indexe la galerie une fois sur CPU. Les recherches suivantes s’exécutent en local. L’application et les scripts fonctionnent sans Jupyter.

Importe n’importe quelle photo JPEG, PNG ou WebP (10 Mo maximum). Pour une image transparente, l’application retire les marges et remplace la transparence restante par du gris neutre. La recherche renvoie les trois plus proches parmi les images de Caltech-101, y compris pour un sujet absent de la galerie.

## Résultats de la recherche

Sur 505 photos de test réparties sur les 101 catégories de Caltech-101, **89,0 %** des trois premiers résultats avaient la même catégorie que la photo de requête avec MobileCLIP, contre **34,1 %** avec HSV + LBP + HOG. Les photos de test étaient exclues de la galerie utilisée pour cette comparaison.

## Jeu de données

Télécharger [Caltech-101 depuis CaltechDATA](https://data.caltech.edu/records/mzrjq-6wc02), puis extraire `101_ObjectCategories.tar.gz` depuis l’archive téléchargée et placer le dossier `101_ObjectCategories` ainsi :

```text
Project_image_similarity_search/
├── app.py
├── build_index.py
├── image_search.py
├── requirements.txt
├── notebooks/
│   ├── 00_projet_complet.ipynb
│   ├── 01_exploration_caltech101.ipynb
│   ├── 02_pretraitement.ipynb
│   ├── 03_extraction_caracteristiques.ipynb
│   ├── 04_comparaison_images.ipynb
│   ├── 05_indexation_caltech101.ipynb
│   ├── 06_recherche_images.ipynb
│   └── 07_evaluation.ipynb
└── data/
    └── 101_ObjectCategories/
        ├── airplanes/
        ├── BACKGROUND_Google/
        └── ...
```

Le dossier `data/` est ignoré par Git : chaque personne doit télécharger les données séparément. La copie locale contient 9 144 images JPEG dans 102 dossiers, dont `BACKGROUND_Google`. Le dossier de fond est exclu de l’index utilisé pour la recherche et l’évaluation.

## Lancer le notebook complet

Ouvrir [00_projet_complet.ipynb](notebooks/00_projet_complet.ipynb) dans le dossier `notebooks/`, sélectionner le noyau `.venv`, puis lancer **Run All**. La première cellule installe les dépendances. Les sept sections vont de l’exploration jusqu’à la démonstration et l’évaluation. La section 5 reconstruit `data/index_caltech101.npz`, ce qui peut prendre quelques minutes sur CPU. Les notebooks 01 à 07 permettent aussi de lancer les étapes séparément.

## Démarrer l’exploration

Python et un environnement Jupyter sont nécessaires. Depuis un terminal ouvert à la racine du projet :

```bash
python -m pip install notebook
jupyter notebook
```

Ouvrir `notebooks/01_exploration_caltech101.ipynb`, choisir l’environnement Python où les dépendances ont été installées, puis exécuter les cellules dans l’ordre. Dans VS Code, le notebook peut également être ouvert avec la prise en charge Jupyter et un noyau Python approprié.

Le notebook a été vérifié sur les comptages complets et sur un échantillon d’images ; son exécution interactive complète reste à confirmer.

La premiere cellule du notebook installe Pillow dans le noyau Python selectionne.

Le notebook `notebooks/02_pretraitement.ipynb` présente le prétraitement d’une image. Ouvrir le fichier depuis la racine du projet et sélectionner le noyau `.venv`.

## Approche utilisée

1. **Prétraitement :** redimensionnement et conversion en HSV.
2. **Extraction :** histogramme de couleur HSV et descripteur global de texture, tel que LBP.
3. **Indexation :** stockage des signatures associées aux images.
4. **Recherche :** comparaison des signatures et affichage des N images les plus proches.

Les résultats de la comparaison entre couleur seule, texture seule et combinaison figurent à l’étape 7.

## Suivi du projet

Les cases cochées correspondent à un travail réalisé et vérifié. Les options techniques ci-dessous sont des points de départ à confirmer par les expériences.

### 1. Préparer et explorer Caltech-101

- [x] Télécharger la base officielle et extraire les catégories dans `data/`.
- [x] Compter les images et examiner la répartition par catégorie.
- [x] Préparer un notebook d’exploration et tester ses cellules sur les comptages complets et un échantillon d’images.
- [ ] Exécuter le notebook complet dans Jupyter ou VS Code : afficher les exemples, examiner les dimensions et vérifier la lecture de toutes les images.
- [x] Exclure `BACKGROUND_Google` de l’index de recherche et d’évaluation.

### 2. Prétraiter une image

Les cellules de calcul de [02_pretraitement.ipynb](notebooks/02_pretraitement.ipynb) ont été testées en Python 3.12 sur un JPEG Caltech-101. Les sept vues et les formats attendus ont été vérifiés. La cellule Pillow est prévue pour le noyau Jupyter.

- [x] Charger une image et vérifier sa lecture.
- [x] La redimensionner de manière uniforme ; 256 × 256 pixels est une valeur de départ à tester.
- [x] Produire une version HSV pour la couleur et une version en niveaux de gris pour la texture.
- [x] Afficher les différentes versions et examiner l’effet du redimensionnement sur les proportions et les textures.

### 3. Extraire les caractéristiques

Les cellules de calcul de [03_extraction_caracteristiques.ipynb](notebooks/03_extraction_caracteristiques.ipynb) ont été testées sur un JPEG de Caltech-101. Les histogrammes affichés ont 512 valeurs HSV et 10 valeurs LBP, avec une somme de 1 chacun.

- [x] Calculer et afficher un histogramme HSV normalisé pour la couleur.
- [x] Calculer et afficher un histogramme de texture normalisé ; LBP est le descripteur proposé à évaluer.
- [x] Vérifier que les signatures ont des dimensions constantes pour toutes les images et que leur normalisation permet une comparaison cohérente.

### 4. Comparer quelques images

Les cellules de calcul de [04_comparaison_images.ipynb](notebooks/04_comparaison_images.ipynb) ont été testées en Python 3.12. La requête est exclue, les 11 candidats sont triés par distance et les cinq premiers sont affichés.

- [x] Comparer séparément les signatures de couleur et de texture sur un petit échantillon.
- [x] Tester une distance adaptée aux histogrammes normalisés, notamment Bhattacharyya. La comparaison euclidienne reste facultative.
- [x] Combiner les distances avec des poids et trier les exemples du plus proche au plus éloigné.
- [x] Examiner les résultats et choisir les poids sur les requêtes de validation (voir l'étape 7).

### 5. Construire l’index de référence

Le notebook [05_indexation_caltech101.ipynb](notebooks/05_indexation_caltech101.ipynb) produit data/index_caltech101.npz avec les chemins relatifs, les categories et les signatures HSV et LBP. Cette premiere experience exclut BACKGROUND_Google. Le temps CPU et les fichiers illisibles sont affiches. Résultat obtenu sur CPU : 8 677 images indexées en 181 secondes, aucune image ignorée.

- [x] Appliquer le même prétraitement et la même extraction à toutes les images retenues.
- [x] Conserver, pour chaque image, son chemin, sa catégorie et ses signatures de couleur et de texture.
- [x] Enregistrer l’index pour éviter de recalculer les signatures à chaque recherche.
- [x] Signaler les fichiers qui ne peuvent pas être lus.

### 6. Rechercher des images similaires

Le notebook [06_recherche_images.ipynb](notebooks/06_recherche_images.ipynb) charge l'index, calcule les distances HSV et LBP et affiche les N premiers résultats. Utiliser le noyau .venv. Essai dans VS Code avec une requête airplanes et des poids égaux : 5 résultats sur 5 dans la même catégorie, soit une précision à 5 de 100 % pour cette requête. Temps CPU : 0,179 s, chargement de l'index compris.

- [x] Traiter l’image de requête exactement comme les images de la base.
- [x] Comparer sa signature à celles de l’index et classer les résultats par distance.
- [x] Afficher les N images les plus proches avec leurs scores.
- [x] Exclure l’image de requête des résultats lorsqu’elle appartient à la base.

### 7. Évaluer et préparer la démonstration

Le notebook [07_evaluation.ipynb](notebooks/07_evaluation.ipynb) utilise l’index de l’étape 5. Exécuter les cellules depuis la racine du projet pour retrouver les résultats par catégorie, les moyennes et la galerie de démonstration.

Le protocole utilise une graine fixe (42), 505 requêtes de validation, 505 requêtes de test et 7 667 images de galerie. Chaque groupe de requêtes contient cinq images par catégorie, sur 101 catégories. La validation sélectionne un poids HSV de 0,50 parmi 0,25, 0,50 et 0,75 selon la précision moyenne à 5. Le poids est ensuite fixé pour le test.

| Méthode | Précision à 5 (macro) | Précision à 10 (macro) |
| --- | ---: | ---: |
| HSV | 12,59 % | 10,69 % |
| LBP | 9,43 % | 8,34 % |
| HSV + LBP | **13,35 %** | **11,66 %** |

Sur ce découpage, la fusion gagne 0,76 point à 5 et 0,97 point à 10 par rapport au HSV seul. Les distances et les tris de la validation et du test ont pris environ 2,2 s sur CPU lors de l’essai, hors chargement de l’index et affichage.

- **Réussite.** La requête `Leopards/image_0048.jpg` retrouve cinq léopards. Son premier voisin semble être une version miroir de la requête. Le découpage sépare les fichiers sans dédupliquer les variantes visuelles.
- **Échec selon la métrique.** La requête `Faces/image_0180.jpg` n’obtient aucun résultat de sa catégorie dans le top 5. Deux des résultats sont des visages de `Faces_easy`, dont le premier semble être un recadrage de la requête. La précision utilise l’égalité des étiquettes comme approximation de la pertinence visuelle.

- [x] Comparer couleur seule, texture seule et combinaison.
- [x] Mesurer la précision à 5 et à 10 par catégorie et en moyenne.
- [x] Séparer la validation du test final.
- [x] Analyser un succès et un échec et préparer la galerie de démonstration.
- [x] Retenir les notebooks 06 et 07 pour la démonstration. Une interface séparée reste une extension possible.
