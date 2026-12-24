# Recherche d’images par similarité sur Caltech-101

À partir d’une image de requête, le projet retrouve les images dont les couleurs et les textures se ressemblent le plus. Chaque photo est décrite par deux histogrammes, l’un pour la couleur (HSV), l’autre pour la texture (LBP). On calcule ces signatures une fois pour les images de Caltech-101, puis on les enregistre dans un index. Lors d’une recherche, seule la signature de la nouvelle image doit être calculée.

L’interface Streamlit propose ce pipeline en mode classique. Elle ajoute une signature HOG pour comparer les contours. L’index généré par `build_index.py` permet de donner 85 % du poids aux contours et 15 % à HSV + LBP. Le mode **Par sujet** utilise un index MobileCLIP distinct et classe les images selon la distance cosinus entre leurs signatures. Voir [comment lancer l’application](README.md#lancer-lapplication-streamlit).

[00_projet_complet.ipynb](notebooks/00_projet_complet.ipynb) enchaîne les sept étapes ci-dessous dans un même noyau Jupyter. Pour l’exécuter, ouvrir le fichier depuis la racine du projet, sélectionner le noyau `.venv` et lancer **Run All**. La première cellule installe les bibliothèques utilisées. Les JPEG doivent être dans `data/101_ObjectCategories/` ([instructions dans le README](README.md#jeu-de-données)). La section 5 reconstruit l’index à chaque exécution complète.

## 1. Explorer les images

[01_exploration_caltech101.ipynb](notebooks/01_exploration_caltech101.ipynb)

Les photos sont rangées dans des dossiers dont le nom donne la catégorie. Le notebook compte les JPEG par dossier, relève leurs dimensions, essaie de décoder chaque image et signale les fichiers illisibles. Il affiche aussi quelques exemples pour voir à quoi ressemble la base avant le prétraitement.

La copie locale contient 9 144 JPEG répartis dans 102 dossiers. Parmi eux, 467 appartiennent à `BACKGROUND_Google`. Le pipeline garde ces images dans les statistiques d’exploration et les écarte au moment de construire l’index. Il reste 8 677 images dans 101 catégories.

## 2. Prétraiter une photo

[02_pretraitement.ipynb](notebooks/02_pretraitement.ipynb)

Le notebook prend une photo d’avion comme exemple. Pillow la charge en RGB, puis la redimensionne à 256 × 256 pixels avec le filtre Lanczos. Cette taille standard donne la même grille de pixels à chaque image. Comme le redimensionnement force une forme carrée, il peut modifier les proportions d’une photo rectangulaire.

L’image redimensionnée est ensuite convertie en HSV pour la couleur et en niveaux de gris pour la texture. Les images affichées permettent de voir l’effet du redimensionnement et d’examiner séparément les canaux H, S et V, qui correspondent à la teinte, à la saturation et à la valeur.

## 3. Transformer l’image en deux signatures

[03_extraction_caracteristiques.ipynb](notebooks/03_extraction_caracteristiques.ipynb)

Pour la couleur, chaque canal HSV est découpé en huit intervalles. Un pixel augmente le compteur de la case correspondant à la combinaison de ses trois valeurs. L’histogramme obtenu a donc 8 × 8 × 8, soit 512 cases. Le graphique du notebook montre la distribution de la teinte en additionnant les cases de saturation et de valeur. La comparaison utilise bien les 512 cases.

Pour la texture, le descripteur LBP (*Local Binary Pattern*) compare l’intensité d’un pixel à celle de huit voisins, avec un rayon d’un pixel. La version uniforme de LBP donne dix codes possibles. Le second histogramme compte la fréquence de ces codes dans l’image. Le notebook affiche à la fois la carte des codes LBP et leur histogramme.

On divise chaque histogramme par la somme de ses cases pour exprimer des proportions. Les signatures HSV et LBP ont donc chacune une somme de 1. Elles décrivent la répartition des couleurs et des motifs dans l’ensemble de la photo, sans conserver leur position.

## 4. Essayer le classement sur quelques images

[04_comparaison_images.ipynb](notebooks/04_comparaison_images.ipynb)

On part d’une photo d’avion et de trois JPEG dans chacun des dossiers `airplanes`, `Motorbikes`, `Faces` et `watch`. Une fois la requête retirée des candidats, il reste onze photos à comparer.

Le notebook calcule une distance de Hellinger pour chaque paire d’histogrammes HSV et une autre pour les histogrammes LBP. Pour deux histogrammes normalisés `p` et `q`, on additionne les termes `sqrt(p[i] * q[i])` pour mesurer leur recouvrement. La distance est la racine carrée de 1 moins ce recouvrement. Elle vaut 0 pour des histogrammes identiques et 1 quand leurs cases occupées sont disjointes.

Le score final est une moyenne pondérée des deux distances. À cette étape, le poids HSV vaut 0,5. Les scores les plus faibles passent en tête et le notebook affiche les cinq premiers résultats. Cet essai permet de voir le classement sur un petit ensemble avant de calculer les signatures de toute la base.

## 5. Construire l’index

[05_indexation_caltech101.ipynb](notebooks/05_indexation_caltech101.ipynb)

Le notebook parcourt les JPEG retenus et calcule les signatures de chaque fichier. Pour chaque image lisible, le notebook enregistre le chemin relatif, la catégorie et les deux signatures. Dans le fichier `data/index_caltech101.npz`, les matrices HSV et LBP ont respectivement 512 et 10 colonnes. La même ligne correspond à la même image dans les deux matrices, la liste des chemins et celle des catégories.

Le notebook écrit d’abord une archive temporaire, puis la relit pour vérifier ses tableaux avant de remplacer l’index. Une exécution consignée dans le README a indexé les 8 677 images sur CPU en 181 secondes, sans image ignorée. Cette étape prépare les données que la recherche et l’évaluation vont réutiliser.

## 6. Chercher les images les plus proches

[06_recherche_images.ipynb](notebooks/06_recherche_images.ipynb)

La recherche charge l’index et calcule les signatures de la requête avec les mêmes paramètres que pour les images indexées. NumPy compare ces signatures à toutes les lignes de la base. Le notebook combine les distances, retire la requête du classement si son chemin figure dans l’index et affiche les premiers résultats avec leur catégorie et leur score.

Pour tester une autre photo, modifier `requete`. Le paramètre `nombre` règle la taille de la galerie, cinq résultats par défaut. Avec `poids_couleur = 1`, le classement dépend uniquement des couleurs. Avec `poids_couleur = 0`, il dépend de la texture. La valeur par défaut de 0,5 donne le même poids aux deux distances.

## 7. Évaluer la recherche

[07_evaluation.ipynb](notebooks/07_evaluation.ipynb)

Le tirage utilise la graine 42. Dans chaque catégorie, cinq images sont réservées à la validation et cinq au test. Les autres rejoignent la galerie commune. Cela donne 505 requêtes de validation, 505 requêtes de test et 7 667 images dans la galerie. Aucune requête ne figure dans cette galerie.

On teste trois poids pour la couleur sur les seules requêtes de validation, 0,25, 0,50 et 0,75. Le poids 0,50 obtient la meilleure précision à 5 et reste fixe pour le test. Les trois méthodes sont ensuite comparées sur les mêmes requêtes et les mêmes candidats.

Un résultat est jugé pertinent si sa catégorie correspond à celle de la requête. Si trois des cinq premières images ont la bonne catégorie, la précision à 5 vaut 60 %. Pour la précision à 10, le calcul porte sur les dix premières. Les moyennes macro donnent le même poids à chaque catégorie.

| Méthode | Précision à 5 | Précision à 10 |
| --- | ---: | ---: |
| HSV seul | 12,59 % | 10,69 % |
| LBP seul | 9,43 % | 8,34 % |
| HSV + LBP | 13,35 % | 11,66 % |

Sur ce découpage, la fusion gagne 0,76 point à 5 par rapport à la couleur seule. La galerie montre aussi ce que la métrique laisse de côté. Une photo de léopard retrouve cinq images de sa catégorie, dont une qui semble être la même photo retournée. À l’inverse, une requête `Faces` obtient une précision à 5 de 0 % alors que ses deux premiers résultats montrent des visages du dossier `Faces_easy`. Le découpage sépare les fichiers sans dédupliquer les variantes d’une même photo, et la mesure compte des étiquettes concordantes.
