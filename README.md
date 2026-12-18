# 🍽️ Segmentation des ingrédients d'un plat : méthode classique, ML et Deep Learning

> **Problématique** : à partir d'une simple photo de plat, peut-on **localiser** les aliments et **reconnaître quels ingrédients** sont présents ?

Ce projet compare **trois approches de vision par ordinateur** sur le même jeu de données, les mêmes découpages train/test et **les mêmes métriques** :

| Bloc | Approche | Techniques |
|---|---|---|
| **1** | Vision classique (sans apprentissage) | Filtre bilatéral, égalisation d'histogramme, seuillage d'Otsu, morphologie, Watershed, Canny |
| **2** | Machine Learning classique | Superpixels SLIC, caractéristiques manuelles (couleur Lab/HSV, LBP, HOG, position), SVM / Random Forest / k-NN / Gradient Boosting |
| **3** | Deep Learning | Fine-tuning de **SegFormer-B0** (transformeur), baseline **U-Net ResNet-34** |

<p align="center">
  <img src="images/bloc3_exemples_segformer.png" width="95%"><br>
  <em>SegFormer-B0 sur le jeu de test : image / vérité-terrain / prédiction</em>
</p>

---

## 📊 Résultats

Test : **2 135 images** de FoodSeg103, résolution 256×256, 12 classes.

| Méthode | IoU aliment/fond | mIoU ingrédients | F1 présence | Temps / image |
|---|:---:|:---:|:---:|:---:|
| Baseline « tout est aliment » | 0,529 | – | – | – |
| Bloc 1 : Otsu + morphologie | 0,433 | – | – | 11 ms (CPU) |
| Bloc 2 : SLIC + Gradient Boosting | 0,764 | 0,208 | 0,445 | 196 ms (CPU) |
| Bloc 3 : SegFormer-B0 (3,7 M param.) | 0,908 | 0,458 | 0,674 | 18 ms (GPU) |
| Bloc 3 : U-Net ResNet-34 (24,4 M param.) | **0,918** | **0,476** | **0,675** | 9 ms (GPU) |

**Ce qu'il faut retenir**
- **Le seuillage classique ne suffit pas** : même après correction du sens d'Otsu, le Bloc 1 reste sous la baseline triviale.
- **Le Deep Learning gagne environ 25 points de mIoU** par rapport au ML classique.
- **Ce n'est pas seulement une question de quantité de données** : avec les mêmes 1 500 images que le Bloc 2, SegFormer atteint 0,409 de mIoU, contre 0,208 (voir la courbe ci-dessous). Il faut cependant noter que les modèles profonds sont pré-entraînés.
- **SegFormer et U-Net obtiennent des scores proches**, mais SegFormer est **6,5 fois plus léger**.
- Pour le Bloc 2, l'oracle des superpixels atteint 0,862 de mIoU : **ce sont les caractéristiques manuelles qui limitent la méthode, pas le découpage**.

<p align="center">
  <img src="images/efficacite_donnees.png" width="48%">
  <img src="images/bloc2_comparaison_classifieurs.png" width="48%">
</p>

<p align="center">
  <img src="images/bloc1_pipeline.png" width="80%"><br>
  <em>Bloc 1 : les étapes du pipeline classique</em>
</p>

<p align="center">
  <img src="images/bloc3_iou_confusion.png" width="95%"><br>
  <em>Bloc 3 : IoU par classe et matrice de confusion</em>
</p>

---

## 🗂️ Données

**[FoodSeg103](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103)** : 7 118 photos de plats annotées au pixel près, avec 103 classes d'ingrédients. Le jeu est chargé automatiquement depuis le Hugging Face Hub.

- **Classes retenues** (12) : `fond`, les 10 ingrédients les plus fréquents du train (`bread`, `carrot`, `chicken duck`, `sauce`, `tomato`, `potato`, `steak`, `broccoli`, `ice cream`, `cilantro mint`) et `autre`, qui regroupe les 93 ingrédients restants.
- **Découpages** : test = les 2 135 images du split `validation` officiel. Train DL = 4 485 images et validation = 498 images. Train ML = un sous-ensemble fixe de 1 500 images.
<p align="center"><img src="images/dataset_exemples.png" width="80%"></p>

- **Rigueur** : tous les choix (classifieur, lissage, sens d'Otsu, meilleure époque) sont faits sur la validation. Le test n'est évalué qu'une seule fois.

## 📏 Métriques

Elles sont calculées à l'identique pour les trois blocs par la classe `Evaluator` de [`src/common.py`](src/common.py) :
- **IoU aliment/fond** : qualité de la localisation (binaire).
- **mIoU ingrédients** : moyenne des IoU sur les 10 ingrédients, qui mesure la reconnaissance.
- **F1 de présence** : l'ingrédient est-il détecté dans l'image (couverture ≥ 1 %) ?

---

## 📁 Structure du projet

```
cv-segmentation-ingredients/
├── notebooks/
│   ├── 00_config_commun.ipynb        # classes, cache 256×256, splits, métriques (à lancer en premier)
│   ├── 01_bloc1_classique.ipynb      # Otsu, morphologie, Watershed
│   ├── 02_bloc2_ml_classique.ipynb   # SLIC, caractéristiques manuelles, 4 classifieurs, ablations
│   └── 03_bloc3_deep_learning.ipynb  # SegFormer-B0, U-Net, efficacité des données, synthèse
├── src/
│   ├── common.py                     # config, remapping des classes, Evaluator, sauvegarde
│   ├── bloc2.py                      # unités, extraction de caractéristiques, classifieurs
│   └── bloc3.py                      # dataset, augmentations, modèles, entraînement, évaluation
├── images/                           # figures du README
├── requirements.txt
└── README.md
```

## 🚀 Reproduire les résultats

Les notebooks sont conçus pour **Google Colab** et utilisent Google Drive pour le cache, les checkpoints et les résultats.

1. Ouvrir les notebooks dans Colab dans l'ordre `00` → `01` → `02` → `03`.
2. `00_config_commun` télécharge FoodSeg103, crée le cache et les splits, et écrit `common.py` dans `MyDrive/CV_Projet_Ingredients/`.
3. Le **Bloc 3 nécessite un GPU** (*Exécution → Modifier le type d'exécution → T4*). Il faut compter environ 1 h 15 avec toutes les expériences. Les entraînements reprennent automatiquement après une interruption.

| Notebook | Colab |
|---|---|
| 00 – Configuration commune | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Taleb-tiyeb12/cv-segmentation-ingredients/blob/main/notebooks/00_config_commun.ipynb) |
| 01 – Bloc 1 classique | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Taleb-tiyeb12/cv-segmentation-ingredients/blob/main/notebooks/01_bloc1_classique.ipynb) |
| 02 – Bloc 2 ML classique | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Taleb-tiyeb12/cv-segmentation-ingredients/blob/main/notebooks/02_bloc2_ml_classique.ipynb) |
| 03 – Bloc 3 Deep Learning | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Taleb-tiyeb12/cv-segmentation-ingredients/blob/main/notebooks/03_bloc3_deep_learning.ipynb) |

> Les fichiers de `src/` sont une copie des modules que les notebooks écrivent dans Drive avec `%%writefile`. Ils sont fournis ici pour être lus directement sur GitHub.

## ⚠️ Limites

- Une seule graine aléatoire, donc pas d'écart-type sur les résultats.
- Résolution réduite à 256×256.
- La classe `autre` (93 ingrédients, environ 30 % des pixels) concentre une grande partie des confusions.
- Les temps CPU (Blocs 1-2) et GPU (Bloc 3) ne sont comparables qu'en ordre de grandeur.

## 🛠️ Stack

Python · OpenCV · scikit-image · scikit-learn · PyTorch · Hugging Face Transformers · segmentation-models-pytorch · Google Colab
