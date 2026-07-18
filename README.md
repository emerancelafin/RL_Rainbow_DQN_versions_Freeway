# 🌈 Variantes de Rainbow DQN appliquées au jeu Freeway - Reinforcement Learning (RL)

*<u>Contexte</u> : Ce projet a été réalisé en avril 2025 dans le cadre d'un master à l'université de Sherbrooke (Canada).*

##  ❓ Motivation

Le DQN, algorithme d'apprentissage par renforcement, a connu 6 améliorations qui ont été chacunes combinées dans le Rainbow DQN. Une équipe de recherche a comparé le Rainbow DQN en le confrontant à des versions modifiées, chacune privée d’une de ses
composantes.

Ils ont testé les variantes de Rainbow sur plusieurs jeux Atari. Sur le jeu Freeway, ils ont obtenu le classement suivant des algorithmes en termes de performance (de la plus élevée
à la plus basse) :
1. Rainbow no noisy
2. Rainbow no dueling
3. Rainbow no distribution
4. Rainbow no double
5. Rainbow
6. Rainbow no multi-step
7. Rainbow no priority

Cela nous a amenés à nous poser la question suivante : *existe-t-il d’autres combinaisons d’améliorations capables de produire de meilleurs résultats ?* 

Dans cette optique, nous avons décidé de tester cinq architectures de modèles. Nous avons réimplémenté Rainbow et Rainbow no noisy afin de s’en servir comme points de comparaison. Puis, étant donné que Rainbow no noisy est meilleur, nous avons choisi de créer des combinaisons à partir de ce modèle et des suppressions d’améliorations les plus prometteuses.

Voici finalement les 5 modèles que nous avons implémentés et testés :
- Rainbow
- Rainbow no noisy
- Rainbow no noisy, no dueling
- Rainbow no noisy, no categorical (= no distributional)
- Rainbow no noisy, no categorical, no dueling


## 🙏 Acknowledgments
**Ce projet a pu voir le jour grâce au dépôt [rainbow-is-all-you-need](https://github.com/Curt-Park/rainbow-is-all-you-need/tree/master) qu'il reprend comme base. Je remercie grandement ces contributeurs qui ont permis à ce projet d'exister.**

Matteo Hessel, Joseph Modayil, Hado van Hasselt, Tom Schaul, Georg Ostrovski, Will
Dabney, Dan Horgan, Bilal Piot, Mohammad Azar, and David Silver. Rainbow : Combining
improvements in deep reinforcement learning. 2017.

## ✨ Contributions

- Réorganisation et factorisation du code 
- Adapatation au jeu Freeway en réduisant la dimension de l'image de (210, 160, 3) à (84, 84) et en conservant uniquement les informations essentielles (les voitures et le personnage). La matrice (84,84) a ensuite été applatie en un vecteur colonne de dimension 7056 pour respecter la dimension d'entrée.
- Ajout d'une fonction de récompense pour accéler l'apprentissage, notamment en détectant les crashs
- Utilisation de l'espace mémoire de la machine pour les buffers plutôt que celui Python pour  alléger la mémoire vive

## 🚀 Quick Start

### Installation


```bash
# Clone the repository
git clone https://github.com/emerancelafin/RL_Rainbow_DQN_versions_Freeway.git
cd RL_Rainbow_DQN_versions_Freeway

# Create virtual environment (recommended)
python -m venv .venv
source venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```
### Utilisation

Ouvrez le notebook ```apply_models.ipynb```. Ce notebook fournit un exemple complet d’exécution d’un modèle (par défaut no noisy, no dueling).

Il permet de :
- créer un agent,
- l'entraîner sur un nombre d’itérations définies,
- le tester,
- générer une vidéo du test.

Voici les paramètres directement modifiables (d'autres sont décidés par défaut mais peuvent être modifié voir la documentation pour plus de détail).

```bash
# Paramètres
num_frames = 10000 #environ 20 à 40 minutes d'exécution sur cpu selon votre machine
# Choix de la fonction de récompense 
reward_function = 2 # 1 = reward_V1, 2 = reward_V2 (par défaut), 3 = reward simpliste
```

Vous pouvez modifier l'agent dans la catégorie correspondante du notebook. 



Notes :
- Seul l'atteinte du but permet de tracer un point sur la courbe de score. L’évolution de la moyenne des 10 derniers scores est affichée dans le titre du graphique sur l'évolution des scores. Ce score correspond à la sortie de la fonction reward.
- Les autres modèles (Dueling, Noisy, etc.) sont disponibles mais commentés par défaut. Pour les tester, décommentez et changez le nom de l'agent à chaque étape (entraînement, test) de manière similaire à l'exemple. Pensez également à modifier video_path pour éviter d’écraser les vidéos précédentes. Avant de réaliser cette opération, il est conseillé de lire la partie "Avertissement".
- Pour éviter d’écraser les buffers sauvegardés si vous instanciez le même type d'agent (deux NoThree par ex.) : modifiez soit buffer_dir, soit le nom donné dans f'{buffer_dir}/NOM'.
- Durant l'entraînement vous pouvez visualiser le score reward, la perte (ainsi que la diminution d'epsilon pour les autres modèles) toutes les 200 itérations. 
- Pour une meilleure lisibilité on appelle "NoThree" le mdèle Rainbow no noisy, no dueling, no categorical.
- ⏱️ Avec 100 000 frales, comptez ~1h30 d'entraînement sur CPU



### Exemple de résultat après apprentissage
[Vidéo de démonstration](resultat/best_score/no_noisy_no_dueling_score_22_reward_5000_15_crashs.mp4)

##  ⚠️ Avertissement
- Utilisez un environnement virtuel pour garantir la compatibilité des packages (torch, etc.). Il y a un fichier requirements.txt pour cela.
- Chaque modèle génère un buffer de ~5.25 GB. Si vous activez tous les agents en même temps, prévoyez au moins 26.25 GB d’espace disque libre. 
- Afin de supprimer à la main les fichiers buffers générés, il faut auparavant sélectionnez l'option "Restart" du notebook afin de supprimer les variables en mémoire.

## 🛠️ Architecture


### Structure du code :
📁 agent/ : contient les différentes classes d'agents DQN avec leurs variantes (Rainbow, NoNoisy, NoNoisyNoCategorical).

📁 buffers/ : implémente les buffers de replay (classique et Prioritized Experience Replay), ainsi que la structure SegmentTree.

📁 networks/ : contient les architectures de réseaux neuronaux utilisées (torch.nn.Module).

📁 utils/ : fonctions utilitaires diverses.

#### Contenu généré automatiquement :
📄 score_agents_* ou nb_crashes_* : fichiers .pkl de sauvegarde (voir notebook *train_test_interval.ipynb*).

📁 buffer_saves/ : dossier contenant des fichiers .npy pour les matrices des buffers.

📁 videos/ : vidéos d’agents testant l’environnement.

#### Résultat : vous y trouverez un échantillon de nos expérience
- resultat/ : 
    - scores/ : scores extraits pour faciliter la génération des courbes de score reward (cf. notebook *figures.ipynb*)
    - Un fichier .xlsx contenant des résultats collectés manuellement.


## train_test_interval.ipynb
Ce notebook a été utilisé pour exécuter massivement les agents sur 15 machines différentes, en variant :
- l’agent (Rainbow, NoNoisy, etc.),
- la fonction de reward.

L’objectif était de minimiser les erreurs et manipulations sur chaque poste puisque le temps d'exécution  nécessaire était autour de 1h30.


## figure.ipynb
Ce notebook sert à générer les figures finales du projet :
- Comparaison des nombres de crash entre agents,
- Courbes d’évolution du score reward pour la V2.

## Conclusion du projet
A cause de la puissance de calcul des machines utilisés, nous n'avons pas pu converger vers un résultat. Nous avons cependant trouvé localement un meilleur résultat que Rainbow no noisy :
- Score du jeu : 22
- Reward : ~5000
- Nombre de crash : 15

## 📚 Documentation
### ⚙️ Paramètres des modèles

- memory size (100 000) : nombre d’itérations stockées dans le replay buffer
- batch size (128) : nombre d’itérations chargées à chaque replay du replay buffer
- target update (100) : période entre chaque mise à jour du réseau cible (dqn_target) du
modèle
- epsilon (max : 1, min : 0.1, decay : 0.0005) : epsilon est la probabilité d’exploration, on
choisit une action aléatoire selon cette probabilité. Epsilon_decay est le taux de diminution de epsilon à chaque étape. Cela permet à l’agent d’explorer beaucoup au début, puis
devenir plus déterministe en apprenant
- gamma (0.99) : facteur de réduction (discount factor) déterminant l’importance des ré
compenses futures. Comme γ tend vers 1, notre agent essaie d’optimiser les récompenses
futures sur le long terme.

Voici ceux spécifiques  aux différentes composantes de Rainbow DQN :
<br>

*Prioritized DQN (prioritized replay buffer) :*
- alpha (0.2) : facteur de priorisation des expériences
- beta (0.6) : terme de régularisation pour l’échantillonage
- prior eps (1e-6) : terme évitant des probabilités nulles pour pouvoir échantillonner
toutes les expériences

*Categorical DQN (distribution discrète de probabilités) :*
- $v_{min}$, $v_{max}$ (0, 200) : intervalle des valeurs de récompense
- atom size (51) : nombre de points (valeurs fixes) utilisés pour approximer la distribution sur [$v_{min}$, $v_{max}$].

*Multi-step (rétropropagation basée sur plusieurs itérations) :*
- $n_{step}$ (3) : nombre d’étapes sur lesquelles on accumule les récompenses avant de faire
une mise à jour du réseau des récompenses

*Noisy DQN (applique un bruit gaussien à certaines couches) :*
- std init (0.5) : écart-type initial
## 👤 Authors
**Emérance Lafin**

**Loïs Montessuit**

**Quentin Varesano**

## 💫 Mot de la fin

Have fun !