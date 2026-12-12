# Project Matcha-TTS — lot 3

Branche `feature/training-data` : données, entraînement, checkpoints,
synthèse et benchmarks. Les fichiers des lots 1 et 2 restent dans les
branches des coéquipiers et seront ajoutés par fusion.

**État :** le pipeline de données est utilisable seul. L'entraînement complet
exige les lots 1 et 2 et le **décodeur U-Net**, absent des branches consultées.
Aucun modèle n'a été entraîné sur LJ Speech et aucun résultat de qualité audio
n'est revendiqué à la livraison. Les tests utilisent de petites données artificielles.

## 1. Installation

Depuis la racine du dépôt, avec Python 3.10 ou plus récent :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Installer aussi espeak-ng : `sudo apt-get install espeak-ng` sur Ubuntu,
ou `brew install espeak-ng` sur macOS avec Homebrew.
Sur NVIDIA, choisir une distribution PyTorch compatible avec le pilote via
https://pytorch.org/get-started/locally/ et vérifier :

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Le code utilise un seul GPU. Les écarts avec la publication sont consignés
dans [docs/REFERENCE.md](docs/REFERENCE.md).

## 2. Données et partitions

Télécharger et extraire [LJ Speech 1.1](https://keithito.com/LJ-Speech-Dataset/)
dans `datasets/LJSpeech-1.1/`, avec `metadata.csv` et `wavs/`.
Le corpus, les checkpoints et le vocodeur ne sont pas téléchargés automatiquement.

Récupérer les listes standard vers lesquelles le README officiel renvoie :

```bash
python -m scripts.fetch_reference_splits
python -m scripts.prepare_filelists \
  --root datasets/LJSpeech-1.1 \
  --train external/reference-filelists/train.txt \
  --val external/reference-filelists/val.txt \
  --test external/reference-filelists/test.txt \
  --reference https://github.com/NVIDIA/tacotron2/tree/185cd24e046cc1304b4f8e564734d2498c6e2e6f/filelists
```

Le téléchargement vérifie SHA-256 et tailles 12500/100/500. L'import conserve
textes et ordre, relocalise les WAV par ID et interdit doublons/chevauchements.
Il produit `filelists/{train,val,test}.txt` et `filelists/provenance.json`.
Ces listes sont une base standard traçable ; la correspondance exacte avec
le run des auteurs reste à confirmer avant d'annoncer une reproduction exacte.
Si vous obtenez leurs listes, fournir leurs chemins au même importeur.
Ne pas créer un nouveau découpage aléatoire.

## 3. Premier lancement — avant la fusion

```bash
# Vérifier les partitions et afficher les dimensions d'un batch
python -m scripts.check_data --config configs/ljspeech.yaml

# Vérifier chaque exemple et construire le cache mel
python -m scripts.check_data --config configs/ljspeech.yaml --all

# Optionnel : statistiques sur TRAIN uniquement
python -m scripts.compute_statistics --config configs/ljspeech.yaml

python -m pytest -q
```

Le batch contient `x [B,L]`, `x_lengths [B]`, `y [B,80,T]`,
`y_lengths [B]`, les masques `x_mask [B,1,L]`, `y_mask [B,1,T]`, IDs et textes.
Les tokens sont des entiers `long`. Les mels sont normalisés puis paddés à zéro ;
T est arrondi au multiple de 4 supérieur. Un masque vrai marque une position valide.
Le cache disque des mels dépend des paramètres audio et de la taille/date du WAV.
La phonémisation possède un cache mémoire par processus.

## 4. Intégration avec les coéquipiers

Quand vous êtes prêts, depuis cette branche :

```bash
git fetch origin
git merge origin/feature/text-alignment
git merge origin/feature/decoder-flow
```

Résoudre les éventuels conflits de `.gitignore` et `models/__init__.py`
en conservant les éléments utiles des deux versions. Le responsable du lot 2
doit fournir son U-Net, puis vous devez configurer son constructeur :

```yaml
# Dans configs/ljspeech.yaml, sous model:
decoder:
  target: models.decoder:Decoder
  kwargs: {}  # Remplacer par les vrais arguments de son constructeur.
```

Le format est `module:Classe`. Contrat attendu :
`decoder(x_t, t, mu, mask) -> vitesse [B,80,T]`, dans l'ordre actuellement
utilisé par le solveur Euler. Voir [docs/INTEGRATION.md](docs/INTEGRATION.md).
Le test d'intégration utilise un petit réseau de test tant que le U-Net manque.

## 5. Entraîner et reprendre

Adapter `configs/ljspeech.yaml` : chemins, device, batch, budget d'updates et
constructeur du vrai décodeur. Pour un essai, copier la configuration et mettre
`batch_size: 2`, `max_updates: 10`, `validate_every: 5`, `checkpoint_every: 5`.
Sans GPU NVIDIA, utiliser `device: cpu`, `amp: false`.

```bash
python train.py --config configs/ljspeech.yaml
python train.py --config configs/ljspeech.yaml --resume runs/ljspeech/last.pt
```

Résultats : `runs/ljspeech/{last.pt,best.pt,config.json,metrics.jsonl}`.
Les trois pertes sont additionnées avec poids 1 ; test ne sert pas à la validation.
Les sauvegardes atomiques contiennent modèle, optimiseur, scaler AMP,
RNG Python/NumPy/Torch/CUDA, epoch, prochain batch, compteur d'updates réussies
et meilleure validation. La reprise vérifie partitions, hyperparamètres et AMP.
Le budget d'updates peut être augmenté. L'équivalence avec un entraînement
continu est testée sur CPU ; changer matériel/versions peut modifier les résultats.
Ouvrir uniquement vos checkpoints de confiance : l'état complet utilise pickle.

## 6. Synthèse

Récupérer la référence externe pour son HiFi-GAN uniquement et le checkpoint
du vocodeur LJ Speech. Votre modèle acoustique reste l'implémentation du groupe :

```bash
git clone https://github.com/shivammehta25/Matcha-TTS.git external/Matcha-TTS
git -C external/Matcha-TTS checkout bd4d90d93214b37f7a159cf205ae85762c2c10aa
mkdir -p checkpoints
curl -L --fail \
  https://github.com/shivammehta25/Matcha-TTS-checkpoints/releases/download/v1.0/generator_v1 \
  -o checkpoints/generator_v1

python synthesize.py \
  --checkpoint runs/ljspeech/best.pt \
  --text "Hello, this is our Matcha TTS project." \
  --reference-root external/Matcha-TTS \
  --vocoder-checkpoint checkpoints/generator_v1 \
  --device cuda --steps 10 \
  --output benchmark_outputs/example.wav
```

`--mel-only` permet de générer seulement un `.pt` de log-mel dénormalisé
`[80,T]`, sans arguments de vocodeur. HiFi-GAN reçoit ces log-mels et applique
le débruiteur avec force 0.00025. La synthèse sauvegarde aussi ses paramètres
et les empreintes des checkpoints.

## 7. Benchmarks

```bash
python evaluate.py \
  --checkpoint runs/ljspeech/best.pt \
  --reference-root external/Matcha-TTS \
  --vocoder-checkpoint checkpoints/generator_v1 \
  --device cuda --steps 2 4 10
```

Dans `benchmark_outputs/evaluation/` : WAV, `report.json`, `samples.jsonl`.
Le RTF mesure modèle acoustique + HiFi-GAN + débruiteur, avec warmup et
synchronisation GPU, hors phonémisation et écriture disque. Le rapport sépare
paramètres acoustiques/vocodeur et mémoire d'inférence/entraînement.
La mesure mémoire est l'allocation PyTorch CUDA, pas toute la mémoire système.

Pour calculer aussi le WER avec Whisper medium :

```bash
python -m pip install -r requirements-eval.txt
# Installer ffmpeg sur votre système.
# Reprendre la commande evaluate.py et ajouter --asr whisper-medium
```

Whisper est téléchargé au premier usage. Sans ASR, le WER reste `null`.
`--max-items 5` permet un essai, identifié comme sous-ensemble dans le rapport.
Pour MOS et rapport, voir [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Fichiers et partage Git

| Fichier | Responsabilité |
| --- | --- |
| `data/processing.py` | Phonèmes, audio, log-mels et normalisation |
| `data/dataset.py` | Partitions, cache, batches et masques |
| `models/matcha.py` | Assemblage et trois pertes |
| `train.py`, `runtime.py` | Entraînement, validation, reprise |
| `synthesize.py`, `vocoder.py` | Synthèse avec HiFi-GAN externe |
| `evaluate.py` | RTF, WER optionnel et export des mesures |
| `demo_lot3.ipynb` | Démonstration et commandes |

Les données, gros fichiers audio, checkpoints et caches sont ignorés par Git.
Versionner les listes, leur provenance et les configurations retenues.
Après relecture, pour partager votre travail :

```bash
git add README.md .gitignore requirements*.txt pytest.ini configs data models/matcha.py \
  models/__init__.py runtime.py train.py synthesize.py vocoder.py evaluate.py \
  scripts tests docs demo_lot3.ipynb THIRD_PARTY_NOTICES
git commit -m "feat: add data pipeline, training and evaluation for lot 3"
git push -u origin feature/training-data
```

La livraison est locale : aucune modification n'a été poussée sur GitHub.
