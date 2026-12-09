# Références et écarts

Article : [Matcha-TTS v2](https://arxiv.org/abs/2309.03199v2), sections 3 et 4.
Référence logicielle figée : [commit bd4d90d](https://github.com/shivammehta25/Matcha-TTS/tree/bd4d90d93214b37f7a159cf205ae85762c2c10aa).
Cette version actuelle a été vérifiée ; sa correspondance exacte au code du
run publié n'est pas établie.

| Choix | Fichier de référence |
| --- | --- |
| Audio et normalisation | `configs/data/ljspeech.yaml` |
| STFT magnitude, padding, Slaney mel, log | `matcha/utils/audio.py` |
| Alphabet des 178 IDs | `matcha/text/symbols.py` |
| Nettoyage, abréviations, phonemizer en-us | `matcha/text/cleaners.py` |
| Insertion de blancs, normalisation | `matcha/data/text_mel_datamodule.py` |
| Hyperparamètres encodeur | `configs/model/encoder/default.yaml` |
| Adam, taux 1e-4 et weight_decay 0 | `configs/model/optimizer/adam.yaml` |
| Clipping 5 et AMP | `configs/trainer/default.yaml` |
| Vocodeur et débruiteur externes | `matcha/cli.py`, `matcha/hifigan/` |

Valeurs numériques dans `configs/ljspeech.yaml`. Le vocabulaire est attribué
dans `THIRD_PARTY_NOTICES`. Aucun réseau acoustique entraîné des auteurs n'est utilisé.

## Partitions

Le README officiel renvoie à NVIDIA Tacotron 2. Le téléchargement fige son
commit `185cd24e046cc1304b4f8e564734d2498c6e2e6f` et les empreintes des listes.
Le script officiel `matcha/utils/data/ljspeech.py` crée un découpage aléatoire
98/2 sans liste test : cela ne permet pas d'identifier le run publié. Il n'est
pas repris ici. Faire confirmer les listes exactes avant de conclure à une
reproduction, et conserver la provenance des listes effectivement retenues.

## Écarts déclarés

- Le programme utilise un seul GPU ; la publication indique deux GPU et 500k updates.
- Intervalles de validation/checkpoint et nombre de workers choisis pour le projet.
- Aucun entraînement réel, WER, MOS ou RTF de modèle entraîné mesuré à la livraison.
- Tests CPU sur WAV artificiels et petits réseaux ; U-Net réel encore absent.
- espeak-ng et les bibliothèques peuvent modifier les sorties : archiver leurs versions.
- Mémoire d'inférence et d'entraînement sont des mesures distinctes.
- MOS nécessite un protocole d'écoute humain.

Les conditions de synthèse par défaut suivent la section 4 : température
0.667, Euler 2/4/10 étapes, débruiteur HiFi-GAN 0.00025. Les écarts de matériel
et de protocole doivent être consignés avec les résultats.
