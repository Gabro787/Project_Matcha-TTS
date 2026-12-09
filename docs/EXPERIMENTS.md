# Expériences après intégration

Avant le long entraînement, archiver commits, configuration, provenance des
partitions, versions Python/PyTorch/CUDA/espeak-ng et matériel. Vérifier les
trois pertes et gradients, puis une interruption/reprise sur le même matériel.
Surapprendre quelques exemples de train sans consulter test. Mesurer le temps
par update pour estimer le budget. Conserver les courbes de `metrics.jsonl`.

## Mesures objectives

Choisir le checkpoint sur validation, puis le conserver pour test. Utiliser
les mêmes phrases et graines à 2, 4 et 10 étapes. Rapporter moyenne et
écart-type du RTF par phrase ; le ratio des temps totaux est une autre mesure.
Séparer paramètres acoustiques et vocodeur, mémoire d'entraînement et d'inférence.

Le WER optionnel utilise Whisper medium et sa normalisation anglaise. Les
transcriptions sont enregistrées par phrase et condition ; le WER est calculé
sur le corpus et pas moyenné par phrase. Archiver les versions et décrire
les différences de protocole avec la publication. Le WER ne suffit pas à
évaluer la naturalité de la voix.

## MOS manuel

Utiliser les mêmes phrases par condition, anonymiser les stimuli, randomiser
l'ordre par auditeur et fixer une normalisation sonore documentée. Recueillir
des notes de naturalité 1 à 5. Déclarer auditeurs, langue, matériel d'écoute,
critères d'exclusion, répartition des phrases et incertitude sur les scores.
Des MOS issus de populations/protocoles différents ne sont pas directement comparables.

## Rapport et démo

Séparer vos mesures de celles de l'article. Indiquer updates, nombre d'exemples,
matériel, partitions, batch, vocodeur et écarts d'entraînement. Démontrer
texte -> batch -> modèle -> mel -> audio ; expliquer MAS, pertes et effet
du nombre d'étapes. Le notebook fourni donne un point de départ.
