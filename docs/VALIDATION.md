# Vérifications de la livraison

Vérifications exécutées le 9 décembre 2026 sur CPU macOS ARM64.
Versions installées dans `TEST_ENVIRONMENT.txt` (Python 3.14).
Le serveur NVIDIA du groupe n'a pas été utilisé.

- Lot 3 seul : **27 tests réussis, 1 module d'intégration ignoré** car les
  fichiers des deux autres branches ne sont pas présents dans cette branche.
- Copie temporaire avec les vrais fichiers des branches lot 1/lot 2 aux
  commits indiqués dans `INTEGRATION.md` : **28 tests réussis**.
- Reprise après deux updates, puis passage d'une fin d'epoch : mêmes poids,
  moments Adam et compteur qu'un entraînement continu de six updates,
  avec tolérance numérique strictement nulle sur CPU.
- Signal sinusoïdal de test : log-mels identiques élément par élément à
  `matcha/utils/audio.py` de la référence figée.
- Inventaire et ordre des 178 symboles identiques à la référence.
- Les trois listes NVIDIA figées ont les SHA-256 attendus et les tailles
  12500/100/500.
- Les sept interfaces CLI répondent à `--help`.
- Notebook exécuté sans corpus : il indique correctement les étapes manquantes.
- Chargement du générateur HiFi-GAN et du débruiteur depuis la référence :
  signal de sortie fini, forme `[1,3072]`, avec poids aléatoires de test.
  Ces poids et cet audio ne sont pas livrés et ne valident pas la qualité vocale.

Les tests couvrent notamment normalisation, padding/masques, absence de
chevauchement des partitions, cache, rejet d'audio incompatible, trois pertes,
gradients, reprise, synthèse et calcul du RTF/WER sur exemples contrôlés.

Non exécutés : entraînement réel sur LJ Speech, vrai U-Net du lot 2,
chemin CUDA/AMP, checkpoint HiFi-GAN préentraîné, Whisper medium et écoute MOS.
Ces vérifications nécessitent les données, poids, matériel et composants finaux.
