# Contrat d'intégration

Signatures vérifiées sur les branches :

- `feature/text-alignment` : `c5987d3946d72051d31cc69ee6263f0a96424a17` ;
- `feature/decoder-flow` : `13a8400dc0834f48a3fed20e9b7ad02beb23627b`.

| Composant | Entrée | Sortie |
| --- | --- | --- |
| Dataset/collate | Texte/WAV | `x [B,L]`, `x_lengths [B]`, `y [B,80,T]`, `y_lengths [B]` |
| `TextEncoder.forward` | x et longueurs | mu `[B,80,L]`, log-durées `[B,1,L]`, masque `[B,1,L]` |
| `align_for_training` | mu, log-durées, masque texte, longueurs texte, mel, longueurs mel | dictionnaire avec mu étendu, masque mel, pertes durée et prior |
| Décodeur à fournir | x_t `[B,80,T]`, t `[B]`, mu `[B,80,T]`, masque `[B,1,T]` | vitesse `[B,80,T]` |
| `MatchaTTS.forward` | Les quatre tenseurs du batch | `loss`, `duration_loss`, `prior_loss`, `cfm_loss` |
| `MatchaTTS.synthesize` | Texte, longueurs, réglages | mel normalisé `[B,80,T]`, longueurs `[B]` |

Le solveur Euler appelle le décodeur dans l'ordre **x_t, t, mu, mask**.
Si le U-Net adopte un autre ordre, ajouter un adaptateur explicite et testé.
Tous les mels internes sont normalisés et paddés à zéro, hors pertes via les
masques. Le nombre de canaux doit correspondre entre données et réseaux.
T est un multiple de 4 pour les deux downsamplings prévus.

Le lot 1 détache les caractéristiques du prédicteur de durées ; le MAS est
discret et détaché. L'expansion de mu conserve les gradients acoustiques.

Après fusion : lancer pytest, configurer le vrai U-Net, lancer 10 updates et
tester la reprise. Ensuite, surapprendre quelques exemples de train, inspecter
alignements/courbes et écouter avant le corpus complet. Un test avec le petit
décodeur de test ne valide ni le U-Net réel ni la qualité d'un futur checkpoint.
