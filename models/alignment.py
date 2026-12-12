import math

import torch


@torch.no_grad()
def maximum_path(scores, text_lengths, mel_lengths):
    """
    Cherche l'alignement monotone de score maximal.

    Args:
        scores: Scores texte-trame [B, L, T].
        text_lengths: Longueurs réelles du texte [B].
        mel_lengths: Longueurs réelles du mel [B].

    Returns:
        Alignement binaire [B, L, T], sans gradient.
    """
    # Le calcul discret se fait sur CPU, en float32.
    cpu_scores = scores.detach().float().cpu()
    paths = torch.zeros_like(cpu_scores)

    for b, (length, frames) in enumerate(zip(
        text_lengths.tolist(), mel_lengths.tolist()
    )):
        if not (1 <= length <= scores.size(1)):
            raise ValueError("Longueur de texte invalide.")
        if not (length <= frames <= scores.size(2)):
            raise ValueError("Le MAS exige au moins une trame par symbole.")

        current_scores = cpu_scores[b, :length, :frames]
        previous = torch.full((length,), float("-inf"))
        previous[0] = current_scores[0, 0]

        # Mémorise si le meilleur chemin arrive depuis le symbole précédent.
        came_from_previous = torch.zeros(
            length, frames, dtype=torch.bool
        )

        for t in range(1, frames):
            advance = torch.full_like(previous, float("-inf"))
            advance[1:] = previous[:-1]

            # En cas d'égalité, on reste sur le même symbole,
            # comme dans le retour arrière des auteurs.
            came_from_previous[:, t] = advance > previous
            previous = (
                torch.maximum(previous, advance) + current_scores[:, t]
            )

        # Le chemin doit finir au dernier symbole et à la dernière trame.
        i = length - 1
        for t in range(frames - 1, -1, -1):
            paths[b, i, t] = 1
            if t > 0 and came_from_previous[i, t]:
                i -= 1

    return paths.to(device=scores.device, dtype=scores.dtype)


def align_for_training(
    mu, log_durations, text_mask, text_lengths, mel, mel_lengths
):
    """
    Aligne le texte au mel et calcule les pertes de durée et de prior.

    Args:
        mu: Moyennes acoustiques par symbole [B, M, L].
        log_durations: Log-durées prédites [B, 1, L].
        text_mask: Masque du texte [B, 1, L].
        text_lengths: Longueurs réelles du texte [B].
        mel: Spectrogrammes cibles normalisés [B, M, T].
        mel_lengths: Longueurs réelles des spectrogrammes [B].

    Returns:
        Dictionnaire contenant l'alignement, les durées cibles,
        mu étendu, le masque audio et les deux pertes.
    """
    n_mels = mu.size(1)
    positions = torch.arange(mel.size(2), device=mel.device)
    mel_mask = (
        positions[None, :] < mel_lengths.to(mel.device)[:, None]
    ).unsqueeze(1).to(mu.dtype)

    # Calcul des scores en float32, même sous AMP ; le chemin reste discret.
    with torch.no_grad(), torch.autocast(device_type=mu.device.type, enabled=False):
        mu_float = mu.float()
        mel_float = mel.float()

        # Développe ||y - mu||² sans créer un tenseur [B, M, L, T].
        squared_distance = (
            mu_float.square().sum(dim=1).unsqueeze(-1)
            + mel_float.square().sum(dim=1).unsqueeze(1)
            - 2 * torch.matmul(mu_float.transpose(1, 2), mel_float)
        )
        scores = (
            -0.5 * squared_distance
            - 0.5 * n_mels * math.log(2 * math.pi)
        )

        alignment = maximum_path(
            scores, text_lengths, mel_lengths
        ).to(mu.dtype)

        target_durations = alignment.float().sum(dim=-1).unsqueeze(1)
        target_log_durations = (
            torch.log(target_durations + 1e-8) * text_mask
        )

    duration_loss = (
        (log_durations - target_log_durations).square() * text_mask
    ).sum() / text_mask.float().sum()

    # Important : cette multiplication reste dans le graphe de gradients.
    expanded_mu = torch.matmul(mu, alignment)

    prior_loss = (
        0.5
        * ((mel.float() - expanded_mu.float()).square() + math.log(2 * math.pi))
        * mel_mask
    ).sum() / (mel_mask.float().sum() * n_mels)

    return {
        "alignment": alignment,
        "target_durations": target_durations,
        "mu": expanded_mu,
        "mel_mask": mel_mask,
        "duration_loss": duration_loss,
        "prior_loss": prior_loss,
    }


@torch.no_grad()
def expand_for_synthesis(mu, log_durations, text_mask, length_scale=1.0):
    """
    Étend mu à partir des durées prédites, sans spectrogramme cible.

    Args:
        mu: Moyennes acoustiques [B, M, L].
        log_durations: Log-durées prédites [B, 1, L].
        text_mask: Masque du texte [B, 1, L].
        length_scale: Facteur de durée, positif ; 1 conserve le rythme prédit.

    Returns:
        mu étendu, masque audio, longueurs audio et alignement.
        La longueur paddée est un multiple de 4 pour le décodeur.
    """
    if length_scale <= 0:
        raise ValueError("length_scale doit être strictement positif.")

    durations = torch.ceil(
        torch.exp(log_durations) * text_mask * length_scale
    ).squeeze(1).long()

    mel_lengths = durations.sum(dim=1).clamp_min(1)
    max_length = int(mel_lengths.max().item())
    padded_length = ((max_length + 3) // 4) * 4

    positions = torch.arange(padded_length, device=mu.device)

    # Chaque symbole occupe un intervalle [début, fin[ de trames.
    ends = durations.cumsum(dim=1)
    starts = ends - durations
    alignment = (
        (positions[None, None, :] >= starts.unsqueeze(-1))
        & (positions[None, None, :] < ends.unsqueeze(-1))
    ).to(mu.dtype)

    mel_mask = (
        positions[None, :] < mel_lengths[:, None]
    ).unsqueeze(1).to(mu.dtype)

    expanded_mu = torch.matmul(mu, alignment)

    return expanded_mu, mel_mask, mel_lengths, alignment
