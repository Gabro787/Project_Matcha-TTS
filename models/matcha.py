"""Assemblage du lot 3 ; aucun décodeur de remplacement en production."""
from importlib import import_module

import torch
from torch import nn


class MatchaTTS(nn.Module):
    def __init__(self, encoder, decoder, sigma_min=1e-4):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.sigma_min = sigma_min

    def forward(self, x, x_lengths, y, y_lengths):
        from models.alignment import align_for_training
        from models.flow_matching import compute_ot_cfm, compute_cfm_loss
        mu, log_durations, text_mask = self.encoder(x, x_lengths)
        aligned = align_for_training(mu, log_durations, text_mask, x_lengths, y, y_lengths)
        mask, mu_y = aligned['mel_mask'], aligned['mu']
        t = torch.rand(y.shape[0], device=y.device, dtype=y.dtype)
        xt, target = compute_ot_cfm(torch.randn_like(y), y, t, self.sigma_min)
        predicted = self.decoder(xt * mask, t, mu_y, mask)
        if predicted.shape != y.shape:
            raise ValueError('Le décodeur doit renvoyer une vitesse [B, M, T].')
        cfm_loss = compute_cfm_loss(predicted, target, mask)
        duration, prior = aligned['duration_loss'], aligned['prior_loss']
        return {'loss': duration + prior + cfm_loss, 'duration_loss': duration,
                'prior_loss': prior, 'cfm_loss': cfm_loss}

    @torch.inference_mode()
    def synthesize(self, x, x_lengths, n_steps=10, temperature=0.667, length_scale=1.0):
        from models.alignment import expand_for_synthesis
        from models.flow_matching import euler_solver
        if temperature < 0 or n_steps <= 0 or int(n_steps) != n_steps:
            raise ValueError('temperature >= 0 et n_steps entier positif requis.')
        mu, durations, mask = self.encoder(x, x_lengths)
        mu, mask, lengths, _ = expand_for_synthesis(mu, durations, mask, length_scale)
        mel = euler_solver(self.decoder, torch.randn_like(mu) * temperature, mu, mask, n_steps)
        return {'mel': mel, 'lengths': lengths}


def build_model(config):
    try:
        from models.text_encoder import TextEncoder
        import_module('models.alignment')
        import_module('models.flow_matching')
    except ModuleNotFoundError as exc:
        raise RuntimeError('Fusionner les branches feature/text-alignment et feature/decoder-flow pour utiliser le modèle complet.') from exc
    target = config['decoder']['target']
    module, name = target.split(':')
    try:
        decoder_class = getattr(import_module(module), name)
    except (ModuleNotFoundError, AttributeError) as exc:
        raise RuntimeError(f'Décodeur {target} absent. Le lot 2 doit fournir son U-Net ; ajuster model.decoder dans la configuration.') from exc
    return MatchaTTS(TextEncoder(**config['encoder']),
                     decoder_class(**config['decoder'].get('kwargs', {})),
                     config.get('sigma_min', 1e-4))
