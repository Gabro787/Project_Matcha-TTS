"""Synthèse texte -> mel -> WAV avec un checkpoint du modèle personnel."""
import argparse
from pathlib import Path
import json

import soundfile as sf
import torch

from data.processing import TextProcessor, denormalize_mel
from runtime import audio_config, file_hash, load_trained_model, seed_everything
from vocoder import HiFiGANVocoder


@torch.inference_mode()
def generate(model, tokens, audio, vocoder, device, steps=10, temperature=0.667, length_scale=1.0):
    tokens = tokens[None].to(device)
    lengths = torch.tensor([tokens.shape[-1]], device=device)
    generated = model.synthesize(tokens, lengths, steps, temperature, length_scale)
    frames = int(generated['lengths'][0])
    log_mel = denormalize_mel(generated['mel'][:, :, :frames], audio)
    waveform = vocoder(log_mel)[0] if vocoder else None
    return log_mel[0], waveform


def add_synthesis_arguments(parser):
    parser.add_argument('--checkpoint', required=True, help='Checkpoint local de confiance du modèle personnel.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--reference-root', help='Copie du dépôt officiel pour HiFi-GAN uniquement.')
    parser.add_argument('--vocoder-checkpoint', help='Checkpoint HiFi-GAN LJ_V1, clé generator.')
    parser.add_argument('--temperature', type=float, default=0.667)
    parser.add_argument('--length-scale', type=float, default=1.0)
    parser.add_argument('--denoiser-strength', type=float, default=0.00025)
    parser.add_argument('--seed', type=int, default=1234)


def load_vocoder(args, audio):
    if not args.reference_root or not args.vocoder_checkpoint:
        raise ValueError('--reference-root et --vocoder-checkpoint sont requis pour produire de l’audio.')
    if (audio.sample_rate, audio.n_mels, audio.hop_length, audio.win_length,
        audio.n_fft, audio.f_min, audio.f_max) != (22050, 80, 256, 1024, 1024, 0, 8000):
        raise ValueError('HiFi-GAN LJ_V1 exige les réglages audio LJ Speech de référence.')
    return HiFiGANVocoder(args.reference_root, args.vocoder_checkpoint, args.device, args.denoiser_strength)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_synthesis_arguments(parser)
    parser.add_argument('--text', required=True)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--output', default='benchmark_outputs/synthesis.wav')
    parser.add_argument('--mel-only', action='store_true', help='Enregistrer seulement un .pt de log-mel dénormalisé.')
    args = parser.parse_args()
    seed_everything(args.seed)
    model, config = load_trained_model(args.checkpoint, args.device)
    audio = audio_config(config)
    vocoder = None if args.mel_only else load_vocoder(args, audio)
    mel, waveform = generate(model, TextProcessor()(args.text), audio, vocoder, args.device,
                              args.steps, args.temperature, args.length_scale)
    target = Path(args.output)
    if args.mel_only:
        target = target.with_suffix('.pt')
    target.parent.mkdir(parents=True, exist_ok=True)
    if waveform is None:
        torch.save(mel.cpu(), target)
    else:
        sf.write(target, waveform.cpu().numpy(), audio.sample_rate, subtype='PCM_16')
    target.with_suffix('.json').write_text(json.dumps({
        'text': args.text, 'steps': args.steps, 'seed': args.seed,
        'temperature': args.temperature, 'length_scale': args.length_scale,
        'checkpoint_sha256': file_hash(args.checkpoint),
        'vocoder_sha256': file_hash(args.vocoder_checkpoint) if vocoder else None,
        'denoiser_strength': args.denoiser_strength if vocoder else None,
        'sample_rate': audio.sample_rate}, indent=2), encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
