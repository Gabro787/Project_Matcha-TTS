"""Moyenne/écart-type sur train uniquement, avant normalisation et padding."""
import argparse
import json

from data.dataset import read_filelist
from data.processing import load_audio, mel_spectrogram
from runtime import audio_config, load_config


def compute(config):
    audio = audio_config(config)
    total, squares, count = 0.0, 0.0, 0
    for record in read_filelist(config['data']['train'], config['data']['root']):
        values = mel_spectrogram(load_audio(record.wav, audio), audio, normalize=False).double()
        total += values.sum().item()
        squares += values.square().sum().item()
        count += values.numel()
    mean = total / count
    return {'mel_mean': mean, 'mel_std': max(0, squares / count - mean**2)**0.5,
            'values': count, 'partition': 'train'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ljspeech.yaml')
    args = parser.parse_args()
    print(json.dumps(compute(load_config(args.config)), indent=2))


if __name__ == '__main__':
    main()
