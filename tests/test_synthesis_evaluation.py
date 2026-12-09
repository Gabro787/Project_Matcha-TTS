from types import SimpleNamespace

import pytest
import torch

from data.dataset import Record
from data.processing import AudioConfig
from evaluate import benchmark, compute_wer, summarize
from synthesize import generate
from vocoder import HiFiGANVocoder


class FakeModel:
    def synthesize(self, x, lengths, steps, temperature, length_scale):
        return {'mel': torch.zeros(1, 80, 12), 'lengths': torch.tensor([9])}


def fake_vocoder(mel):
    assert mel.shape == (1, 80, 9)
    torch.testing.assert_close(mel, torch.full_like(mel, -5.536622))
    return torch.zeros(1, mel.shape[-1] * 256)


def test_synthesis_crops_and_denormalizes():
    mel, audio = generate(FakeModel(), torch.tensor([1, 2]), AudioConfig(), fake_vocoder, 'cpu')
    assert mel.shape == (80, 9)
    assert audio.numel() == 9 * 256


def test_vocoder_passes_2d_audio_to_denoiser():
    wrapper = HiFiGANVocoder.__new__(HiFiGANVocoder)
    wrapper.generator = lambda mel: torch.zeros(mel.shape[0], 1, mel.shape[-1] * 256)
    def denoise(audio, strength):
        assert audio.ndim == 2
        return audio
    wrapper.denoiser = denoise
    wrapper.strength = .00025
    assert wrapper(torch.zeros(1, 80, 9)).shape == (1, 9 * 256)


def test_rtf_definitions():
    result = summarize([{'seconds': 1, 'audio_seconds': 2}, {'seconds': 2, 'audio_seconds': 2}])
    assert result['rtf_mean'] == .75
    assert result['rtf_std'] == .25
    assert result['rtf_total'] == .75


def test_corpus_wer():
    assert compute_wer(['one two', 'three'], ['one', 'three']) == pytest.approx(100 / 3)


def test_benchmark_writes_all_conditions(tmp_path):
    args = SimpleNamespace(output=str(tmp_path), steps=[2, 4, 10], warmup=1,
                            device='cpu', seed=12, temperature=.667, length_scale=1.)
    records = [Record('test', tmp_path / 'unused.wav', 'Hi.')]
    metrics, samples = benchmark(FakeModel(), [torch.tensor([1, 2])], records,
                                  AudioConfig(), fake_vocoder, args)
    assert set(metrics) == {'2', '4', '10'}
    assert len(samples) == 3
    assert len(list(tmp_path.glob('steps_*/*.wav'))) == 3
    assert all(v['wer_percent'] is None for v in metrics.values())
