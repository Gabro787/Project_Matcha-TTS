from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from data.dataset import (LJSpeechDataset, Record, collate_batch, read_filelist,
                          validate_splits)
from data.processing import (AudioConfig, SYMBOLS, TextProcessor, denormalize_mel,
                             load_audio, mel_spectrogram)
from runtime import audio_config
from scripts.prepare_filelists import prepare
from scripts.compute_statistics import compute


def test_vocabulary_and_blank():
    assert len(SYMBOLS) == 178
    ids = TextProcessor().encode_phonemes('həloʊ')
    assert ids.dtype == torch.long
    assert ids.numel() == 11
    assert torch.count_nonzero(ids[::2]) == 0


@pytest.mark.parametrize('phones', ['', '☃'])
def test_invalid_phones(phones):
    with pytest.raises(ValueError):
        TextProcessor().encode_phonemes(phones)


def test_real_english_phonemization():
    from phonemizer.backend import EspeakBackend
    if not EspeakBackend.is_available():
        pytest.skip('Installer espeak-ng ou espeakng-loader pour ce test.')
    ids = TextProcessor()('Hello, Dr. Smith!')
    assert ids.numel() > 5
    assert ids.max() < 178


def test_audio_mel_normalization(corpus):
    config = audio_config(corpus)
    record = read_filelist(corpus['data']['train'], corpus['data']['root'])[0]
    audio = load_audio(record.wav, config)
    raw = mel_spectrogram(audio, config, normalize=False)
    normalized = mel_spectrogram(audio, config)
    assert raw.shape == (80, 11025 // 256)
    assert torch.isfinite(normalized).all()
    torch.testing.assert_close(denormalize_mel(normalized, config), raw)


@pytest.mark.parametrize('rate,channels', [(16000, 1), (22050, 2)])
def test_reject_wrong_audio(tmp_path, rate, channels):
    path = tmp_path / 'bad.wav'
    sf.write(path, np.zeros((1000, channels)), rate)
    with pytest.raises(ValueError):
        load_audio(path, AudioConfig())


def test_short_audio():
    with pytest.raises(ValueError):
        mel_spectrogram(torch.zeros(100), AudioConfig())


def test_collate_padding():
    items = [{'x': torch.tensor([1, 2]), 'y': torch.ones(80, 7), 'id': 'a', 'text': 'a'},
             {'x': torch.tensor([3]), 'y': torch.ones(80, 5), 'id': 'b', 'text': 'b'}]
    batch = collate_batch(items)
    assert batch['y'].shape == (2, 80, 8)
    assert batch['y_lengths'].tolist() == [7, 5]
    assert batch['x_lengths'].tolist() == [2, 1]
    assert batch['y_mask'].sum() == 12
    assert batch['y'][1, :, 5:].count_nonzero() == 0
    assert batch['x'][1, 1] == 0


def test_no_split_overlap(corpus):
    splits = {name: read_filelist(corpus['data'][name], corpus['data']['root'])
              for name in ('train', 'val', 'test')}
    validate_splits(splits)
    splits['test'] = [splits['train'][0]]
    with pytest.raises(ValueError, match='Chevauchement'):
        validate_splits(splits)


def test_duplicate_ids(corpus, tmp_path):
    path = tmp_path / 'duplicate.txt'
    row = Path(corpus['data']['train']).read_text().splitlines()[0]
    path.write_text(row + '\n' + row)
    with pytest.raises(ValueError, match='dupliqué'):
        read_filelist(path, corpus['data']['root'])


def test_import_preserves_partitions_and_text(corpus, tmp_path):
    provenance = prepare(corpus['data']['root'], {k: corpus['data'][k] for k in ('train', 'val', 'test')},
                         tmp_path / 'lists', 'fixture-test')
    assert provenance['splits']['train']['count'] == 5
    assert provenance['unused_metadata_ids'] == 0
    for name in ('train', 'val', 'test'):
        assert (tmp_path / 'lists' / f'{name}.txt').read_text() == Path(corpus['data'][name]).read_text()


def test_dataset_cache_and_invalid_mas(corpus, tmp_path):
    records = read_filelist(corpus['data']['train'], corpus['data']['root'])
    dataset = LJSpeechDataset(records, audio_config(corpus), tmp_path / 'cache',
                              text_processor=lambda _: torch.tensor([1, 2]))
    first, second = dataset[0], dataset[0]
    torch.testing.assert_close(first['y'], second['y'])
    assert len(list((tmp_path / 'cache').glob('*.pt'))) == 1
    dataset.text_processor = lambda _: torch.ones(1000, dtype=torch.long)
    with pytest.raises(ValueError, match='MAS'):
        dataset[0]


def test_stats_use_train_only(corpus):
    result = compute(corpus)
    assert result['partition'] == 'train'
    assert result['values'] == 5 * 80 * (11025 // 256)
    assert result['mel_std'] > 0
