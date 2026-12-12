from pathlib import Path
import math

import numpy as np
import pytest
import soundfile as sf

from runtime import load_config


@pytest.fixture(scope='session', autouse=True)
def optional_portable_espeak():
    # Permet les tests sur une machine sans installation système d'espeak-ng.
    from phonemizer.backend import EspeakBackend
    if not EspeakBackend.is_available():
        try:
            import espeakng_loader
            from phonemizer.backend.espeak.wrapper import EspeakWrapper
            EspeakWrapper.set_library(espeakng_loader.get_library_path())
            if hasattr(EspeakWrapper, 'set_data_path'):
                EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        except ImportError:
            pass


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / 'LJSpeech-1.1'
    (root / 'wavs').mkdir(parents=True)
    metadata = []
    paths = {}
    for split, count in [('train', 5), ('val', 2), ('test', 1)]:
        rows = []
        for i in range(count):
            uid = f'LJ{split}{i}'
            signal = .15 * np.sin(2 * math.pi * (200 + i * 10) * np.arange(11025) / 22050)
            sf.write(root / 'wavs' / f'{uid}.wav', signal, 22050)
            rows.append(f'wavs/{uid}.wav|Hi.\n')
            metadata.append(f'{uid}|Hi.|Hi.\n')
        path = tmp_path / f'{split}.txt'
        path.write_text(''.join(rows), encoding='utf-8')
        paths[split] = str(path)
    (root / 'metadata.csv').write_text(''.join(metadata), encoding='utf-8')
    config = load_config(Path(__file__).parents[1] / 'configs/ljspeech.yaml')
    config['data'] = {'root': str(root), **paths, 'cache_dir': str(tmp_path / 'cache')}
    config['train'].update(device='cpu', batch_size=2, num_workers=0, amp=False,
                            max_updates=4, validate_every=2, checkpoint_every=1,
                            log_every=100, output_dir=str(tmp_path / 'run'))
    return config
