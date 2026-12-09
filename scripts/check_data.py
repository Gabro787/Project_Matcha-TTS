"""Vérifier les partitions et exécuter un batch sans les lots 1 et 2."""
import argparse
import json

from data.dataset import LJSpeechDataset, collate_batch, read_filelist, validate_splits
from runtime import audio_config, load_config


def check(config, all_items=False):
    splits = {name: read_filelist(config['data'][name], config['data']['root'])
              for name in ('train', 'val', 'test')}
    validate_splits(splits)
    dataset = LJSpeechDataset(splits['train'], audio_config(config), config['data'].get('cache_dir'))
    batch = collate_batch([dataset[i] for i in range(min(config['train']['batch_size'], len(dataset)))])
    print(json.dumps({'counts': {k: len(v) for k, v in splits.items()},
                      'shapes': {k: list(v.shape) for k, v in batch.items() if hasattr(v, 'shape')}}, indent=2))
    if all_items:
        for name, records in splits.items():
            data = LJSpeechDataset(records, audio_config(config), config['data'].get('cache_dir'))
            for index in range(len(data)):
                data[index]
            print(f'{name} : {len(data)} exemples vérifiés et mels mis en cache.')
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ljspeech.yaml')
    parser.add_argument('--all', action='store_true', help='Vérifier chaque exemple et construire le cache mel.')
    args = parser.parse_args()
    check(load_config(args.config), args.all)


if __name__ == '__main__':
    main()
