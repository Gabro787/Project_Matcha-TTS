"""Importer les partitions de référence, sans créer de découpage aléatoire."""
import argparse
from pathlib import Path
import json

from data.dataset import read_filelist, validate_splits
from runtime import file_hash


def prepare(root, sources, output, reference):
    splits = {name: read_filelist(path, root) for name, path in sources.items()}
    validate_splits(splits)
    # Contrôle des IDs contre les métadonnées du corpus.
    metadata = Path(root) / 'metadata.csv'
    available = {line.split('|', 1)[0] for line in metadata.read_text(encoding='utf-8').splitlines() if line.strip()}
    used = {item.uid for rows in splits.values() for item in rows}
    if used - available:
        raise ValueError(f'IDs absents de metadata.csv : {sorted(used - available)[:10]}')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provenance = {'reference': reference, 'metadata_sha256': file_hash(metadata),
                  'unused_metadata_ids': len(available - used), 'splits': {}}
    for name, records in splits.items():
        target = output / f'{name}.txt'
        target.write_text(''.join(f'wavs/{r.uid}.wav|{r.text}\n' for r in records), encoding='utf-8')
        provenance['splits'][name] = {'count': len(records), 'source_sha256': file_hash(sources[name]),
                                      'output_sha256': file_hash(target)}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, help='LJSpeech-1.1 contenant wavs/ et metadata.csv.')
    for name in ('train', 'val', 'test'):
        parser.add_argument(f'--{name}', required=True, help='Liste de référence chemin.wav|texte.')
    parser.add_argument('--reference', required=True, help='URL + commit/source des listes utilisées.')
    parser.add_argument('--output', default='filelists')
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, {k: getattr(args, k) for k in ('train', 'val', 'test')},
                             args.output, args.reference), indent=2))


if __name__ == '__main__':
    main()
