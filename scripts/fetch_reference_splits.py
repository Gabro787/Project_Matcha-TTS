"""Télécharger les listes LJ Speech standard, avec commit et SHA-256 figés.

Le README Matcha-TTS renvoie à NVIDIA Tacotron 2. Ces listes sont une base
traçable ; la correspondance avec le run de l'article reste à confirmer.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json
from urllib.request import urlopen

COMMIT = '185cd24e046cc1304b4f8e564734d2498c6e2e6f'
BASE = f'https://raw.githubusercontent.com/NVIDIA/tacotron2/{COMMIT}/filelists'
EXPECTED = {
    'train': ('f2fbef628e915bae818034e38a45e398157f1d166e63d521246f9c37fe62197d', 12500),
    'val': ('d36c4e1cf9aaaf72a87da670f1414b63da9783f7b0e7fc36877415bd49619064', 100),
    'test': ('3e63b103aac891dcf8a8f706f9bad6e583626180e371f049951db9ef67a58dde', 500),
}


def verify(name, payload):
    digest, count = EXPECTED[name]
    if sha256(payload).hexdigest() != digest or len(payload.decode('utf-8').splitlines()) != count:
        raise ValueError(f'Intégrité de la liste {name} incorrecte.')


def fetch(output):
    # Valider toutes les réponses avant d'écrire les listes.
    contents = {}
    for name in EXPECTED:
        with urlopen(f'{BASE}/ljs_audio_text_{name}_filelist.txt', timeout=60) as response:
            contents[name] = response.read()
        verify(name, contents[name])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in contents.items():
        (output / f'{name}.txt').write_bytes(payload)
    (output / 'source.json').write_text(json.dumps({'repository': 'https://github.com/NVIDIA/tacotron2',
                                                   'commit': COMMIT, 'expected': EXPECTED}, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='external/reference-filelists')
    args = parser.parse_args()
    fetch(args.output)
    print(f'Listes 12500/100/500 vérifiées dans {args.output}.')


if __name__ == '__main__':
    main()
