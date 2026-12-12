"""Partitions explicites, cache vérifiable et padding compatible U-Net."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile

import torch
from torch.utils.data import Dataset

from data.processing import TextProcessor, load_audio, mel_spectrogram


@dataclass(frozen=True)
class Record:
    uid: str
    wav: Path
    text: str


def read_filelist(path, root):
    """Format auteurs : chemin.wav|texte. L'audio est relocalisé par ID LJ."""
    records, seen = [], set()
    root = Path(root)
    for line_no, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split('|')
        if len(parts) != 2 or not all(p.strip() for p in parts):
            raise ValueError(f'{path}:{line_no} : attendu chemin.wav|texte.')
        uid = Path(parts[0].strip().replace('\\', '/')).stem
        if uid in seen:
            raise ValueError(f'{path} : ID dupliqué {uid}.')
        seen.add(uid)
        wav = root / 'wavs' / f'{uid}.wav'
        if not wav.is_file():
            raise FileNotFoundError(wav)
        records.append(Record(uid, wav, parts[1].strip()))
    if not records:
        raise ValueError(f'Partition vide : {path}')
    return records


def validate_splits(splits):
    """Vérifie IDs ET fichiers résolus, y compris les liens symboliques."""
    seen_ids, seen_files = {}, {}
    for name, records in splits.items():
        if not records:
            raise ValueError(f'Partition vide : {name}')
        for item in records:
            key = str(item.wav.resolve())
            if item.uid in seen_ids or key in seen_files:
                previous = seen_ids.get(item.uid, seen_files.get(key))
                raise ValueError(f'Chevauchement/doublon {item.uid} : {previous} et {name}.')
            seen_ids[item.uid] = name
            seen_files[key] = name


class LJSpeechDataset(Dataset):
    def __init__(self, records, audio_config, cache_dir=None, text_processor=None):
        self.records = records
        self.audio_config = audio_config
        self.text_processor = text_processor or TextProcessor()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        item = self.records[index]
        stat = item.wav.stat()
        signature = json.dumps([str(item.wav.resolve()), stat.st_size, stat.st_mtime_ns,
                                asdict(self.audio_config), 'mel-v1'], sort_keys=True)
        cache = self.cache_dir / (sha256(signature.encode()).hexdigest() + '.pt') if self.cache_dir else None
        if cache and cache.is_file():
            mel = torch.load(cache, map_location='cpu', weights_only=True)
        else:
            mel = mel_spectrogram(load_audio(item.wav, self.audio_config), self.audio_config)
            if cache:
                fd, temp = tempfile.mkstemp(dir=cache.parent, suffix='.tmp')
                os.close(fd)
                try:
                    torch.save(mel, temp)
                    os.replace(temp, cache)
                finally:
                    Path(temp).unlink(missing_ok=True)
        tokens = self.text_processor(item.text).clone()
        if mel.shape[-1] < tokens.numel():
            raise ValueError(f'{item.uid} : MAS exige au moins une trame par symbole ({mel.shape[-1]} < {tokens.numel()}).')
        return {'x': tokens, 'y': mel, 'id': item.uid, 'text': item.text}


def collate_batch(items):
    if not items:
        raise ValueError('Batch vide.')
    x_lengths = torch.tensor([i['x'].numel() for i in items], dtype=torch.long)
    y_lengths = torch.tensor([i['y'].shape[-1] for i in items], dtype=torch.long)
    frames = ((int(y_lengths.max()) + 3) // 4) * 4
    x = torch.zeros(len(items), int(x_lengths.max()), dtype=torch.long)
    y = torch.zeros(len(items), items[0]['y'].shape[0], frames)
    for b, item in enumerate(items):
        x[b, :x_lengths[b]] = item['x']
        y[b, :, :y_lengths[b]] = item['y']
    return {'x': x, 'x_lengths': x_lengths, 'y': y, 'y_lengths': y_lengths,
            'x_mask': (torch.arange(x.shape[-1])[None] < x_lengths[:, None]).unsqueeze(1),
            'y_mask': (torch.arange(frames)[None] < y_lengths[:, None]).unsqueeze(1),
            'ids': [i['id'] for i in items], 'texts': [i['text'] for i in items]}
