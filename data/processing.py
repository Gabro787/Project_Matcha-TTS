"""Prétraitement compatible avec les réglages Matcha-TTS LJ Speech.

Référence et écarts documentés dans docs/REFERENCE.md.
"""
from dataclasses import dataclass
from functools import lru_cache
import re

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

# Ordre du vocabulaire des auteurs : ne pas trier ni dédupliquer.
# Données adaptées de matcha/text/symbols.py (MIT, voir THIRD_PARTY_NOTICES).
SYMBOLS = list('_' + ';:,.!?¡¿—…"«»“” ' +
               'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz' +
               "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ")
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ABBREVIATIONS = dict(mrs='misess', mr='mister', dr='doctor', st='saint',
                     co='company', jr='junior', maj='major', gen='general',
                     drs='doctors', rev='reverend', lt='lieutenant', hon='honorable',
                     sgt='sergeant', capt='captain', esq='esquire', ltd='limited',
                     col='colonel', ft='fort')


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 8000.0
    mel_mean: float = -5.536622
    mel_std: float = 2.116101

    def __post_init__(self):
        if not (0 < self.hop_length <= self.win_length <= self.n_fft):
            raise ValueError('Exiger 0 < hop_length <= win_length <= n_fft.')
        if self.mel_std <= 0 or self.n_mels <= 0:
            raise ValueError('mel_std et n_mels doivent être positifs.')
        if not (0 <= self.f_min < self.f_max <= self.sample_rate / 2):
            raise ValueError('Fréquences mel invalides.')


@lru_cache(maxsize=1)
def _phonemizer():
    from phonemizer.backend import EspeakBackend
    try:
        return EspeakBackend('en-us', preserve_punctuation=True,
                             with_stress=True, language_switch='remove-flags')
    except RuntimeError as exc:
        raise RuntimeError('Installer espeak-ng (apt install espeak-ng ou brew install espeak-ng).') from exc


class TextProcessor:
    def __init__(self, add_blank=True):
        self.add_blank = add_blank

    @lru_cache(maxsize=32768)
    def __call__(self, text):
        from unidecode import unidecode
        text = unidecode(text).lower()
        for short, full in ABBREVIATIONS.items():
            text = re.sub(r'\b' + short + r'\.', full, text, flags=re.IGNORECASE)
        phones = _phonemizer().phonemize([text], strip=True, njobs=1)[0]
        phones = re.sub(r'\s+', ' ', re.sub(r'[\[\](){}]', '', phones))
        return self.encode_phonemes(phones)

    def encode_phonemes(self, phones):
        if not phones.strip():
            raise ValueError('Texte/phonèmes vides.')
        unknown = set(phones) - SYMBOL_TO_ID.keys()
        if unknown:
            raise ValueError(f'Phonèmes hors vocabulaire : {sorted(unknown)}')
        ids = [SYMBOL_TO_ID[s] for s in phones]
        if self.add_blank:
            sequence = [0] * (2 * len(ids) + 1)
            sequence[1::2] = ids
            ids = sequence
        return torch.tensor(ids, dtype=torch.long)


def load_audio(path, config):
    audio, rate = sf.read(path, dtype='float32', always_2d=True)
    if rate != config.sample_rate or audio.shape[1] != 1:
        raise ValueError(f'{path} : attendu mono {config.sample_rate} Hz, reçu {audio.shape[1]} canaux / {rate} Hz.')
    if not np.isfinite(audio).all() or np.max(np.abs(audio), initial=0) > 1:
        raise ValueError(f'{path} : signal non fini ou hors [-1, 1].')
    return torch.from_numpy(audio[:, 0].copy())


@lru_cache(maxsize=16)
def _mel_basis(config):
    basis = librosa.filters.mel(sr=config.sample_rate, n_fft=config.n_fft,
                               n_mels=config.n_mels, fmin=config.f_min,
                               fmax=config.f_max, htk=False, norm='slaney')
    return torch.from_numpy(basis)


def mel_spectrogram(audio, config, normalize=True):
    """Magnitude STFT, filtre mel Slaney, log naturel puis normalisation.

    Pas de resampling ni de trimming implicites. Padding réfléchi explicite,
    center=False et epsilon 1e-9 sous la racine, comme la référence.
    """
    pad = (config.n_fft - config.hop_length) // 2
    if audio.ndim != 1 or audio.numel() <= pad:
        raise ValueError('Signal mono trop court pour le padding réfléchi.')
    signal = F.pad(audio[None, None], (pad, pad), mode='reflect').squeeze(1)
    spectrum = torch.stft(signal, config.n_fft, config.hop_length,
                          config.win_length,
                          window=torch.hann_window(config.win_length, device=audio.device),
                          center=False, return_complex=True)
    magnitude = torch.sqrt(spectrum.real.square() + spectrum.imag.square() + 1e-9)
    mel = _mel_basis(config).to(audio.device) @ magnitude
    mel = mel.clamp_min(1e-5).log().squeeze(0)
    return (mel - config.mel_mean) / config.mel_std if normalize else mel


def denormalize_mel(mel, config):
    return mel * config.mel_std + config.mel_mean
