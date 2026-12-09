"""HiFi-GAN externe : seuls le vocodeur et son débruiteur sont réutilisés."""
from importlib import import_module, util
from pathlib import Path
import sys

import torch


class HiFiGANVocoder:
    def __init__(self, reference_root, checkpoint, device, strength=0.00025):
        if strength < 0:
            raise ValueError('denoiser_strength doit être positif ou nul.')
        root = Path(reference_root).resolve() / 'matcha' / 'hifigan'
        if not (root / '__init__.py').is_file():
            raise FileNotFoundError(f'{root} absent : fournir le dépôt officiel Matcha-TTS avec --reference-root.')
        name = '_external_matcha_hifigan'
        spec = util.spec_from_file_location(name, root / '__init__.py', submodule_search_locations=[str(root)])
        package = util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
        Generator = import_module(name + '.models').Generator
        AttrDict = import_module(name + '.env').AttrDict
        Denoiser = import_module(name + '.denoiser').Denoiser
        config = import_module(name + '.config').v1
        self.generator = Generator(AttrDict(config)).to(device)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.generator.load_state_dict(state['generator'])
        self.generator.eval()
        self.generator.remove_weight_norm()
        self.denoiser = Denoiser(self.generator, mode='zeros').to(device).eval() if strength else None
        self.strength = strength

    @torch.inference_mode()
    def __call__(self, log_mel):
        # L'entrée est le log-mel DÉNORMALISÉ, pas le mel linéaire.
        audio = self.generator(log_mel).squeeze(1).clamp(-1, 1)
        if self.denoiser is not None:
            audio = self.denoiser(audio, strength=self.strength)
        return audio.reshape(log_mel.shape[0], -1).clamp(-1, 1)
