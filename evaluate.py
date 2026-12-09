"""Benchmarks 2/4/10 étapes : RTF incluant HiFi-GAN, paramètres et WER optionnel."""
import argparse
from pathlib import Path
import json
import platform
import statistics
import subprocess
import time

import soundfile as sf
import torch

from data.dataset import read_filelist, validate_splits
from data.processing import TextProcessor
from runtime import (audio_config, file_hash, load_trained_model, seed_everything,
                     synchronize)
from synthesize import add_synthesis_arguments, generate, load_vocoder


def summarize(samples):
    rtfs = [s['seconds'] / s['audio_seconds'] for s in samples]
    return {'utterances': len(samples), 'rtf_mean': statistics.mean(rtfs),
            'rtf_std': statistics.pstdev(rtfs),
            'rtf_total': sum(s['seconds'] for s in samples) / sum(s['audio_seconds'] for s in samples)}


def compute_wer(references, hypotheses):
    import jiwer
    if len(references) != len(hypotheses) or not references:
        raise ValueError('Références et transcriptions doivent être non vides et alignées.')
    return 100 * jiwer.wer(references, hypotheses)


def benchmark(model, tokens, records, audio, vocoder, args):
    """Exclut chargement/phonémisation/écriture disque ; synchronise l'accélérateur."""
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report, all_samples = {}, []
    for steps in args.steps:
        for _ in range(args.warmup):
            generate(model, tokens[0], audio, vocoder, args.device, steps, args.temperature, args.length_scale)
        synchronize(args.device)
        if torch.device(args.device).type == 'cuda':
            torch.cuda.reset_peak_memory_stats(args.device)
        samples = []
        target = output / f'steps_{steps}'
        target.mkdir(exist_ok=True)
        for index, (item, text_tokens) in enumerate(zip(records, tokens)):
            # Même graine par phrase pour comparer les nombres d'étapes.
            seed_everything(args.seed + index)
            synchronize(args.device)
            started = time.perf_counter()
            _, waveform = generate(model, text_tokens, audio, vocoder, args.device,
                                    steps, args.temperature, args.length_scale)
            synchronize(args.device)
            elapsed = time.perf_counter() - started
            duration = waveform.numel() / audio.sample_rate
            if duration <= 0:
                raise ValueError('Audio généré vide.')
            path = target / f'{item.uid}.wav'
            sf.write(path, waveform.cpu().numpy(), audio.sample_rate, subtype='PCM_16')
            samples.append({'id': item.uid, 'reference': item.text, 'path': str(path),
                            'steps': steps, 'seconds': elapsed, 'audio_seconds': duration})
        metrics = summarize(samples)
        metrics['inference_peak_allocated_bytes'] = (
            torch.cuda.max_memory_allocated(args.device) if torch.device(args.device).type == 'cuda' else None)
        metrics['wer_percent'] = None
        report[str(steps)] = metrics
        all_samples.extend(samples)
    return report, all_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_synthesis_arguments(parser)
    parser.add_argument('--steps', nargs='+', type=int, default=[2, 4, 10])
    parser.add_argument('--test-filelist', help='Par défaut : partition test enregistrée dans le checkpoint.')
    parser.add_argument('--data-root', help='Permet de relocaliser le corpus.')
    parser.add_argument('--output', default='benchmark_outputs/evaluation')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--max-items', type=int, help='Débogage seulement : sous-ensemble déclaré dans le rapport.')
    parser.add_argument('--asr', choices=['none', 'whisper-medium'], default='none')
    args = parser.parse_args()
    if args.warmup < 0 or any(s <= 0 for s in args.steps) or len(set(args.steps)) != len(args.steps):
        parser.error('warmup >= 0 et nombres d’étapes positifs distincts requis.')
    if args.max_items is not None and args.max_items <= 0:
        parser.error('--max-items doit être positif.')
    seed_everything(args.seed)
    model, config = load_trained_model(args.checkpoint, args.device)
    audio = audio_config(config)
    root = args.data_root or config['data']['root']
    test_list = args.test_filelist or config['data']['test']
    records = read_filelist(test_list, root)
    splits = {name: read_filelist(config['data'][name], root) for name in ('train', 'val')}
    validate_splits({**splits, 'test': records})
    full_count = len(records)
    if args.max_items:
        records = records[:args.max_items]
    processor = TextProcessor()
    tokens = [processor(r.text) for r in records]
    vocoder = load_vocoder(args, audio)
    metrics, samples = benchmark(model, tokens, records, audio, vocoder, args)
    # L'ASR est chargé APRÈS les mesures pour ne pas modifier la mémoire/RTF TTS.
    if args.asr == 'whisper-medium':
        import whisper
        from whisper.normalizers import EnglishTextNormalizer
        asr = whisper.load_model('medium', device=args.device)
        normalizer = EnglishTextNormalizer()
        for steps in args.steps:
            selected = [s for s in samples if s['steps'] == steps]
            for sample in selected:
                sample['hypothesis'] = asr.transcribe(sample['path'], language='en',
                                                     temperature=0, fp16=args.device.startswith('cuda'))['text']
            metrics[str(steps)]['wer_percent'] = compute_wer(
                [normalizer(s['reference']) for s in selected],
                [normalizer(s['hypothesis']) for s in selected])
    output = Path(args.output)
    checkpoint_metadata = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    report = {'metrics': metrics, 'acoustic_parameters': sum(p.numel() for p in model.parameters()),
              'vocoder_parameters': sum(p.numel() for p in vocoder.generator.parameters()),
              'device': args.device, 'hardware': torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else platform.processor(),
              'platform': platform.platform(), 'torch': str(torch.__version__),
              'seed': args.seed, 'temperature': args.temperature, 'length_scale': args.length_scale,
              'warmup': args.warmup, 'asr': args.asr,
              'wer_normalization': 'Whisper EnglishTextNormalizer' if args.asr != 'none' else None,
              'denoiser_strength': args.denoiser_strength,
              'full_test_count': full_count, 'evaluated_count': len(records),
              'test_filelist_sha256': file_hash(test_list), 'checkpoint_sha256': file_hash(args.checkpoint),
              'vocoder_sha256': file_hash(args.vocoder_checkpoint),
              'training_step': checkpoint_metadata['step'],
              'train_peak_allocated_bytes': checkpoint_metadata.get('train_peak_allocated_bytes'),
              'reference_commit': subprocess.check_output(['git', '-C', args.reference_root, 'rev-parse', 'HEAD'], text=True).strip(),
              'timing_scope': 'acoustic model + HiFi-GAN + denoiser; excludes text processing and disk I/O',
              'memory_scope': 'CUDA max_memory_allocated during inference, includes loaded TTS/vocoder; not training RAM'}
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output / 'samples.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in samples), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
