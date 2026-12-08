import argparse
import json
from pathlib import Path
import signal
from threading import Event

import torch

from .backend import backend
from .inference import generate, perplexity
from .qwen import artifact_breakdown, baseline, compress, open_packed, verify_artifact
from .reconstruction import Interrupted, Reconstruction
from .resources import peak_rss_bytes


def report(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def report_registry(root: Path):
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Registry root must be a directory')
    invalid = False
    for entry in sorted(root.iterdir()):
        if entry.is_symlink() or not (entry / 'manifest.json').is_file():
            continue
        try:
            manifest = verify_artifact(entry)
            config = json.loads((entry / 'config' / 'config.json').read_text())
            if not isinstance(config, dict) or not isinstance(config.get('model_type'), str):
                raise ValueError('Artifact model configuration has no architecture')
            identity = manifest.get('identity', {})
            if not isinstance(identity, dict):
                raise ValueError('Invalid artifact identity')
            report({'event': 'artifact', 'path': str(entry), 'architecture': config.get('model_type'),
                    'revision': identity.get('model_revision'), 'configuration': identity.get('options'),
                    'bytes': manifest['sealed_bundle_bytes'], 'effective_bpw': manifest['sealed_bundle_bpw'],
                    'integrity': 'verified'})
        except (OSError, ValueError) as error:
            invalid = True
            report({'event': 'artifact_invalid', 'path': str(entry), 'message': str(error)})
    return int(invalid)


def main():
    parser = argparse.ArgumentParser(description='NanoQuant-AMD local research pipeline')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('verify-artifact', 'inspect-artifact'):
        command = commands.add_parser(name)
        command.add_argument('artifact', type=Path)
    registry = commands.add_parser('registry', help='List local sealed artifact bundles')
    registry.add_argument('root', type=Path)
    server = commands.add_parser('serve')
    server.add_argument('--artifact', type=Path, required=True)
    server.add_argument('--backend', choices=('rocm', 'hip'), default='hip')
    server.add_argument('--port', type=int, default=8090)
    server.add_argument('--context', type=int, default=512)
    compression = commands.add_parser('compress')
    compression.add_argument('--source', type=Path, required=True)
    compression.add_argument('--corpus', type=Path, required=True)
    compression.add_argument('--output', type=Path, required=True)
    compression.add_argument('--backend', choices=('cpu', 'rocm'), default='rocm')
    compression.add_argument('--backing', type=Path, default=Path('/mnt/c'))
    compression.add_argument('--bits', type=float, choices=(1., 2.), required=True)
    compression.add_argument('--preset', choices=('smoke', 'tuned', 'research'), required=True)
    compression.add_argument('--seed', type=int, default=42)
    compression.add_argument('--streamed-source', action='store_true')
    for name in ('generate', 'interactive', 'perplexity'):
        operation = commands.add_parser(name)
        weight = operation.add_mutually_exclusive_group(required=True)
        weight.add_argument('--artifact', type=Path)
        weight.add_argument('--source', type=Path)
        operation.add_argument('--backend', choices=('cpu', 'rocm', 'hip'), required=True)
        operation.add_argument('--context', type=int, default=512)
        if name in ('generate', 'interactive'):
            if name == 'generate':
                operation.add_argument('--prompt', required=True)
            operation.add_argument('--max-new', type=int, default=32)
            operation.add_argument('--temperature', type=float, default=0.0)
            operation.add_argument('--seed', type=int, default=42)
            operation.add_argument('--stop-sequence', action='append', default=[])
        else:
            operation.add_argument('--corpus', type=Path, required=True)
            operation.add_argument('--max-tokens', type=int, default=2048)
    args = parser.parse_args()
    cancelled = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: cancelled.set())

    try:
        if args.command == 'registry':
            return report_registry(args.root)
        if args.command in ('verify-artifact', 'inspect-artifact'):
            details = verify_artifact(args.artifact)
            if args.command == 'inspect-artifact':
                details['breakdown'] = artifact_breakdown(args.artifact, details)
            report({'event': 'artifact_verified', **details})
            return 0
        runner = backend(args.backend)
        report({'event': 'backend', 'name': runner.name, 'device': str(runner.device)})
        if args.command == 'serve':
            if not 0 <= args.port <= 65535 or not 2 <= args.context <= 32768:
                parser.error('Invalid listener port or context limit')
            from .service import serve

            signal.signal(signal.SIGINT, signal.default_int_handler)
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            try:
                serve(args.artifact, runner, args.port, args.context)
            except KeyboardInterrupt:
                return 130
            return 0
        if args.command == 'compress':
            if args.preset == 'smoke':
                samples, tokens, outer, epochs = 4, 128, 12, 1
            elif args.preset == 'tuned':
                samples, tokens, outer, epochs = 4, 128, 32, 2
            else:
                samples, tokens, outer, epochs = 128, 2048, 400, 8
            config = Reconstruction(args.bits, outer=outer, seed=args.seed, compensate_epochs=epochs, refine_epochs=epochs)
            manifest = compress(args.source, args.corpus, args.output, runner, samples=samples, tokens=tokens,
                                config=config, kd_epochs=epochs, backing=args.backing, notify=report, stop=cancelled,
                                streamed_source=args.streamed_source)
            report({'event': 'sealed', **manifest})
            return 0
        if args.source and args.backend == 'hip':
            raise ValueError('The native HIP path requires a packed artifact; use ROCm for a dense baseline')
        if runner.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(runner.device)
        if args.artifact:
            model, tokenizer = open_packed(args.artifact, runner)
        else:
            model, tokenizer = baseline(args.source.resolve(strict=True), runner.device)
        if args.command == 'interactive':
            signal.signal(signal.SIGINT, signal.default_int_handler)
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            print('Enter a prompt for text completion, or /quit to exit.', flush=True)
            try:
                while not cancelled.is_set():
                    prompt = input('Prompt> ')
                    if prompt == '/quit':
                        return 0
                    if prompt.strip():
                        result = generate(model, tokenizer, prompt, device=runner.device, context=args.context,
                                          max_new=args.max_new, temperature=args.temperature, seed=args.seed,
                                          stop_sequences=args.stop_sequence, stop=cancelled)
                        print(result['text'], flush=True)
            except EOFError:
                return 0
            except KeyboardInterrupt:
                return 130
            return 130
        if args.command == 'generate':
            result = generate(model, tokenizer, args.prompt, device=runner.device, context=args.context,
                              max_new=args.max_new, temperature=args.temperature, seed=args.seed,
                              stop_sequences=args.stop_sequence, stop=cancelled,
                              emit=lambda details: report({'event': 'token', **details}))
        else:
            with args.corpus.open('rb') as source:
                data = source.read(4 * 1024**2 + 1)
            if len(data) > 4 * 1024**2:
                raise ValueError('Use an evaluation corpus of at most 4 MiB')
            result = perplexity(model, tokenizer, data.decode('utf-8'), device=runner.device,
                                context=args.context, max_tokens=args.max_tokens, stop=cancelled)
        report({'event': 'result', **result, 'peak_rss_bytes': peak_rss_bytes(),
                'peak_allocated_vram_bytes': (torch.cuda.max_memory_allocated(runner.device)
                                              if runner.device.type == 'cuda' else None)})
        return 130 if cancelled.is_set() else 0
    except Interrupted as error:
        report({'event': 'cancelled', 'message': str(error)})
        return 130
    except (ValueError, OSError, RuntimeError) as error:
        report({'event': 'error', 'message': str(error)})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
