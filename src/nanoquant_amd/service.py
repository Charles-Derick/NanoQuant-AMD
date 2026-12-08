"""One verified artifact served locally through a subset of the Completions API."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gc
import json
from pathlib import Path
from threading import Event, Lock
import time
from uuid import uuid4

import torch

from .inference import generate
from .qwen import open_packed, verify_artifact


class LocalModel:
    def __init__(self, artifact: Path, executor, context: int):
        self.artifact = artifact.resolve()
        self.executor = executor
        self.context = context
        self.manifest = verify_artifact(self.artifact)
        self.name = artifact.name
        self.slot = Lock()
        self.loaded = None
        self.active = None

    def load(self):
        if self.loaded is None:
            self.loaded = open_packed(self.artifact, self.executor)
        return self.loaded

    def unload(self):
        self.loaded = None
        gc.collect()
        if self.executor.device.type == 'cuda':
            torch.cuda.empty_cache()

    def health(self):
        active = self.active
        return {'loaded': self.loaded is not None, 'backend': self.executor.name,
                'context_limit': self.context, 'active_request': active[0] if active else None,
                'vram_allocated_bytes': torch.cuda.memory_allocated(self.executor.device)
                if self.executor.device.type == 'cuda' else None}


def handler_for(model: LocalModel):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(20)

        def log_message(self, _format, *args):
            pass

        def _json(self, status, response):
            data = json.dumps(response, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _local(self):
            port = self.server.server_address[1]
            allowed = {f'localhost:{port}', f'127.0.0.1:{port}'}
            if self.headers.get('Host') not in allowed:
                self._json(403, {'error': 'Use the configured localhost address'})
                return False
            return True

        def do_GET(self):
            if not self._local():
                return
            if self.path == '/health':
                self._json(200, model.health())
            elif self.path == '/v1/models':
                self._json(200, {'object': 'list', 'data': [{'id': model.name, 'object': 'model',
                          'owned_by': 'local', 'backend': model.executor.name}]})
            else:
                self._json(404, {'error': 'Unknown endpoint'})

        def do_POST(self):
            if not self._local():
                return
            if self.path not in ('/v1/completions', '/models/load', '/models/unload', '/cancel'):
                self._json(404, {'error': 'Unknown endpoint'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 2 <= size <= 64 * 1024 or self.headers.get_content_type() != 'application/json':
                    raise ValueError('Expected a bounded JSON request body')
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError('Expected a JSON object')
            except (ValueError, OSError):
                self._json(400, {'error': 'Invalid request body'})
                return
            if self.path == '/cancel':
                active = model.active
                if active and body.get('id') == active[0]:
                    active[1].set()
                    self._json(202, {'id': active[0], 'cancel_requested': True})
                else:
                    self._json(404, {'error': 'Unknown active request'})
                return
            if not model.slot.acquire(blocking=False):
                self._json(409, {'error': 'The local GPU is busy'})
                return
            try:
                if self.path == '/models/load':
                    model.load()
                    self._json(200, model.health())
                elif self.path == '/models/unload':
                    model.unload()
                    self._json(200, model.health())
                else:
                    self._complete(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            except (OSError, RuntimeError, ValueError):
                if not getattr(self, '_started_stream', False):
                    self._json(503, {'error': 'Local inference failed; verify the artifact and available VRAM'})
            finally:
                model.active = None
                model.slot.release()

        def _complete(self, body):
            prompt = body.get('prompt')
            count = body.get('max_tokens', 32)
            temperature = body.get('temperature', 0.)
            seed = body.get('seed', 0)
            stream = body.get('stream', False)
            stop = body.get('stop', [])
            if isinstance(stop, str):
                stop = [stop]
            if (body.get('model', model.name) != model.name or not isinstance(prompt, str) or not prompt
                    or type(count) is not int or not 1 <= count < model.context
                    or type(temperature) not in (int, float) or not 0 <= temperature <= 2
                    or type(seed) is not int or not 0 <= seed < 2**63
                    or type(stream) is not bool or type(stop) is not list or len(stop) > 8
                    or any(not isinstance(item, str) or not 1 <= len(item) <= 128 for item in stop)):
                self._json(400, {'error': 'Invalid model, prompt, max_tokens, temperature, seed, stream, or stop'})
                return
            llm, tokenizer = model.load()
            if len(tokenizer(prompt, add_special_tokens=False).input_ids) + count > model.context:
                self._json(400, {'error': 'Prompt and output exceed the context limit'})
                return
            identifier = 'cmpl-' + uuid4().hex
            cancelled = Event()
            model.active = identifier, cancelled
            base = {'id': identifier, 'created': int(time.time()), 'model': model.name, 'object': 'text_completion',
                    'backend': model.executor.name}
            sent = ''
            keep = max((len(item) - 1 for item in stop), default=0)

            def frame(text, reason=None):
                payload = {**base, 'choices': [{'index': 0, 'text': text, 'finish_reason': reason}]}
                self.wfile.write(('data: ' + json.dumps(payload, ensure_ascii=True) + '\n\n').encode())
                self.wfile.flush()

            def emit(item):
                nonlocal sent
                text = item['text'][:-keep] if keep else item['text']
                text = text.rstrip('\ufffd')
                if text.startswith(sent) and text != sent:
                    frame(text[len(sent):])
                    sent = text

            if stream:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('X-Request-ID', identifier)
                self.end_headers()
                self._started_stream = True
            result = generate(llm, tokenizer, prompt, device=model.executor.device, max_new=count,
                              context=model.context, temperature=temperature, seed=seed, stop_sequences=stop,
                              stop=cancelled, emit=emit if stream else lambda _: None)
            reason = {'length': 'length', 'cancelled': 'cancelled'}.get(result['stop'], 'stop')
            if stream:
                prefix = result['text']
                frame(prefix[len(sent):] if prefix.startswith(sent) else '', reason)
                self.wfile.write(b'data: [DONE]\n\n')
            else:
                self._json(200, {**base, 'choices': [{'index': 0, 'text': result['text'], 'finish_reason': reason}],
                                 'usage': {'completion_tokens': result['tokens'], 'prompt_tokens': result['prefill_tokens']}})
    return Handler


def serve(artifact: Path, executor, port: int, context: int):
    model = LocalModel(artifact, executor, context)
    with ThreadingHTTPServer(('127.0.0.1', port), handler_for(model)) as server:
        print(json.dumps({'event': 'listening', 'host': '127.0.0.1', 'port': server.server_port,
                          'model': model.name, 'backend': executor.name}), flush=True)
        try:
            server.serve_forever()
        finally:
            active = model.active
            if active is not None:
                active[1].set()
            with model.slot:
                model.unload()
