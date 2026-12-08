"""Smoke the real localhost native service using a sealed pilot artifact."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    command = [sys.executable, '-m', 'nanoquant_amd', 'serve', '--artifact', str(args.artifact),
               '--port', '0', '--context', '128']
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            while True:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError(process.stderr.read())
                address = json.loads(line)
                if address.get('event') == 'listening':
                    break
            url = f'http://127.0.0.1:{address["port"]}'

            def request(path, body=None):
                if body is None:
                    return urlopen(url + path, timeout=30)
                message = Request(url + path, data=json.dumps(body).encode('utf-8'),
                                  headers={'Content-Type': 'application/json'})
                return urlopen(message, timeout=40)

            def api(path, body=None):
                with request(path, body) as response:
                    return json.load(response)

            listed = api('/v1/models')
            assert listed['data'][0]['backend'] == 'hip-gfx1200'
            initial = api('/health')
            assert initial['loaded'] is False
            loaded = api('/models/load', {})
            prompt = {'model': address['model'], 'prompt': 'The capital of France is', 'max_tokens': 12}
            plain = api('/v1/completions', prompt)
            assert plain['backend'] == 'hip-gfx1200' and plain['usage']['completion_tokens'] >= 1
            with request('/v1/completions', {**prompt, 'stream': True}) as events:
                lines = [line.decode().strip()[6:] for line in events if line.startswith(b'data: ')]
            assert lines[-1] == '[DONE]'
            text = ''.join(json.loads(line)['choices'][0]['text'] for line in lines[:-1])
            assert text == plain['choices'][0]['text']
            with request('/v1/completions', {**prompt, 'max_tokens': 72, 'stream': True}) as events:
                request_id = events.headers['X-Request-ID']
                cancellation = api('/cancel', {'id': request_id})
                cancelled = [json.loads(line.decode().strip()[6:]) for line in events
                             if line.startswith(b'data: ') and b'[DONE]' not in line]
            assert cancellation['cancel_requested'] and cancelled[-1]['choices'][0]['finish_reason'] == 'cancelled'
            unloaded = api('/models/unload', {})
            assert not unloaded['loaded'] and unloaded['active_request'] is None
            result = {'health': initial, 'loaded': loaded, 'stream_matches': True,
                      'cancelled': True, 'unloaded': unloaded, 'generated_tokens': plain['usage']['completion_tokens']}
            args.out.write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps(result))
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.communicate(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=5)


if __name__ == '__main__':
    main()
