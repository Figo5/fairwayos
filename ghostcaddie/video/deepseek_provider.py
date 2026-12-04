"""Bounded DeepSeek-only transport using an existing administrator connection."""
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

VISION_MODEL = 'deepseek-v4-flash-vision-exp'


class DeepSeekAPI:
    def __init__(self, *, model=None, provider=None, auth_path=None, max_output_tokens=4096):
        self.model = model or os.environ.get('FAIRWAY_DEEPSEEK_VISION_MODEL') or VISION_MODEL
        self.provider = provider or os.environ.get('FAIRWAY_DEEPSEEK_PROVIDER') or (
            'deepseek' if os.environ.get('DEEPSEEK_API_KEY') else 'opencode-go')
        if not self.model.startswith('deepseek-'):
            raise ValueError('FairwayOS permits only DeepSeek provider models')
        if self.provider not in ('deepseek', 'opencode-go'):
            raise ValueError('Unsupported DeepSeek connection')
        self.auth_path = Path(auth_path or Path.home()/'.local/share/opencode/auth.json')
        self.session_id = str(uuid.uuid4())
        if type(max_output_tokens) is not int or not 32<=max_output_tokens<=8192:
            raise ValueError('Invalid DeepSeek output budget')
        self.max_output_tokens=max_output_tokens

    @property
    def config(self):
        return {'provider': self.provider, 'model': self.model,
                'transport': 'deepseek-chat-completions-json.v1',
                'tools_disabled': True, 'automatic_retries': 0,'max_output_tokens':self.max_output_tokens}

    def _connection(self):
        if self.provider == 'deepseek':
            key = os.environ.get('DEEPSEEK_API_KEY')
            endpoint = 'https://api.deepseek.com/chat/completions'
        else:
            auth = json.loads(self.auth_path.read_text())
            # Valid JSON of the wrong shape must fail as "unavailable", not with an
            # AttributeError that escapes the callers' provider-fallback handlers.
            selected = auth.get('opencode-go') if isinstance(auth, dict) else None
            key = (selected.get('key') if isinstance(selected, dict)
                   and selected.get('type') == 'api' else None)
            endpoint = 'https://opencode.ai/zen/go/v1/chat/completions'
        if not isinstance(key, str) or not key:
            raise RuntimeError('DeepSeek administrator connection unavailable')
        return endpoint, key

    def complete(self, blocks, *, timeout=90):
        if not 0 < timeout <= 90:
            raise ValueError('Invalid DeepSeek call deadline')
        endpoint, key = self._connection()
        payload = {'model': self.model, 'messages': [{'role': 'user', 'content': blocks}],
                   'response_format': {'type': 'json_object'}, 'max_tokens': self.max_output_tokens, 'stream': False}
        raw = json.dumps(payload, allow_nan=False).encode()
        if len(raw) > 48 * 1024 * 1024:
            raise ValueError('DeepSeek request exceeds image payload budget')
        headers = {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
                   'User-Agent': 'FairwayOS-Coding-Research/0.1'}
        if self.provider == 'opencode-go':
            headers['x-opencode-session'] = self.session_id
        request = urllib.request.Request(endpoint, data=raw, headers=headers)
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                doc = json.load(response)
        except urllib.error.HTTPError as error:
            # Never retain authentication headers or a provider's echoed key.
            raise RuntimeError(f'DeepSeek HTTP {error.code}') from None
        if not isinstance(doc, dict) or not isinstance(doc.get('model'), str) or not doc['model'].startswith('deepseek-'):
            raise ValueError('DeepSeek model provenance unavailable')
        choices = doc.get('choices', [])
        if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
                or choices[0].get('finish_reason') != 'stop'):
            raise ValueError('DeepSeek response incomplete')
        message = choices[0].get('message', {})
        if not isinstance(message, dict) or message.get('tool_calls') or not isinstance(message.get('content'), str):
            raise ValueError('DeepSeek returned unsupported output')
        return message['content'], {'requested_model': self.model, 'returned_model': doc['model'],
                                    'request_id': doc.get('id'), 'usage': doc.get('usage'),
                                    'elapsed_seconds': time.monotonic()-started, **self.config}
