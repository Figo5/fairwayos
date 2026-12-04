import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error

from ghostcaddie.video.deepseek_provider import DeepSeekAPI


class DeepSeekTransportTests(unittest.TestCase):
    def client(self, directory):
        auth = Path(directory)/'auth.json'
        auth.write_text(json.dumps({'opencode-go': {'type': 'api', 'key': 'private-test-key'}}))
        return DeepSeekAPI(provider='opencode-go', auth_path=auth)

    def response(self):
        return {'id': 'r1', 'model': 'deepseek-flash', 'usage': {'total_tokens': 2},
                'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok":true}'}}]}

    def test_only_deepseek_model_and_expected_connection_without_logging_auth(self):
        with tempfile.TemporaryDirectory() as directory:
            client = self.client(directory)
            with mock.patch('ghostcaddie.video.deepseek_provider.urllib.request.urlopen',
                            return_value=io.BytesIO(json.dumps(self.response()).encode())) as call:
                text, metadata = client.complete([{'type': 'text', 'text': 'coding review'}])
            request = call.call_args.args[0]
            self.assertEqual(request.full_url, 'https://opencode.ai/zen/go/v1/chat/completions')
            self.assertIn('X-opencode-session', dict(request.header_items()))
            payload = json.loads(request.data)
            self.assertTrue(payload['model'].startswith('deepseek-'))
            self.assertNotIn('tools', payload)
            self.assertNotIn('private-test-key', json.dumps(metadata))
            self.assertEqual(json.loads(text), {'ok': True})
        with self.assertRaises(ValueError): DeepSeekAPI(model='claude-anything')

    def test_partial_wrong_model_tool_calls_and_malformed_output_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            client = self.client(directory)
            for variant in ['partial', 'model', 'tools', 'malformed']:
                doc = self.response()
                if variant == 'partial': doc['choices'][0]['finish_reason'] = 'length'
                elif variant == 'model': doc['model'] = 'another-provider'
                elif variant == 'tools': doc['choices'][0]['message']['tool_calls'] = [{'id': 'tool'}]
                else: doc = []
                with self.subTest(variant=variant), mock.patch(
                        'ghostcaddie.video.deepseek_provider.urllib.request.urlopen',
                        return_value=io.BytesIO(json.dumps(doc).encode())), self.assertRaises(ValueError):
                    client.complete([{'type': 'text', 'text': 'review'}])

    def test_quota_failure_has_no_hidden_retry_or_echoed_key(self):
        with tempfile.TemporaryDirectory() as directory:
            client = self.client(directory)
            error = urllib.error.HTTPError('url', 429, 'quota', {}, io.BytesIO(b'private-test-key'))
            with mock.patch('ghostcaddie.video.deepseek_provider.urllib.request.urlopen', side_effect=error) as call:
                with self.assertRaisesRegex(RuntimeError, '^DeepSeek HTTP 429$'):
                    client.complete([{'type': 'text', 'text': 'review'}])
            self.assertEqual(call.call_count, 1)
