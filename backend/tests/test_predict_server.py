"""Adapter contract tests; no external API requests or trading."""
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault('LLM_API_KEY', 'test-no-network')
import predict_server


class PredictServerTest(unittest.TestCase):
    def test_default_settings_use_local_ollama_without_cloud_credentials(self):
        settings = predict_server.llm_settings({})
        self.assertEqual(settings['base_url'], 'http://127.0.0.1:11434/v1')
        self.assertEqual(settings['api_key'], 'ollama')

    def test_exact_model_name_is_not_replaced_by_cloud_model(self):
        settings = predict_server.llm_settings({'LLM_MODEL_NAME': 'qwen3.6-uncensored:latest',
                                                'LLM_BASE_URL': 'http://127.0.0.1:11434/v1', 'LLM_API_KEY': ''})
        self.assertEqual(settings['model'], 'qwen3.6-uncensored:latest')
        self.assertEqual(settings['api_key'], 'ollama')

    def test_llm_model_alias_is_supported(self):
        self.assertEqual(predict_server.llm_settings({'LLM_MODEL': 'installed:local'})['model'], 'installed:local')

    def setUp(self):
        self.app = predict_server.create_app()
        self.http = self.app.test_client()

    def reply(self, content):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def test_valid_response_labels_actual_llm_origin(self):
        content = json.dumps({'BTC-USD': {'action': 'buy_call', 'direction': 'up', 'confidence': .8, 'reason': 'Observed snapshot'},
                              'ETH-USD': {'action': 'wait', 'direction': 'neutral', 'confidence': .4, 'reason': 'Insufficient snapshot'}})
        with patch.object(predict_server.client.chat.completions, 'create', return_value=self.reply(content)):
            response = self.http.post('/api/v1/predict', json={'seed': 'observed market', 'prediction': '24h'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['source'], 'llm_direct')
        self.assertEqual(response.json['BTC-USD']['direction'], 'up')

    def test_direction_and_action_must_agree(self):
        payload = {'BTC-USD': {'action': 'buy_put', 'direction': 'up', 'confidence': .8, 'reason': 'Mismatch'},
                   'ETH-USD': {'action': 'wait', 'direction': 'neutral', 'confidence': .1, 'reason': 'No data'}}
        with patch.object(predict_server.client.chat.completions, 'create', return_value=self.reply(json.dumps(payload))):
            response = self.http.post('/api/v1/predict', json={'seed': 'market'})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json['error_code'], 'invalid_prediction')

    def test_provider_failure_is_not_reported_as_valid_llm_forecast(self):
        with patch.object(predict_server.client.chat.completions, 'create', side_effect=RuntimeError('secret-token')):
            response = self.http.post('/api/v1/predict', json={'seed': 'market'})
        self.assertEqual(response.status_code, 502)
        self.assertNotEqual(response.json.get('source'), 'llm_direct')
        self.assertNotIn('secret-token', response.get_data(as_text=True))

    def test_malformed_or_invalid_llm_answers_are_rejected(self):
        for content in ['not json', '[]', '{}',
                        '{"BTC-USD":{"direction":"up","confidence":2},"ETH-USD":{"direction":"down","confidence":0.8}}',
                        '{"BTC-USD":{"direction":"buy","confidence":0.9},"ETH-USD":{"direction":"down","confidence":0.8}}',
                        '{"BTC-USD":{"direction":"up","confidence":true},"ETH-USD":{"direction":"down","confidence":0.8}}']:
            with self.subTest(content=content):
                with patch.object(predict_server.client.chat.completions, 'create', return_value=self.reply(content)):
                    response = self.http.post('/api/v1/predict', json={'seed': 'market'})
                self.assertEqual(response.status_code, 502)

    def test_invalid_request_never_calls_provider(self):
        for data in [[], None, {'seed': []}, {'seed': 'market', 'prediction': 42}]:
            with self.subTest(data=data):
                with patch.object(predict_server.client.chat.completions, 'create', side_effect=AssertionError('provider must not be called')):
                    response = self.http.post('/api/v1/predict', data=json.dumps(data), content_type='application/json')
                self.assertEqual(response.status_code, 400)


if __name__ == '__main__':
    unittest.main()
