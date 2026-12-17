#!/usr/bin/env python3
"""Minimal LLM prediction adapter for quadr-hedge bot.
Source label: llm_direct (not a full MiroFish simulation).
"""
import os
import json
import math
import argparse
from pathlib import Path

from dotenv import load_dotenv

# Load .env from MiroFish root
env_path = Path(__file__).resolve().parent.parent / '.env'
load_dotenv(env_path, override=True)

from flask import Flask, request, jsonify
from openai import OpenAI

from openai import DefaultHttpxClient


def llm_settings(environ):
    """Use the installed local model by default; no cloud credentials needed."""
    return {
        'base_url': environ.get('LLM_BASE_URL') or 'http://127.0.0.1:11434/v1',
        'api_key': environ.get('LLM_API_KEY') or 'ollama',
        'model': environ.get('LLM_MODEL_NAME') or environ.get('LLM_MODEL') or 'qwen3.6-uncensored:latest',
    }


settings = llm_settings(os.environ)
http_client = DefaultHttpxClient(timeout=20.0)
client = OpenAI(
    api_key=settings['api_key'],
    base_url=settings['base_url'],
    http_client=http_client,
    timeout=20.0,
    max_retries=0,
)
MODEL = settings['model']


def create_app():
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 65536

    @app.route('/health')
    def health():
        return jsonify({'status': 'ok', 'service': 'llm_direct_predictor', 'model': MODEL})

    @app.route('/api/v1/predict', methods=['POST'])
    def predict():
        # Validate request
        if not request.is_json:
            return jsonify({'error': 'Expected application/json'}), 400
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'Expected JSON object'}), 400

        seed = data.get('seed', '')
        prompt = data.get('prediction', '')
        if not isinstance(seed, str) or not isinstance(prompt, str):
            return jsonify({'error': 'seed and prediction must be strings'}), 400

        system_msg = (
            "You analyze only the supplied BTC/ETH index and option snapshot to estimate direction over the next 24 hours. "
            "Do not invent missing market data. If the snapshot is missing, stale, "
            "or insufficient, choose wait with low confidence. This is a short "
            "directional long-option strategy: up maps to buy_call, down maps to "
            "buy_put, and neutral maps to wait. Never recommend selling options, "
            "futures, leverage, position size, or bypassing risk limits. Confidence "
            "is a model score, not a calibrated probability of profit. Respond with "
            "valid JSON only (no markdown or prose): "
            '{"BTC-USD":{"action":"buy_call","direction":"up","confidence":0.7,"reason":"..."},'
            '"ETH-USD":{"action":"wait","direction":"neutral","confidence":0.4,"reason":"..."}}'
        )

        user_msg = f"Seed: {seed}\nPrompt: {prompt}"

        # Call LLM
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.5,
                max_tokens=256,
                response_format={'type': 'json_object'},
                reasoning_effort='none',
            )
        except Exception:
            return jsonify({
                'error_code': 'prediction_unavailable',
                'message': 'Prediction provider is unavailable.',
            }), 502

        # Parse response
        try:
            raw = (resp.choices[0].message.content or '').strip()
            if raw.startswith('```') and raw.endswith('```'):
                raw = raw.split('\n', 1)[1].rsplit('```', 1)[0].strip()
            payload = json.loads(raw)
        except (ValueError, TypeError, AttributeError, IndexError):
            return jsonify({
                'error_code': 'invalid_prediction',
                'message': 'Prediction provider returned an invalid response.',
            }), 502

        # Validate contract: both families must exist with a safe action,
        # direction and finite confidence.
        if not isinstance(payload, dict):
            return jsonify({'error_code': 'invalid_prediction'}), 502
        for family in ('BTC-USD', 'ETH-USD'):
            fam = payload.get(family)
            if not isinstance(fam, dict):
                return jsonify({'error_code': 'invalid_prediction', 'message': f'Missing {family}'}), 502
            if fam.get('direction') not in ('up', 'down', 'neutral'):
                return jsonify({'error_code': 'invalid_prediction', 'message': f'{family} direction invalid'}), 502
            expected_action = {'up': 'buy_call', 'down': 'buy_put', 'neutral': 'wait'}[fam['direction']]
            if fam.get('action') != expected_action:
                return jsonify({'error_code': 'invalid_prediction', 'message': f'{family} action invalid'}), 502
            conf = fam.get('confidence')
            if type(conf) not in (int, float) or not math.isfinite(conf) or not 0 <= conf <= 1:
                return jsonify({'error_code': 'invalid_prediction', 'message': f'{family} confidence invalid'}), 502
            if not isinstance(fam.get('reason'), str) or len(fam['reason']) > 240:
                return jsonify({'error_code': 'invalid_prediction', 'message': f'{family} reason invalid'}), 502

        result = {family: {key: payload[family][key] for key in ('action', 'direction', 'confidence', 'reason')}
                  for family in ('BTC-USD', 'ETH-USD')}
        result['source'] = 'llm_direct'
        return jsonify(result)

    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()

    app = create_app()
    print(f"llm_direct_predictor listening on {args.host}:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, debug=False)
