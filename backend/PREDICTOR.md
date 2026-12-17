# Прямой LLM-адаптер для бота

`predict_server.py` — отдельный сервис. Он не запускает OASIS/Zep, не выполняет
агентную симуляцию MiroFish и не отправляет торговые ордера.

Запуск из `MiroFish/backend`:

```bash
.venv/bin/python predict_server.py --port 8000
```

Используются `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL_NAME` из `MiroFish/.env`.
Текущая конфигурация:

```dotenv
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL_NAME=qwen3.6-uncensored:latest
LLM_API_KEY=ollama
```

Это локальный Ollama. `ollama` — фиктивное значение для OpenAI SDK, а не секрет;
облачные ключи не требуются. Если `LLM_MODEL_NAME` отсутствует, поддерживается
имя `LLM_MODEL`. `/v1/models` должен содержать точное выбранное имя модели.
Нужны Flask, OpenAI SDK и python-dotenv. Сервер слушает localhost; браузер
обращается к дашборду, а дашборд — к адаптеру. Ключи не передаются во frontend.

`GET /health` проверяет процесс, но не авторизацию у LLM-провайдера.
`POST /api/v1/predict` принимает строки `seed`, `prediction` и рыночный снимок
внутри `seed` (плюс необязательное поле `market_context`). `simulation_rounds`
не используется этим адаптером.

Бот передаёт индекс BTC/ETH и до восьми ближайших к индексу опционных контрактов
на выбранной экспирации: тип, страйк, DTE, bid/ask, mark, IV и Greeks, если биржа
их вернула. Модель обязана использовать только этот снимок, а при нехватке данных
ответить ожиданием. Она не выбирает размер, не продаёт опционы и не меняет лимиты.

Успешный ответ содержит `source=llm_direct` и объекты `BTC-USD`, `ETH-USD` с
`action` (`buy_call/buy_put/wait`), согласованным `direction` (`up/down/neutral`),
числовым `confidence` в диапазоне 0..1 и коротким `reason`. Источник задаёт
сервер, а не модель. Неверные запросы отклоняются с 400; недоступный провайдер,
несогласованное действие или некорректный ответ модели — с 502 и `error_code`.
Источник задаёт сервер, а не модель. Неверные запросы отклоняются с 400;
недоступный провайдер и некорректный ответ модели — с 502 и `error_code`.
В ответ не попадают исходный текст LLM и внутренние исключения.
Таймаут — 20 секунд, автоматические повторы отключены, размер запроса ограничен 64 KiB.
Запрошен JSON-ответ и `reasoning_effort=none`, чтобы короткий ответ не расходовался
на внутренние рассуждения. Порог уверенности бота не менялся.

Проверка без внешнего API:

```bash
.venv/bin/python -m unittest discover -s tests -p test_predict_server.py
```

2026-11-10: 7 тестов адаптера прошли; HTTP health — 200, неправильные запросы — 400.
Ранее адаптер ошибочно использовал DashScope, который возвращал 401. После
уточнения о локальной модели активные настройки и defaults переключены на Ollama.
Проверены `/v1/models`, короткий chat completion (HTTP 200, `{"ok":true}`) и
полный путь `SignalEngine → :8000/api/v1/predict → :11434/v1/chat/completions`.
Последний вернул `source=llm_direct`, neutral/confidence=0 для обоих активов
в соответствии с контрольным запросом без рыночных наблюдений. Fallback не использован.
Это не свидетельствует о качестве рыночного прогноза: исходный seed бота
пока не содержит актуальных рыночных наблюдений.

Полный upstream suite пока не проходит: 16 ошибок импорта из-за неполного
окружения (`pytest`, `zep_cloud`, `httpx`), включая модули:
`test_llm_json_responses`, `test_ontology_api_errors`, `test_ontology_attributes`,
`test_openai_chat_compat`, `test_platform_profiles`, `test_profile_field_normalization`,
`test_report_tool_result_sanitizer`, `test_simulation_prepare_failure`,
`test_zep_cloud_contracts`, `test_zep_edge_paging`, `test_zep_entity_reader_edges`,
`test_zep_graph_lifecycle`, `test_zep_graph_memory_updater`, `test_zep_report_barrier`,
`test_zep_retry_and_client`, `test_zep_simulation_barrier`.
OASIS также не установлен. Успех тестов адаптера не означает готовность полной платформы.

### Диагностика общей очереди Ollama, 11.11.2026

BB может показывать остановленную ACP-ветку, пока её прежняя Hermes-сессия
продолжает обработку фонового уведомления. В проверенном случае история
содержала около94тыс. токенов; локальный адаптер истекал через20секунд с
`prediction_unavailable`. `GET /health` при этом оставался200, поскольку это
проверка процесса, а не генерации. Повторные запросы и перезапуск адаптера
не устраняют занятую очередь модели.

Для остановки orphan-сессии использована её каноническая идентичность в
Hermes Gateway: `session.list` → `session.resume` → `session.interrupt` с
актуальным `execution_generation`. Нельзя прерывать произвольную следующую
генерацию или все сессии gateway. После отмены Ollama подтвердил `cancel task`
и `all slots are idle`. Короткий native smoke-test вернул `{"ok":true}`;
`POST /api/v1/predict` затем дал HTTP200 за9,2с с `source=llm_direct` и
`wait/neutral` для обоих активов без входных рыночных данных.

Адаптер и чат Qwen используют одну локальную модель: длительный запрос чата
может снова исчерпать20-секундный бюджет прогноза. Во время проверки прогноза
чат Qwen остановлен. Глобальный контекст Ollama не менялся. Заявки и торговый
цикл для этих проверок не запускались. Контракт адаптера проверен8тестами,
включая отказ при несогласованном action/direction.
