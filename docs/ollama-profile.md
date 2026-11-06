# Явное подключение локальной модели

Транспорт `app/ollama.py` и application factory поддерживают native Ollama `/api/chat` без скачиваний, автоматического fallback и повторов. Production пока остаётся на OpenAI; ни Ollama, ни модель не устанавливались.

Для отдельно подготовленного и проверенного локального сервера задаются:

```dotenv
MODEL_PROVIDER=ollama
CHARACTER_WORLD_ID=resident
OLLAMA_BASE_URL=http://ollama:11434
OLLAMA_MODEL=<точный проверенный локальный tag>
OLLAMA_LOCAL_ONLY_CONFIRMED=1
OLLAMA_STRUCTURED_OUTPUTS_VERIFIED=1
```

Последние два флага — подтверждения проверенного профиля, а не механизм выключения cloud на сервере. На самом Ollama требуется `OLLAMA_NO_CLOUD=1`; локальный endpoint сам по себе не доказывает локальное выполнение. Нужны закрытая сеть, закреплённый образ и модель, собственный volume и проверенные RAM/CPU/контекстные лимиты. Такой серверный профиль и реальные замеры ещё не подготовлены; включать флаги заранее нельзя.

Приложение требует явного model tag, локального service origin и проверенных structured outputs для автономного Decision. Vision/audio/tools/streaming этим адаптером пока не поддерживаются. Сетевой шлюз чтения сайтов не управляет транспортом модели: это отдельная граница, заданная оператором в конфигурации.

Мир `resident` сохраняет прежний UUID, проекты, источники и provenance. Смена провайдера не меняет оригинальные записи. Прежде чем подключать иной backend к реальной истории, проверьте клон и резервные копии; не запускайте два автономных процесса на одном мире. `fake` без явного CHARACTER_WORLD_ID остаётся отдельной legacy-симуляцией.

Локальная цена API отмечается как нулевая; затраты на сервер/электричество туда не входят. Отсутствующие usage counters не заменяются нулями. HTTP timeouts ограничивают ожидание; поздний результат отвергается. Жёсткая остановка вычислений на сервере после disconnect требует отдельного watchdog.

Протокол проверен по официальным источникам 06.11.2026: [Chat API](https://docs.ollama.com/api/chat), [structured outputs](https://docs.ollama.com/capabilities/structured-outputs), [параметры модели](https://docs.ollama.com/modelfile), [local-only mode](https://docs.ollama.com/faq).
