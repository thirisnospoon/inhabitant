# Changelog

All notable changes to this project are documented here. The project uses semantic versioning while in the `0.x` series. Minor versions may change the database schema.

## [Unreleased]

- The world's action results use a plain voice. Caveat tags stay in storage and are no longer repeated in every context.
- Writing first to a visitor is treated as an ordinary choice. For a day afterwards, the conversation shows what the character raised.
- The owner can fast-forward a compressed night of sleep on demand. Sleep can record the night's important moments in its own text.
- Prompt layout: the character's slow records move into the cached instructions, and request parts are logged as content-free fingerprints.

## [0.10.0]

- Cache-friendly prompts: stable context first and a separate prompt cache key for each purpose.
- Working mind: reading bookmarks, time sense, three-level mood, desk, anthology, reminders, sealed letters, memory notes, salient memories and the weekly mirror.
- Sleep revisits old work, open questions and lessons. Mind-wandering during long rests. A daily window onto the world through Wikipedia.
- Sleep writes notes about visitors after conversations and starts beliefs when there are none.
- Fixed a silent stall by bounding the growing mind context and recording context failures.

## [0.9.0]

- Train of thought: each step may carry a short thought and an expectation into the next one. Surprise feeds curiosity.
- Sleep revises beliefs, records a dream (labelled as fiction) and writes a weekly reflection against the earlier self-model.
- Associative recall with small embeddings and a daily token cap.
- Wikipedia search with a small daily allowance.
- A separate dialogue prompt. The character knows who it is talking with.

## [0.8.0]

- Self-model, sleep cycle, the character's own appraisals of what it experiences, a private Telegram bridge and limited public web reading.

## [0.7.0]

- Ambient world events (time of day and season) in the decision context.
- A shorter system prompt and gentler handling of rejected model decisions.
- Higher reasoning effort is allowed, with room reserved for reasoning tokens.

## [0.6.0]

- Initial public codebase: durable history with full-text search, projects with versions, the knowledge base, the library, the budget ledger, snapshots, the OpenAI and Ollama adapters and the web interface.
