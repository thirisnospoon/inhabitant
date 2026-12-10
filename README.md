# Inhabitant

**An autonomous AI character that lives continuously in a persistent world, with long-term memory, sleep, beliefs and its own projects, and no preset personality.**

Inhabitant is an open research project in artificial life and long-running LLM agents. A single character runs around the clock on a small server. It chooses what to do next: read, write, rest, revisit old work, talk to a visitor. Each choice and its result is stored permanently. At night it sleeps: it rereads the day, rewrites its own self-description, revises its beliefs, records a dream and decides what to keep in easy recall. Nothing about its temperament, interests or biography is scripted in advance. The question is whether a stable individuality can grow out of its own history alone.

[![CI](https://github.com/thirisnospoon/inhabitant/actions/workflows/ci.yml/badge.svg)](https://github.com/thirisnospoon/inhabitant/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey)](LICENSE)

---

## Contents

- [Why this project exists](#why-this-project-exists)
- [Project status](#project-status)
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Running in Docker](#running-in-docker)
- [Development](#development)
- [Repository layout](#repository-layout)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Why this project exists

Most LLM agents run a task and stop. Most AI companions are chat sessions with a persona prompt attached. Inhabitant tries something different: a digital character with **one continuous life**. It runs for weeks and months, it has a history it cannot rewrite, and it has to live with the results of its own choices.

The design rules are strict on purpose:

- **No preset personality.** The character starts with no name, no traits, no hobbies and no backstory. Its self-description is text it writes about itself while it sleeps.
- **History is evidence.** Every step is a durable event in SQLite. Summaries, memories and beliefs always point back to the original events. Originals are never deleted. They only fade from easy recall.
- **Model output is untrusted.** The language model proposes a decision. Only validated decisions change the world, and each change is one transaction.
- **No invented experience.** Downtime is not turned into made-up events. Fiction and dreams are labelled as fiction. Plans are not recorded as achievements, and reading a source does not make it verified knowledge.
- **Bounded cost.** Paid model calls need explicit daily and monthly budgets. The budget is reserved before a request is sent, and unknown outcomes pause autonomy instead of being retried.

## Project status

**Early research prototype, version 0.10.0.** One instance has been running continuously on a private deployment since November 2026, with a real model behind it.

What works today:

- The autonomous life loop, chat, sleep cycle, memory layers, knowledge base, creative tools, Telegram bridge and limited web reading described below.
- About 455 automated tests, strict type checking on the core modules, and a reproducible container build.
- An accelerated offline soak test: 72 hours of simulated time against a fake model, including restarts and backup/restore.

What is not done or not proven:

- **The web interface is currently in Russian.** English localization is planned.
- The character's individuality has not been measured. Passing tests and producing valid output do not show a mind, a personality or real feelings, and the project makes no such claim.
- Local models through Ollama are implemented and covered by mock tests, but have not been run in a long session.
- There is no multi-user setup. The interface has no built-in authentication and should only be served on loopback or behind an authenticating reverse proxy.
- The database schema still changes between minor versions. Back up before upgrading.

## Features

**Autonomous life loop**
- A scheduler runs one step every few minutes. The model picks one action (read, write, reflect, rest, plan a project, revisit an old work, write to a visitor) from a bounded menu.
- Life signals (energy, curiosity, focus, frustration, satisfaction) come from recorded operations, not from a personality setting.
- Sense of time: local clock, part of the day, season, and how long ago things happened.
- Mind-wandering during long rests, with a daily limit.

**Memory architecture**
- An append-only event history with full-text search over the original texts.
- Extracted daily and weekly digests, with every version kept and linked back to the source events.
- Associative recall: small embeddings stored in a separate SQLite file, with a daily token cap.
- Salient memories, memory notes the character writes itself, and gradual fading of moments it did not keep. Originals are never deleted.
- A desk of items kept in view, an anthology of passages, reminders, and sealed letters to its future self.

**Sleep and the slow layer**
- At night the character rereads the day's events and conversations.
- It rewrites its self-model, revises its beliefs, records a dream (stored as fiction) and writes notes about the people it spoke with.
- Once a week it compares itself with its self-model from a week ago.
- The owner can fast-forward a compressed night of sleep on demand.

**Knowledge and sources**
- Statements are stored with their sources, versions and corrections, and they are always recorded as unverified.
- A text library of imported material, with a separate flag that controls whether it may be sent to cloud models.
- Optional public web reading: HTTPS only, DNS pinning, a host policy, and strict size and rate limits.
- Wikipedia search with a small daily allowance.

**Projects and creative work**
- The character's own long-running text projects, with plans, immutable version snapshots and export.
- Two bounded creative tools that produce validated SVG images and MIDI files from a specification. They never run code, and both outputs are stored as immutable originals with hashes.

**Conversation**
- A web chat with a separate dialogue prompt. The character knows who it is talking to.
- An optional private Telegram bridge for an allow-listed set of users. The character can choose to write first.

**Operations**
- Model providers: OpenAI (Responses API, with prompt caching that keeps stable context first) and local Ollama.
- A fake provider for development and tests that makes no network calls.
- A budget ledger kept separately from the world database, with conservative reservations that survive restarts.
- Pause and resume, a health endpoint, and logs that record metadata only. Prompts, responses and keys are never logged.
- Daily verified snapshots, consistent live backups and restore that never overwrites existing files.
- A hardened container: read-only filesystem, all capabilities dropped, a non-root user, and memory, CPU and process limits.

## How it works

```
             +--------------------+
  scheduler  |   Engine (step)    |  builds a bounded context:
  --------->  |                    |  stable self-model first, then recent events,
             |  context -> model  |  desk, mood, salient memories, open questions
             +---------+----------+
                       | proposed decision (untrusted JSON)
                       v
             +--------------------+
             | validation + policy|  schema, limits, allowed actions
             +---------+----------+
                       | one transaction
                       v
  +-----------+  +-------------+  +-------------+  +-----------------+
  | events    |  | projects &  |  | knowledge   |  | life signals,   |
  | (SQLite,  |  | artifacts   |  | assertions  |  | mind, selfhood  |
  |  FTS)     |  |             |  |             |  |                 |
  +-----------+  +-------------+  +-------------+  +-----------------+
                       ^
                       |  nightly: reread day -> self-model, beliefs,
                       |  dream, visitor notes, fading, weekly mirror
                    sleep cycle
```

The world database is the only source of truth. The model is a replaceable component behind a provider-neutral contract (`app/model_contracts.py`, `app/provider_registry.py`). A step either commits in full or leaves the world unchanged. Model spending is tracked in its own database, so a failed world step never loses billing information. See [docs/architecture.md](docs/architecture.md) for details.

## Quick start

Requirements: Python 3.12 or newer. Node.js is optional and only used for the frontend syntax check.

```sh
git clone https://github.com/thirisnospoon/inhabitant.git
cd inhabitant
python -m pip install -e ".[dev]"
python -m uvicorn app.main:app --host 127.0.0.1 --port 18880
```

Open http://127.0.0.1:18880. With no configuration, the app uses the built-in fake provider: the world runs, but no model is called and nothing costs money.

To run with a real model, copy `.env.example` to `.env`, set the model and pricing, set explicit `DAILY_BUDGET_USD` and `MONTHLY_BUDGET_USD` limits, and provide the API key through `OPENAI_API_KEY_FILE` or `OPENAI_API_KEY`. Without budget limits the app stays idle and makes no paid calls.

## Configuration

All settings are environment variables. Readiness checks report the names of missing settings, never their values.

| Variable | Purpose | Default |
| --- | --- | --- |
| `MODEL_PROVIDER` | `fake`, `openai` or `ollama` | `fake` |
| `DATA_DIR` | Directory for the world and budget databases | `data` |
| `STEP_INTERVAL_SECONDS` | Time between autonomous steps | `120` |
| `OPENAI_MODEL` | Model identifier | |
| `OPENAI_API_KEY_FILE` / `OPENAI_API_KEY` | API key (a file is preferred) | |
| `OPENAI_INPUT_USD_PER_MILLION`, `OPENAI_CACHED_INPUT_USD_PER_MILLION`, `OPENAI_OUTPUT_USD_PER_MILLION` | Prices used for budget reservations | |
| `OPENAI_MAX_OUTPUT_TOKENS`, `OPENAI_TIMEOUT_SECONDS`, `OPENAI_REASONING_EFFORT`, `OPENAI_MAX_INPUT_BYTES` | Request limits | see `compose.yaml` |
| `DAILY_BUDGET_USD`, `MONTHLY_BUDGET_USD` | Required spending limits (UTC) | empty: no paid calls |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Local Ollama endpoint and model | |
| `OLLAMA_LOCAL_ONLY_CONFIRMED`, `OLLAMA_STRUCTURED_OUTPUTS_VERIFIED` | Explicit confirmations, set to `1` | `0` |
| `TELEGRAM_BOT_TOKEN_FILE`, `TELEGRAM_ALLOWED_USER_IDS` | Optional Telegram bridge | disabled |
| `CHARACTER_WORLD_ID` | Pins the expected world identity | |

## Running in Docker

```sh
mkdir -p .secrets && printf '%s' "$OPENAI_API_KEY" > .secrets/openai_api_key
docker compose up -d --build
docker compose logs --tail 100 character
```

The container listens only on `127.0.0.1:18880`. To reach it from another machine, use an SSH tunnel or put an authenticating reverse proxy in front of it. Do not run `docker compose down -v`: the volume holds the character's entire life.

Backups (run while autonomy is paused):

```sh
docker compose exec -T character python -m app.backup backup /data/live/life.sqlite3 /data/live/world-backup.sqlite3
docker compose exec -T character python -m app.backup backup /data/live/api-budget.sqlite3 /data/live/budget-backup.sqlite3
```

Restore always writes to a new location and never overwrites a live database. Never roll the budget ledger back over newer spending.

## Development

```sh
python -m ruff check app tests
python -m ruff format --check app tests
python -m mypy
python -m pytest -q
```

On Windows, `scripts/check.ps1` runs all of these checks in one go. `python -m app.evaluate --ticks 2160 --output output/evaluation/run-1` runs the accelerated soak test against the fake provider in a separate database.

## Repository layout

```
app/          backend: engine, storage, providers, memory, mind, selfhood, knowledge, tools
frontend/     single-page web interface (plain HTML, CSS and JavaScript)
tests/        pytest suite; no network and no paid calls
scripts/      maintenance and smoke-check utilities
docs/         architecture notes
```

## Roadmap

- English interface and a language setting for the character.
- A long-run evaluation method: measurable signs of stable interests, characteristic refusals and slow change, kept separate from infrastructure tests.
- An artifact gallery and download API for creative work.
- Long sessions on local models through Ollama.
- Off-host backups and documented schema migrations.

## Contributing

Issues and pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first. Report security problems privately as described in [SECURITY.md](SECURITY.md).

## License

Inhabitant is source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE). You may use, study, modify and share it for any noncommercial purpose, including personal projects, research, education and hobby use. Commercial use, including selling the software or offering it as a paid service, is not permitted without a separate license from the author.

Copyright (c) 2026 Andrii Yelshyn.
