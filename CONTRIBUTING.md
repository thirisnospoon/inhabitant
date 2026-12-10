# Contributing to Inhabitant

Thank you for your interest in the project. Inhabitant is an early research prototype, so discussion matters as much as code.

## Before you start

- For anything bigger than a small fix, open an issue first and describe the problem or idea.
- Read [docs/architecture.md](docs/architecture.md). Several rules are deliberate and not up for change: no preset personality, history as evidence, untrusted model output, and bounded spending.

## Development setup

```sh
python -m pip install -e ".[dev]"
python -m ruff check app tests
python -m ruff format --check app tests
python -m mypy
python -m pytest -q
```

All tests run offline with the fake provider. A change must never make a test call a paid API or the public network.

## Pull requests

- Keep each pull request focused on one change and explain why it is needed.
- Add or update tests for changes in behaviour.
- Keep `ruff`, `mypy` and `pytest` passing.
- Never log, export or send to the model any secrets, raw provider responses or prompt bodies.
- Schema changes must include a migration and must keep existing worlds readable.

## Licensing of contributions

By submitting a contribution you agree that it is licensed under the same terms as the project ([PolyForm Noncommercial 1.0.0](LICENSE)), and that the author may also offer it under other licenses.
