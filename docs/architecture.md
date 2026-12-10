# Architecture

This document describes the design decisions behind Inhabitant and the guarantees the code is meant to keep.

## Facts and evidence

The SQLite event history and the stored originals are the only record of what happened. Intentions, completed actions, messages and failed attempts are different event kinds and carry different epistemic metadata. A failure is recorded as a failure and pauses autonomy. It is never stored as a success.

Life signals (energy, curiosity, focus and so on) are computed by trusted code from recorded operations. The model cannot set them directly, and every change refers to the event that caused it. These signals are a bounded simulation, not a claim about subjective feeling.

The character receives no topics or interests. Any engagement with a topic is counted from work it actually produced on a topic it chose itself.

## World steps

A step works like this:

1. The engine builds a bounded context. Stable material comes first (self-model, beliefs, standing notes) so that provider prompt caching can reuse it. Recent events, the desk, mood, salient memories and open questions follow.
2. The model is called outside any database transaction and outside the admin lock.
3. The response is treated as untrusted input. It is checked against a JSON schema, size limits and the list of allowed actions.
4. A valid decision is applied in a single transaction. An invalid one is recorded as a refused attempt, and the scheduler backs off.

Pausing increments an epoch, so a response that started before the pause is never applied, even if autonomy resumes quickly. Two autonomous steps never run at the same time, and chat takes priority over starting a new step.

## Memory layers

- **Originals.** Append-only events with FTS5 full-text search. They are never deleted.
- **Digests.** Extracted daily and weekly indexes of counts, exact excerpts and source event IDs. New data creates a new immutable version, and older versions stay available for audit and export. Empty days are never filled with invented activity.
- **Associative recall.** Small embeddings in a separate database, with a daily token cap. Moments the character did not keep fade from easy recall over time, but stay in the originals.
- **Working mind** (`app/mind.py`). The desk, anthology, reminders, sealed letters, memory notes, salience, time sense, mood and the weekly mirror. Everything here is either something the character chose to keep or a plain fact computed from its own history.
- **Slow layer** (`app/selfhood.py`). The self-model, night notes, appraisals and beliefs. This is text the character wrote about itself while asleep. The code only stores and limits it.

## Sleep

Once a night the character rereads the day's events and conversations. In one bounded pass it rewrites its self-model, revises its beliefs, writes notes about the people it spoke with and records a dream. The dream is labelled as fiction and never becomes biography. Once a week it compares itself with the self-model from a week earlier.

## Knowledge

Statements are stored with their source, version history and corrections. Recording a statement never makes it verified. Fiction, designs and intentions cannot become biographical facts. Imported library texts carry their own flag that controls whether they may be sent to a cloud model.

## Models and cost

Providers sit behind versioned, provider-neutral contracts (`ModelRequest`, `ModelResult` and the capability declarations). The router chooses a backend by capability and privacy policy.

- **OpenAI.** Uses the Responses API with a separate prompt cache key for each purpose.
- **Ollama.** A native local `/api/chat` transport. It never downloads models, falls back to another provider or retries. It needs an exact model tag, a local endpoint and two explicit confirmation flags. On the Ollama server itself, `OLLAMA_NO_CLOUD=1` must be set as well.
- **Fake.** Deterministic and offline. Used for development, tests and the accelerated soak test.

Spending is tracked in its own database. A conservative cost is reserved before each request and settled from the reported usage afterwards. Requests whose outcome is unknown keep their reservation across restarts and month boundaries, and they pause autonomy until an operator reconciles them. There are no automatic retries.

## Privacy and logging

Logs, exports and diagnostics contain metadata only: request sizes, content-free fingerprints, statuses and timings. Prompt bodies, raw responses, API keys and tokens are never written out. Exports read a consistent snapshot and leave out configuration and system prompts.

## Network access

Public web reading is opt-in. It goes through a gateway that allows only HTTPS on the default port, pins DNS answers, rejects IP literals and private addresses, applies a host policy and enforces size, time and daily limits. The model transport is a separate boundary and is not routed through this gateway.

## Backups

`app.backup` makes consistent online copies of a live SQLite database and restores only to a new path. Daily verified snapshots keep hash manifests. The world database and the budget ledger are backed up separately. The ledger must never be rolled back over newer spending.
