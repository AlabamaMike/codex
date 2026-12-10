# H3 Pluggable Context Policies (SWE-bench Verified)

This fork adds pluggable per-request context policies and JSONL token/latency instrumentation to `codex-core` (`codex-rs/core/src/context_manager/policy.rs`), applied in `run_sampling_request` (`codex-rs/core/src/session/turn.rs`) to the per-request copy returned by `ContextManager::for_prompt_annotated` just before `build_prompt`. Stored conversation history is never mutated.

## Policies

Select a policy via `CODEX_CONTEXT_POLICY`:

| Value | Behavior | Auto-compaction |
| --- | --- | --- |
| `summarize_overflow` *(default)* | Stock Codex behavior. | Enabled |
| `raw` | Passes the full projected history unchanged. | **Disabled** (via `Session::allows_auto_compaction`) |
| `mask` | Observation masking (arXiv 2508.21433): replaces tool-call outputs older than the last `N` agent turns with `[tool output masked: call_id=<id>, original_bytes=<bytes>]`, preserving `call_id` and item IDs. | Enabled (if context still overflows) |
| `mask_prune` | Applies `mask` to older turns, and sends recent tool outputs larger than the token threshold to an OpenAI-compatible pruner endpoint (`KRLabsOrg/squeez-2b` via vLLM) along with the assistant's most recent reasoning or message text before that tool call. Falls back to the unpruned output on error or timeout. | Enabled (if context still overflows) |

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `CODEX_CONTEXT_POLICY` | `summarize_overflow` | One of `raw`, `mask`, `mask_prune`, `summarize_overflow`. |
| `CODEX_CONTEXT_MASK_KEEP_TURNS` | `10` | Number of most recent agent turns whose tool outputs are kept unmasked in `mask` and `mask_prune`. |
| `CODEX_PRUNER_URL` | *(unset)* | Base URL or `/v1/chat/completions` URL of the OpenAI-compatible pruner endpoint (e.g. `http://127.0.0.1:8000/v1`). |
| `CODEX_PRUNER_MODEL` | `KRLabsOrg/squeez-2b` | Model name sent to the pruner endpoint. |
| `CODEX_PRUNER_API_KEY` | *(unset)* | Optional Bearer token for the pruner endpoint. |
| `CODEX_PRUNER_THRESHOLD_TOKENS` | `2000` | Minimum estimated token count (`bytes / 4`) for a recent tool output to be sent to the pruner. |
| `CODEX_PRUNER_TIMEOUT_MS` | `15000` | Per-request timeout in milliseconds for the pruner HTTP call. |
| `CODEX_POLICY_LOG` | *(unset)* | File path to append one JSONL record per model request. |

### `CODEX_POLICY_LOG` Schema

Each model request appends one JSON line containing only metadata (never prompt or tool-output content):

```json
{"policy":"mask","turn_index":4,"input_tokens_before":18420,"input_tokens_after":6110,"cached_tokens":2048,"output_tokens":412,"provider_input_tokens":6140,"pruner_calls":0,"latency_ms":2315}
```

`cached_tokens`, `output_tokens`, and `provider_input_tokens` are included whenever reported by the provider response.

## Pointing Codex at `gpt-6-luna` on the OpenAI Responses API

Codex's built-in `openai` provider uses the OpenAI Responses API (`wire_api = "responses"`) by default. Set `OPENAI_API_KEY` and pass `--model gpt-6-luna`:

```bash
export OPENAI_API_KEY="sk-..."
# Optional: override the Responses API base URL if using a proxy/staging endpoint
# export OPENAI_BASE_URL="https://api.openai.com/v1"
```

Or pin it in `$CODEX_HOME/config.toml`:

```toml
model = "gpt-6-luna"
model_provider = "openai"
```

## Starting the Local vLLM Pruner (for `mask_prune`)

```bash
vllm serve KRLabsOrg/squeez-2b --host 127.0.0.1 --port 8000
```

## Example Non-Interactive SWE-bench Run

Run inside a SWE-bench Verified container with the target repository checked out at `$REPO_DIR`:

```bash
cd "$REPO_DIR"

export OPENAI_API_KEY="sk-..."
export CODEX_CONTEXT_POLICY="mask_prune"
export CODEX_CONTEXT_MASK_KEEP_TURNS="10"
export CODEX_PRUNER_URL="http://127.0.0.1:8000/v1"
export CODEX_PRUNER_MODEL="KRLabsOrg/squeez-2b"
export CODEX_PRUNER_THRESHOLD_TOKENS="2000"
export CODEX_POLICY_LOG="/tmp/h3_runs/${INSTANCE_ID}_${CODEX_CONTEXT_POLICY}.jsonl"

codex exec \
  --model gpt-6-luna \
  --ephemeral \
  --dangerously-bypass-approvals-and-sandbox \
  --output-last-message "/tmp/h3_runs/${INSTANCE_ID}_last_message.txt" \
  "$(cat /tmp/problem_statement.txt)"

# Export the candidate patch for SWE-bench evaluation
git diff > "/tmp/h3_runs/${INSTANCE_ID}_${CODEX_CONTEXT_POLICY}.patch"
```

Notes:
- `--dangerously-bypass-approvals-and-sandbox` is intended only inside an externally sandboxed SWE-bench Docker container so the agent can edit files and run `pytest` non-interactively.
- `--ephemeral` avoids persisting rollout session files to disk.
- Swap `CODEX_CONTEXT_POLICY` across `raw`, `mask`, `mask_prune`, and `summarize_overflow` while keeping the prompt and container identical to compare token cost against resolve rate.
