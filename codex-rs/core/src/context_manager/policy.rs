use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::sync::Mutex;
use std::time::Duration;

use codex_http_client::ClientRouteClass;
use codex_http_client::HttpClient;
use codex_http_client::HttpClientBuilder;
use codex_http_client::HttpClientFactory;
use codex_protocol::models::ContentItem;
use codex_protocol::models::FunctionCallOutputBody;
use codex_protocol::models::FunctionCallOutputContentItem;
use codex_protocol::models::FunctionCallOutputPayload;
use codex_protocol::models::ReasoningItemContent;
use codex_protocol::models::ReasoningItemReasoningSummary;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::TokenUsage;
use codex_utils_output_truncation::approx_token_count;
use serde::Deserialize;
use serde::Serialize;
use sha1::Digest;
use sha1::Sha1;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::context_manager::estimate_item_token_count;

pub(crate) const ENV_CONTEXT_POLICY: &str = "CODEX_CONTEXT_POLICY";
pub(crate) const ENV_MASK_KEEP_TURNS: &str = "CODEX_CONTEXT_MASK_KEEP_TURNS";
pub(crate) const ENV_PRUNER_URL: &str = "CODEX_PRUNER_URL";
pub(crate) const ENV_PRUNER_MODEL: &str = "CODEX_PRUNER_MODEL";
pub(crate) const ENV_PRUNER_API_KEY: &str = "CODEX_PRUNER_API_KEY";
pub(crate) const ENV_PRUNER_THRESHOLD_TOKENS: &str = "CODEX_PRUNER_THRESHOLD_TOKENS";
pub(crate) const ENV_PRUNER_TIMEOUT_MS: &str = "CODEX_PRUNER_TIMEOUT_MS";
pub(crate) const ENV_POLICY_LOG: &str = "CODEX_POLICY_LOG";

pub(crate) const DEFAULT_MASK_KEEP_TURNS: usize = 10;
pub(crate) const DEFAULT_PRUNER_MODEL: &str = "KRLabsOrg/squeez-2b";
pub(crate) const DEFAULT_PRUNER_THRESHOLD_TOKENS: usize = 2_000;
pub(crate) const DEFAULT_PRUNER_TIMEOUT_MS: u64 = 15_000;

const PRUNER_SYSTEM_PROMPT: &str = "You are a context pruner. Given a query and a tool output, return only the lines and excerpts from the tool output that are relevant to the query. Preserve exact file paths, line numbers, symbols, and error messages.";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ContextPolicy {
    Raw,
    Mask,
    MaskPrune,
    #[default]
    SummarizeOverflow,
}

impl ContextPolicy {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Mask => "mask",
            Self::MaskPrune => "mask_prune",
            Self::SummarizeOverflow => "summarize_overflow",
        }
    }

    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "raw" => Some(Self::Raw),
            "mask" => Some(Self::Mask),
            "mask_prune" => Some(Self::MaskPrune),
            "summarize_overflow" | "" => Some(Self::SummarizeOverflow),
            _ => None,
        }
    }

    pub(crate) fn disables_auto_compaction(self) -> bool {
        matches!(self, Self::Raw)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ContextPolicyConfig {
    pub(crate) policy: ContextPolicy,
    pub(crate) mask_keep_last_turns: usize,
    pub(crate) pruner_url: Option<String>,
    pub(crate) pruner_model: String,
    pub(crate) pruner_api_key: Option<String>,
    pub(crate) pruner_threshold_tokens: usize,
    pub(crate) pruner_timeout: Duration,
    pub(crate) log_path: Option<PathBuf>,
}

impl Default for ContextPolicyConfig {
    fn default() -> Self {
        Self {
            policy: ContextPolicy::SummarizeOverflow,
            mask_keep_last_turns: DEFAULT_MASK_KEEP_TURNS,
            pruner_url: None,
            pruner_model: DEFAULT_PRUNER_MODEL.to_string(),
            pruner_api_key: None,
            pruner_threshold_tokens: DEFAULT_PRUNER_THRESHOLD_TOKENS,
            pruner_timeout: Duration::from_millis(DEFAULT_PRUNER_TIMEOUT_MS),
            log_path: None,
        }
    }
}

impl ContextPolicyConfig {
    pub(crate) fn from_env() -> Self {
        let policy = match std::env::var(ENV_CONTEXT_POLICY) {
            Ok(raw) => ContextPolicy::parse(&raw).unwrap_or_else(|| {
                warn!(
                    value = %raw,
                    "Unknown {ENV_CONTEXT_POLICY} value; falling back to summarize_overflow"
                );
                ContextPolicy::SummarizeOverflow
            }),
            Err(_) => ContextPolicy::SummarizeOverflow,
        };

        let mask_keep_last_turns = std::env::var(ENV_MASK_KEEP_TURNS)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_MASK_KEEP_TURNS);

        let pruner_url = non_empty_env(ENV_PRUNER_URL);
        let pruner_model =
            non_empty_env(ENV_PRUNER_MODEL).unwrap_or_else(|| DEFAULT_PRUNER_MODEL.to_string());
        let pruner_api_key = non_empty_env(ENV_PRUNER_API_KEY);
        let pruner_threshold_tokens = std::env::var(ENV_PRUNER_THRESHOLD_TOKENS)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_PRUNER_THRESHOLD_TOKENS);
        let pruner_timeout_ms = std::env::var(ENV_PRUNER_TIMEOUT_MS)
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_PRUNER_TIMEOUT_MS);
        let log_path = non_empty_env(ENV_POLICY_LOG).map(PathBuf::from);

        Self {
            policy,
            mask_keep_last_turns,
            pruner_url,
            pruner_model,
            pruner_api_key,
            pruner_threshold_tokens,
            pruner_timeout: Duration::from_millis(pruner_timeout_ms),
            log_path,
        }
    }
}

pub(crate) fn disables_auto_compaction() -> bool {
    std::env::var(ENV_CONTEXT_POLICY)
        .ok()
        .and_then(|raw| ContextPolicy::parse(&raw))
        .is_some_and(ContextPolicy::disables_auto_compaction)
}

#[derive(Debug, Clone)]
pub(crate) struct PolicyApplication {
    pub(crate) policy: ContextPolicy,
    pub(crate) input_tokens_before: i64,
    pub(crate) input_tokens_after: i64,
    pub(crate) pruner_calls: u64,
    pub(crate) log_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct PolicyLogEntry {
    pub(crate) policy: String,
    pub(crate) turn_index: u64,
    pub(crate) input_tokens_before: i64,
    pub(crate) input_tokens_after: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) cached_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) output_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) provider_input_tokens: Option<i64>,
    pub(crate) pruner_calls: u64,
    pub(crate) latency_ms: u64,
}

impl PolicyApplication {
    pub(crate) fn record_log(
        &self,
        turn_index: u64,
        token_usage: Option<&TokenUsage>,
        latency: Duration,
    ) {
        let Some(path) = self.log_path.as_deref() else {
            return;
        };
        let entry = PolicyLogEntry {
            policy: self.policy.as_str().to_string(),
            turn_index,
            input_tokens_before: self.input_tokens_before,
            input_tokens_after: self.input_tokens_after,
            cached_tokens: token_usage.map(|u| u.cached_input_tokens),
            output_tokens: token_usage.map(|u| u.output_tokens),
            provider_input_tokens: token_usage.map(|u| u.input_tokens),
            pruner_calls: self.pruner_calls,
            latency_ms: latency.as_millis() as u64,
        };
        append_policy_log(path, &entry);
    }
}

pub(crate) fn append_policy_log(path: &Path, entry: &PolicyLogEntry) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(err) = std::fs::create_dir_all(parent)
    {
        warn!(path = %path.display(), error = %err, "Failed to create directory for CODEX_POLICY_LOG");
        return;
    }
    let mut buf = match serde_json::to_vec(entry) {
        Ok(buf) => buf,
        Err(err) => {
            warn!(error = %err, "Failed to serialize policy log entry");
            return;
        }
    };
    buf.push(b'\n');
    match OpenOptions::new().create(true).append(true).open(path) {
        Ok(mut file) => {
            if let Err(err) = file.write_all(&buf) {
                warn!(path = %path.display(), error = %err, "Failed to write CODEX_POLICY_LOG entry");
            }
        }
        Err(err) => {
            warn!(path = %path.display(), error = %err, "Failed to open CODEX_POLICY_LOG");
        }
    }
}

const PRUNER_CACHE_MAX_ENTRIES: usize = 512;
static PRUNER_CACHE: LazyLock<Mutex<HashMap<[u8; 20], String>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn pruner_cache_key(endpoint: &str, model: &str, query: &str, text: &str) -> [u8; 20] {
    let mut hasher = Sha1::new();
    hasher.update(endpoint.as_bytes());
    hasher.update([0]);
    hasher.update(model.as_bytes());
    hasher.update([0]);
    hasher.update(query.as_bytes());
    hasher.update([0]);
    hasher.update(text.as_bytes());
    hasher.finalize().into()
}

pub(crate) async fn apply_context_policy_from_env(
    items: &mut [ResponseItem],
    http_client_factory: Option<&HttpClientFactory>,
    cancellation_token: &CancellationToken,
) -> PolicyApplication {
    let config = ContextPolicyConfig::from_env();
    apply_context_policy(items, &config, http_client_factory, cancellation_token).await
}

pub(crate) async fn apply_context_policy(
    items: &mut [ResponseItem],
    config: &ContextPolicyConfig,
    http_client_factory: Option<&HttpClientFactory>,
    cancellation_token: &CancellationToken,
) -> PolicyApplication {
    let input_tokens_before = estimate_items_tokens(items);
    let mut pruner_calls = 0;

    match config.policy {
        ContextPolicy::Raw | ContextPolicy::SummarizeOverflow => {}
        ContextPolicy::Mask => {
            apply_observation_masking(items, config.mask_keep_last_turns);
        }
        ContextPolicy::MaskPrune => {
            let (turn_indices, cutoff_turn) =
                apply_observation_masking(items, config.mask_keep_last_turns);
            pruner_calls = apply_recent_pruning(
                items,
                &turn_indices,
                cutoff_turn,
                config,
                http_client_factory,
                cancellation_token,
            )
            .await;
        }
    }

    let input_tokens_after = match config.policy {
        ContextPolicy::Raw | ContextPolicy::SummarizeOverflow => input_tokens_before,
        ContextPolicy::Mask | ContextPolicy::MaskPrune => estimate_items_tokens(items),
    };

    PolicyApplication {
        policy: config.policy,
        input_tokens_before,
        input_tokens_after,
        pruner_calls,
        log_path: config.log_path.clone(),
    }
}

fn estimate_items_tokens(items: &[ResponseItem]) -> i64 {
    items
        .iter()
        .map(estimate_item_token_count)
        .fold(0i64, i64::saturating_add)
}

/// Assigns a monotonic agent-turn index to each item in the request history.
///
/// Parallel tool calls and their outputs stay in the same turn; a new turn begins
/// when a non-tool-output item follows a tool output, or on a new user message.
fn assign_turn_indices(items: &[ResponseItem]) -> (Vec<usize>, usize) {
    if items.is_empty() {
        return (Vec::new(), 0);
    }

    let mut turn_indices = Vec::with_capacity(items.len());
    let mut current_turn = 0usize;
    let mut saw_tool_output = false;

    for (idx, item) in items.iter().enumerate() {
        if is_tool_output(item) {
            turn_indices.push(current_turn);
            saw_tool_output = true;
        } else {
            let is_user_message =
                matches!(item, ResponseItem::Message { role, .. } if role == "user");
            if saw_tool_output || (idx > 0 && is_user_message) {
                current_turn += 1;
                saw_tool_output = false;
            }
            turn_indices.push(current_turn);
        }
    }

    (turn_indices, current_turn + 1)
}

fn is_tool_output(item: &ResponseItem) -> bool {
    matches!(
        item,
        ResponseItem::FunctionCallOutput { .. } | ResponseItem::CustomToolCallOutput { .. }
    )
}

fn payload_byte_len(payload: &FunctionCallOutputPayload) -> usize {
    match &payload.body {
        FunctionCallOutputBody::Text(text) => text.len(),
        FunctionCallOutputBody::ContentItems(items) => payload
            .body
            .to_text()
            .map(|text| text.len())
            .unwrap_or_else(|| {
                serde_json::to_string(items)
                    .map(|json| json.len())
                    .unwrap_or(0)
            }),
    }
}

fn masked_placeholder(call_id: &str, original_bytes: usize) -> String {
    format!("[tool output masked: call_id={call_id}, original_bytes={original_bytes}]")
}

fn apply_observation_masking(
    items: &mut [ResponseItem],
    keep_last_turns: usize,
) -> (Vec<usize>, usize) {
    let (turn_indices, total_turns) = assign_turn_indices(items);
    let cutoff_turn = total_turns.saturating_sub(keep_last_turns);

    for (item, &turn_idx) in items.iter_mut().zip(turn_indices.iter()) {
        if turn_idx >= cutoff_turn {
            continue;
        }
        match item {
            ResponseItem::FunctionCallOutput {
                call_id, output, ..
            } => {
                let cid = call_id.as_deref().unwrap_or("unknown");
                let bytes = payload_byte_len(output);
                output.body = FunctionCallOutputBody::Text(masked_placeholder(cid, bytes));
            }
            ResponseItem::CustomToolCallOutput {
                call_id, output, ..
            } => {
                let bytes = payload_byte_len(output);
                output.body = FunctionCallOutputBody::Text(masked_placeholder(call_id, bytes));
            }
            _ => {}
        }
    }

    (turn_indices, cutoff_turn)
}

fn payload_is_text_only(payload: &FunctionCallOutputPayload) -> bool {
    match &payload.body {
        FunctionCallOutputBody::Text(_) => true,
        FunctionCallOutputBody::ContentItems(items) => items
            .iter()
            .all(|item| matches!(item, FunctionCallOutputContentItem::InputText { .. })),
    }
}

async fn apply_recent_pruning(
    items: &mut [ResponseItem],
    turn_indices: &[usize],
    cutoff_turn: usize,
    config: &ContextPolicyConfig,
    http_client_factory: Option<&HttpClientFactory>,
    cancellation_token: &CancellationToken,
) -> u64 {
    let mut candidates: Vec<(usize, String, String, String, usize)> = Vec::new();

    for (idx, (item, &turn_idx)) in items.iter().zip(turn_indices.iter()).enumerate() {
        if turn_idx < cutoff_turn {
            continue;
        }
        let (call_id, output) = match item {
            ResponseItem::FunctionCallOutput {
                call_id, output, ..
            } => (call_id.as_deref().unwrap_or("unknown"), output),
            ResponseItem::CustomToolCallOutput {
                call_id, output, ..
            } => (call_id.as_str(), output),
            _ => continue,
        };
        if !payload_is_text_only(output) {
            continue;
        }
        let Some(text) = output.body.to_text() else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        let estimated_tokens = approx_token_count(&text);
        if estimated_tokens <= config.pruner_threshold_tokens {
            continue;
        }
        let query = extract_query_for_tool_output(items, idx, call_id);
        candidates.push((idx, call_id.to_string(), query, text, estimated_tokens));
    }

    if candidates.is_empty() || cancellation_token.is_cancelled() {
        return 0;
    }

    let Some(pruner_url) = config.pruner_url.as_deref() else {
        for (_, call_id, _, _, estimated_tokens) in &candidates {
            warn!(
                call_id = %call_id,
                estimated_tokens,
                "mask_prune: {ENV_PRUNER_URL} is not set; falling back to unpruned tool output"
            );
        }
        return 0;
    };

    let endpoint = resolve_chat_completions_url(pruner_url);
    let mut client: Option<HttpClient> = None;
    let mut pruner_calls = 0u64;

    for (idx, call_id, query, text, estimated_tokens) in candidates {
        if cancellation_token.is_cancelled() {
            break;
        }

        let cache_key = pruner_cache_key(&endpoint, &config.pruner_model, &query, &text);
        if let Some(cached) = PRUNER_CACHE
            .lock()
            .ok()
            .and_then(|cache| cache.get(&cache_key).cloned())
        {
            match &mut items[idx] {
                ResponseItem::FunctionCallOutput { output, .. }
                | ResponseItem::CustomToolCallOutput { output, .. } => {
                    output.body = FunctionCallOutputBody::Text(cached);
                }
                _ => {}
            }
            continue;
        }

        let http_client = match &client {
            Some(existing) => existing,
            None => {
                let built = match http_client_factory {
                    Some(factory) => factory
                        .build_client(&endpoint, ClientRouteClass::Other)
                        .map_err(|err| err.to_string()),
                    None => HttpClientBuilder::new()
                        .build_direct()
                        .map_err(|err| err.to_string()),
                };
                match built {
                    Ok(built) => client.insert(built),
                    Err(err) => {
                        warn!(
                            error = %err,
                            "mask_prune: failed to construct HTTP client; falling back to unpruned tool outputs"
                        );
                        return pruner_calls;
                    }
                }
            }
        };

        pruner_calls += 1;
        let prune_result = tokio::select! {
            biased;
            () = cancellation_token.cancelled() => {
                break;
            }
            result = call_pruner(
                http_client,
                &endpoint,
                &config.pruner_model,
                config.pruner_api_key.as_deref(),
                config.pruner_timeout,
                &query,
                &text,
            ) => result,
        };
        match prune_result {
            Ok(pruned) => {
                if let Ok(mut cache) = PRUNER_CACHE.lock() {
                    if cache.len() >= PRUNER_CACHE_MAX_ENTRIES {
                        cache.clear();
                    }
                    cache.insert(cache_key, pruned.clone());
                }
                match &mut items[idx] {
                    ResponseItem::FunctionCallOutput { output, .. }
                    | ResponseItem::CustomToolCallOutput { output, .. } => {
                        output.body = FunctionCallOutputBody::Text(pruned);
                    }
                    _ => {}
                }
            }
            Err(err) => {
                warn!(
                    call_id = %call_id,
                    estimated_tokens,
                    error = %err,
                    "mask_prune: pruner request failed; falling back to unpruned tool output"
                );
            }
        }
    }

    pruner_calls
}

fn extract_query_for_tool_output(items: &[ResponseItem], output_idx: usize, call_id: &str) -> String {
    let call_idx = (0..output_idx)
        .rev()
        .find(|&idx| item_matches_call_id(&items[idx], call_id))
        .unwrap_or(output_idx);

    for idx in (0..call_idx).rev() {
        if let Some(text) = assistant_reasoning_or_message_text(&items[idx]) {
            return text;
        }
    }

    for idx in (0..call_idx).rev() {
        if let ResponseItem::Message { role, content, .. } = &items[idx]
            && role == "user"
            && let Some(text) = extract_content_items_text(content)
        {
            return text;
        }
    }

    "Extract the parts of this tool output relevant to the current task.".to_string()
}

fn item_matches_call_id(item: &ResponseItem, target_call_id: &str) -> bool {
    match item {
        ResponseItem::FunctionCall { call_id, .. }
        | ResponseItem::CustomToolCall { call_id, .. } => call_id == target_call_id,
        ResponseItem::LocalShellCall { call_id, .. } => call_id.as_deref() == Some(target_call_id),
        _ => false,
    }
}

fn assistant_reasoning_or_message_text(item: &ResponseItem) -> Option<String> {
    match item {
        ResponseItem::Reasoning {
            summary, content, ..
        } => {
            if let Some(parts) = content {
                let text = parts
                    .iter()
                    .filter_map(|part| match part {
                        ReasoningItemContent::ReasoningText { text }
                        | ReasoningItemContent::Text { text } => {
                            let trimmed = text.trim();
                            (!trimmed.is_empty()).then_some(trimmed)
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if !text.is_empty() {
                    return Some(text);
                }
            }
            let summary_text = summary
                .iter()
                .filter_map(|part| match part {
                    ReasoningItemReasoningSummary::SummaryText { text } => {
                        let trimmed = text.trim();
                        (!trimmed.is_empty()).then_some(trimmed)
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            (!summary_text.is_empty()).then_some(summary_text)
        }
        ResponseItem::Message { role, content, .. } if role == "assistant" => {
            extract_content_items_text(content)
        }
        _ => None,
    }
}

fn extract_content_items_text(content: &[ContentItem]) -> Option<String> {
    let text = content
        .iter()
        .filter_map(|part| match part {
            ContentItem::InputText { text } | ContentItem::OutputText { text, .. } => {
                let trimmed = text.trim();
                (!trimmed.is_empty()).then_some(trimmed)
            }
            ContentItem::InputImage { .. } | ContentItem::InputAudio { .. } => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    (!text.is_empty()).then_some(text)
}

fn resolve_chat_completions_url(base: &str) -> String {
    let trimmed = base.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

#[derive(Serialize)]
struct PrunerRequest<'a> {
    model: &'a str,
    messages: [PrunerMessage<'a>; 2],
    temperature: f32,
}

#[derive(Serialize)]
struct PrunerMessage<'a> {
    role: &'a str,
    content: String,
}

#[derive(Deserialize)]
struct PrunerResponse {
    choices: Vec<PrunerChoice>,
}

#[derive(Deserialize)]
struct PrunerChoice {
    message: PrunerChoiceMessage,
}

#[derive(Deserialize)]
struct PrunerChoiceMessage {
    content: Option<String>,
}

async fn call_pruner(
    client: &HttpClient,
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    timeout: Duration,
    query: &str,
    tool_output: &str,
) -> Result<String, String> {
    let body = PrunerRequest {
        model,
        messages: [
            PrunerMessage {
                role: "system",
                content: PRUNER_SYSTEM_PROMPT.to_string(),
            },
            PrunerMessage {
                role: "user",
                content: format!("Query:\n{query}\n\nTool output:\n{tool_output}"),
            },
        ],
        temperature: 0.0,
    };

    let mut req = client.post(endpoint).timeout(timeout).json(&body);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }

    let resp = req
        .send()
        .await
        .map_err(|err| format!("request error: {err}"))?
        .error_for_status()
        .map_err(|err| format!("http status error: {err}"))?;

    let parsed: PrunerResponse = resp
        .json()
        .await
        .map_err(|err| format!("response parse error: {err}"))?;

    let content = parsed
        .choices
        .into_iter()
        .next()
        .and_then(|choice| choice.message.content)
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .ok_or_else(|| "empty pruner response".to_string())?;

    Ok(content)
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context_manager::ContextManager;
    use codex_attachment_store::InlineAttachmentStore;
    use codex_protocol::ResponseItemId;
    use codex_protocol::openai_models::InputModality;
    use codex_thread_context_ids_test_support::thread_context_ids;
    use pretty_assertions::assert_eq;
    use tempfile::tempdir;
    use wiremock::Mock;
    use wiremock::MockServer;
    use wiremock::ResponseTemplate;
    use wiremock::matchers::method;
    use wiremock::matchers::path;

    fn user_msg(text: &str) -> ResponseItem {
        ResponseItem::Message {
            encrypted_content: None,
            status: None,
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: text.to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        }
    }

    fn assistant_msg(text: &str) -> ResponseItem {
        ResponseItem::Message {
            encrypted_content: None,
            status: None,
            id: None,
            role: "assistant".to_string(),
            content: vec![ContentItem::OutputText {
                text: text.to_string(),
                annotations: None,
                logprobs: None,
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        }
    }

    fn reasoning_item(summary: &str) -> ResponseItem {
        ResponseItem::Reasoning {
            id: None,
            summary: vec![ReasoningItemReasoningSummary::SummaryText {
                text: summary.to_string(),
            }],
            content: None,
            encrypted_content: None,
            internal_chat_message_metadata_passthrough: None,
        }
    }

    fn fn_call(call_id: &str) -> ResponseItem {
        ResponseItem::FunctionCall {
            id: None,
            name: "shell".to_string(),
            namespace: None,
            arguments: "{}".to_string(),
            encrypted_function_args: None,
            call_id: call_id.to_string(),
            status: None,
            encrypted_content: None,
            internal_chat_message_metadata_passthrough: None,
        }
    }

    fn fn_output(call_id: &str, text: &str) -> ResponseItem {
        ResponseItem::FunctionCallOutput {
            id: Some(ResponseItemId::from_server(format!("item-{call_id}"))),
            call_id: Some(call_id.to_string()),
            name: Some("shell".to_string()),
            namespace: None,
            output: FunctionCallOutputPayload::from_text(text.to_string()),
            internal_chat_message_metadata_passthrough: None,
        }
    }

    fn custom_call(call_id: &str) -> ResponseItem {
        ResponseItem::CustomToolCall {
            encrypted_content: None,
            id: None,
            status: None,
            call_id: call_id.to_string(),
            name: "apply_patch".to_string(),
            namespace: None,
            input: "*** Begin Patch".to_string(),
            internal_chat_message_metadata_passthrough: None,
        }
    }

    fn custom_output(call_id: &str, text: &str) -> ResponseItem {
        ResponseItem::CustomToolCallOutput {
            id: Some(ResponseItemId::from_server(format!("custom-{call_id}"))),
            call_id: call_id.to_string(),
            name: Some("apply_patch".to_string()),
            output: FunctionCallOutputPayload::from_text(text.to_string()),
            internal_chat_message_metadata_passthrough: None,
        }
    }

    #[tokio::test]
    async fn mask_replaces_old_outputs_keeps_recent_and_leaves_stored_history_untouched() {
        let mut history = ContextManager::new(thread_context_ids(), None);
        let mut stored_items = vec![user_msg("Fix the bug in foo.py")];
        for i in 0..12 {
            let cid = format!("call_{i}");
            if i == 1 {
                stored_items.push(custom_call(&cid));
                stored_items.push(custom_output(&cid, &format!("custom payload {i}: {}", "x".repeat(200))));
            } else {
                stored_items.push(fn_call(&cid));
                stored_items.push(fn_output(&cid, &format!("tool output {i}: {}", "a".repeat(200))));
            }
        }
        history.record_items(
            &stored_items,
            codex_utils_output_truncation::TruncationPolicy::Bytes(10_000),
        );

        // Project a per-request copy just like run_sampling_request does.
        let mut prompt_input: Vec<ResponseItem> = history
            .clone()
            .for_prompt_annotated(&[InputModality::Text], &InlineAttachmentStore)
            .await
            .into_iter()
            .map(codex_history::ResponseItemEnvelope::into_item)
            .collect();

        let config = ContextPolicyConfig {
            policy: ContextPolicy::Mask,
            mask_keep_last_turns: 10,
            ..Default::default()
        };
        let cancel = CancellationToken::new();
        let applied = apply_context_policy(&mut prompt_input, &config, None, &cancel).await;

        assert_eq!(applied.policy, ContextPolicy::Mask);
        assert!(applied.input_tokens_after < applied.input_tokens_before);
        assert_eq!(applied.pruner_calls, 0);

        // First 2 turns (call_0 and call_1) must be masked; call_2..call_11 (last 10 turns) kept.
        let outputs: Vec<&ResponseItem> = prompt_input
            .iter()
            .filter(|item| is_tool_output(item))
            .collect();
        assert_eq!(outputs.len(), 12);

        for (i, item) in outputs.iter().enumerate() {
            let expected_cid = format!("call_{i}");
            match item {
                ResponseItem::FunctionCallOutput {
                    id,
                    call_id,
                    output,
                    ..
                } => {
                    assert_eq!(call_id.as_deref(), Some(expected_cid.as_str()));
                    assert_eq!(id.as_ref().map(|v| v.as_str()), Some(format!("item-{expected_cid}").as_str()));
                    let text = output.text_content().expect("text output");
                    if i < 2 {
                        let expected_bytes = format!("tool output {i}: {}", "a".repeat(200)).len();
                        assert_eq!(
                            text,
                            format!("[tool output masked: call_id={expected_cid}, original_bytes={expected_bytes}]")
                        );
                    } else {
                        assert!(text.starts_with(&format!("tool output {i}: ")));
                    }
                }
                ResponseItem::CustomToolCallOutput {
                    id,
                    call_id,
                    output,
                    ..
                } => {
                    assert_eq!(call_id, &expected_cid);
                    assert_eq!(id.as_ref().map(|v| v.as_str()), Some(format!("custom-{expected_cid}").as_str()));
                    let text = output.text_content().expect("text output");
                    let expected_bytes = format!("custom payload {i}: {}", "x".repeat(200)).len();
                    assert_eq!(
                        text,
                        format!("[tool output masked: call_id={expected_cid}, original_bytes={expected_bytes}]")
                    );
                }
                other => panic!("unexpected item: {other:?}"),
            }
        }

        // Stored history must remain completely unmasked.
        let stored_first_output = history
            .raw_items()
            .find(|item| matches!(item, ResponseItem::FunctionCallOutput { call_id: Some(cid), .. } if cid == "call_0"))
            .expect("call_0 in stored history");
        if let ResponseItem::FunctionCallOutput { output, .. } = stored_first_output {
            assert!(
                output
                    .text_content()
                    .expect("stored text")
                    .starts_with("tool output 0: ")
            );
        }
    }

    #[tokio::test]
    async fn mask_prune_prunes_large_recent_output_with_mock_pruner() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "src/foo.py:42: ValueError: bad input"
                    }
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let large_output = "noisy log line\n".repeat(800); // ~12,000 bytes => ~3,000 tokens (> 2,000)
        let small_output = "short ok output".to_string();

        let mut items = vec![
            user_msg("Investigate failure"),
            reasoning_item("Checking old logs first"),
            fn_call("old_call"),
            fn_output("old_call", &"old ".repeat(1000)),
            assistant_msg("Now running pytest to find the exact traceback"),
            fn_call("recent_large"),
            fn_output("recent_large", &large_output),
            fn_call("recent_small"),
            fn_output("recent_small", &small_output),
        ];

        let config = ContextPolicyConfig {
            policy: ContextPolicy::MaskPrune,
            mask_keep_last_turns: 2,
            pruner_url: Some(server.uri()),
            pruner_threshold_tokens: 2_000,
            pruner_timeout: Duration::from_secs(5),
            ..Default::default()
        };

        let cancel = CancellationToken::new();
        let mut second_request_items = items.clone();
        let applied = apply_context_policy(&mut items, &config, None, &cancel).await;
        assert_eq!(applied.policy, ContextPolicy::MaskPrune);
        assert_eq!(applied.pruner_calls, 1);
        assert!(applied.input_tokens_after < applied.input_tokens_before);

        // A second sampling request with the same unmasked output should hit the cache.
        let applied_cached =
            apply_context_policy(&mut second_request_items, &config, None, &cancel).await;
        assert_eq!(applied_cached.pruner_calls, 0);
        if let ResponseItem::FunctionCallOutput { output, .. } = &second_request_items[6] {
            assert_eq!(
                output.text_content().unwrap(),
                "src/foo.py:42: ValueError: bad input"
            );
        } else {
            panic!("expected cached recent_large output");
        }

        // Verify the request sent to the mock pruner included the assistant query.
        let received = server.received_requests().await.expect("requests");
        assert_eq!(received.len(), 1);
        let req_json: serde_json::Value =
            serde_json::from_slice(&received[0].body).expect("json body");
        assert_eq!(req_json["model"], DEFAULT_PRUNER_MODEL);
        let user_content = req_json["messages"][1]["content"].as_str().expect("user content");
        assert!(user_content.contains("Now running pytest to find the exact traceback"));

        // old_call is masked, recent_large is pruned, recent_small is untouched.
        if let ResponseItem::FunctionCallOutput { output, .. } = &items[3] {
            assert!(output.text_content().unwrap().starts_with("[tool output masked: call_id=old_call"));
        } else {
            panic!("expected old_call output");
        }
        if let ResponseItem::FunctionCallOutput { output, .. } = &items[6] {
            assert_eq!(
                output.text_content().unwrap(),
                "src/foo.py:42: ValueError: bad input"
            );
        } else {
            panic!("expected recent_large output");
        }
        if let ResponseItem::FunctionCallOutput { output, .. } = &items[8] {
            assert_eq!(output.text_content().unwrap(), small_output);
        } else {
            panic!("expected recent_small output");
        }
    }

    #[tokio::test]
    async fn mask_prune_falls_back_to_unpruned_on_pruner_error_and_timeout() {
        // Case 1: HTTP 500 from mock pruner -> fallback to original output.
        let err_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("internal error"))
            .expect(1)
            .mount(&err_server)
            .await;

        let large_output = "important stack trace line\n".repeat(400); // > 2,000 tokens
        let mut items = vec![
            user_msg("Debug crash"),
            reasoning_item("Inspecting test output"),
            fn_call("c1"),
            fn_output("c1", &large_output),
        ];
        let config = ContextPolicyConfig {
            policy: ContextPolicy::MaskPrune,
            mask_keep_last_turns: 10,
            pruner_url: Some(err_server.uri()),
            pruner_threshold_tokens: 2_000,
            pruner_timeout: Duration::from_secs(5),
            ..Default::default()
        };

        let cancel = CancellationToken::new();
        let applied = apply_context_policy(&mut items, &config, None, &cancel).await;
        assert_eq!(applied.pruner_calls, 1);
        assert_eq!(applied.input_tokens_before, applied.input_tokens_after);
        if let ResponseItem::FunctionCallOutput { output, .. } = &items[3] {
            assert_eq!(output.text_content().unwrap(), large_output);
        } else {
            panic!("expected FunctionCallOutput");
        }

        // Case 2: Slow mock pruner exceeding timeout -> fallback to original output.
        let slow_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_millis(500))
                    .set_body_json(serde_json::json!({
                        "choices": [{"message": {"content": "too late"}}]
                    })),
            )
            .mount(&slow_server)
            .await;

        let timeout_config = ContextPolicyConfig {
            policy: ContextPolicy::MaskPrune,
            mask_keep_last_turns: 10,
            pruner_url: Some(slow_server.uri()),
            pruner_threshold_tokens: 2_000,
            pruner_timeout: Duration::from_millis(50),
            ..Default::default()
        };
        let applied_timeout = apply_context_policy(&mut items, &timeout_config, None, &cancel).await;
        assert_eq!(applied_timeout.pruner_calls, 1);
        if let ResponseItem::FunctionCallOutput { output, .. } = &items[3] {
            assert_eq!(output.text_content().unwrap(), large_output);
        } else {
            panic!("expected FunctionCallOutput");
        }

        // Case 3: Cancelled turn token skips pruner HTTP calls immediately.
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let applied_cancelled =
            apply_context_policy(&mut items, &timeout_config, None, &cancelled).await;
        assert_eq!(applied_cancelled.pruner_calls, 0);
    }

    #[test]
    fn raw_policy_disables_auto_compaction_and_others_do_not() {
        assert!(ContextPolicy::Raw.disables_auto_compaction());
        assert!(!ContextPolicy::Mask.disables_auto_compaction());
        assert!(!ContextPolicy::MaskPrune.disables_auto_compaction());
        assert!(!ContextPolicy::SummarizeOverflow.disables_auto_compaction());
    }

    #[test]
    fn policy_log_writes_jsonl_without_content() {
        let dir = tempdir().expect("tempdir");
        let log_file = dir.path().join("policy.jsonl");
        let app = PolicyApplication {
            policy: ContextPolicy::Mask,
            input_tokens_before: 12_000,
            input_tokens_after: 4_500,
            pruner_calls: 0,
            log_path: Some(log_file.clone()),
        };
        let usage = TokenUsage {
            input_tokens: 4_510,
            cached_input_tokens: 1_200,
            output_tokens: 320,
            ..Default::default()
        };
        app.record_log(3, Some(&usage), Duration::from_millis(842));

        let raw = std::fs::read_to_string(&log_file).expect("read log");
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 1);
        let parsed: PolicyLogEntry = serde_json::from_str(lines[0]).expect("parse jsonl");
        assert_eq!(
            parsed,
            PolicyLogEntry {
                policy: "mask".to_string(),
                turn_index: 3,
                input_tokens_before: 12_000,
                input_tokens_after: 4_500,
                cached_tokens: Some(1_200),
                output_tokens: Some(320),
                provider_input_tokens: Some(4_510),
                pruner_calls: 0,
                latency_ms: 842,
            }
        );
    }
}
