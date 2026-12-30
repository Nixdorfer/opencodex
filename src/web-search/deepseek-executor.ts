import { runOutsideTurnReplay } from "../lib/turn-replay-gate";
/**
 * Execute ONE web search via DeepSeek's server-side Web Tools.
 *
 * DeepSeek offers server tools on the Chat Completions endpoint:
 *   - deepseek_web_search: web search; with thinking enabled it becomes
 *     "deep thinking search" (search, open pages, find-in-page over several
 *     reasoning steps) up to ~20 tool calls before answering.
 *   - deepseek_read_url: read links in the user message.
 * The model runs the tools server-side; the client only declares them.
 * Verified against https://api-docs.deepseek.com/guides/web_tools.md.
 *
 * Never throws — returns { error } so the caller injects a graceful tool result.
 */
import type { OcxProviderConfig } from "../types";
import { openaiChatCompletionsUrl } from "../adapters/openai-chat-url";
import { applyUpstreamRecoveryInit, fetchWithResetRetry } from "../lib/upstream-retry";
import { cancelBodyOnAbort, signalWithTimeout } from "../lib/abort";
import { readBoundedResponseBytes } from "../lib/bounded-body";
import { sidecarEnter } from "../lib/sidecar-tracker";
import { redactSecretString } from "../lib/redact";
import { MAX_SIDECAR_RESPONSE_BYTES, type WebSearchSource } from "./parse";
import { appendSafeWebSearchSource } from "./sources";
import { IMAGE_INSTRUCTION, type SidecarOutcome, type SidecarSettings } from "./executor";

/** The only origin that may receive the DeepSeek provider key from this executor. */
const DEEPSEEK_API_ORIGIN = "https://api.deepseek.com";
export const DEEPSEEK_SIDECAR_DEFAULT_MODEL = "deepseek-flash";

const DEEPSEEK_INSTRUCTION =
  "You are a web-research assistant. Use the deepseek_web_search tool when the question needs current " +
  "web information, and deepseek_read_url for links in the user's message. Then reply with a concise, " +
  "factual answer. End your reply with a Sources: section listing each source you used on its own " +
  "line as - Title: URL (one per line).";

function isRec(v: unknown): v is Record<string, unknown> {
  return !!v && typeof v === "object" && !Array.isArray(v);
}

/** Active key for the DeepSeek provider; the bare provider.apiKey is mirrored from the pool. */
export function deepseekSidecarApiKey(provider: OcxProviderConfig): string | undefined {
  const direct = typeof provider.apiKey === "string" ? provider.apiKey.trim() : "";
  if (direct) return direct;
  for (const entry of provider.apiKeyPool ?? []) {
    if (!entry || entry.disabled === true) continue;
    const key = typeof entry.key === "string" ? entry.key.trim() : "";
    if (key) return key;
  }
  return undefined;
}

/** Resolve the chat-completions URL without ever sending the key to a foreign origin. */
function deepseekChatCompletionsUrl(provider: OcxProviderConfig): string {
  const raw = typeof provider.baseUrl === "string" ? provider.baseUrl.trim() : "";
  if (raw) {
    try {
      if (new URL(raw).origin === DEEPSEEK_API_ORIGIN) return openaiChatCompletionsUrl(raw);
    } catch { /* malformed baseUrl: keep the canonical endpoint */ }
  }
  return DEEPSEEK_API_ORIGIN + "/chat/completions";
}

/** Map the sidecar's generic effort label onto DeepSeek's documented effort ladder. */
function deepseekReasoningEffort(value: string | undefined): string | undefined {
  switch (value) {
    case "low":
    case "minimal":
      return "low";
    case "high":
    case "medium":
    case "xhigh":
      return "high";
    case "max":
    case "ultra":
      return "max";
    default:
      return undefined;
  }
}

/** Strip DeepSeek's internal #<index> anchor so one page dedupes to one source. */
function cleanCitationUrl(value: unknown): string | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  if (!trimmed) return undefined;
  return trimmed.replace(/#\d+$/, "");
}

async function runDeepseekWebSearchInHelperScope(
  query: string,
  providerName: string,
  provider: OcxProviderConfig,
  settings: SidecarSettings,
  abortSignal?: AbortSignal,
): Promise<SidecarOutcome> {
  const apiKey = deepseekSidecarApiKey(provider);
  if (!apiKey) return { text: "", sources: [], error: "deepseek backend selected without a DeepSeek provider apiKey" };
  // The executor knows the secret; scrub the literal value before returning any text.
  const scrub = (s: string) => redactSecretString(s.split(apiKey).join("[redacted-deepseek-key]"));
  const url = deepseekChatCompletionsUrl(provider);
  const instruction = settings.describeImages ? DEEPSEEK_INSTRUCTION + IMAGE_INSTRUCTION : DEEPSEEK_INSTRUCTION;
  const body: Record<string, unknown> = {
    model: settings.model || DEEPSEEK_SIDECAR_DEFAULT_MODEL,
    thinking: { type: "enabled" },
    tools: [{ type: "deepseek_web_search" }, { type: "deepseek_read_url" }],
    messages: [
      { role: "system", content: instruction },
      { role: "user", content: query },
    ],
    stream: false,
  };
  const effort = deepseekReasoningEffort(settings.reasoning);
  if (effort !== undefined) body.reasoning_effort = effort;
  const linkedSignal = signalWithTimeout(settings.timeoutMs, abortSignal);
  const sidecarExit = sidecarEnter("web-search");
  const t0 = Date.now();
  try {
    const res = await fetchWithResetRetry(
      recovery => fetch(url, applyUpstreamRecoveryInit({
        method: "POST",
        headers: { "Content-Type": "application/json", "Authorization": "Bearer " + apiKey },
        body: JSON.stringify(body),
        signal: linkedSignal.signal,
        // Credential-bearing: never follow a redirect off the pinned origin.
        redirect: "manual",
      }, recovery)),
      { replaySafe: true, abortSignal: linkedSignal.signal, label: "deepseek-web-search-sidecar" },
    );
    const detachBodyGuard = cancelBodyOnAbort(res.body, linkedSignal.signal);
    try {
      let bounded: Awaited<ReturnType<typeof readBoundedResponseBytes>> | null = null;
      try {
        bounded = await readBoundedResponseBytes(res, {
          maxBytes: MAX_SIDECAR_RESPONSE_BYTES,
          signal: linkedSignal.signal,
        });
      } catch {
        const reason = linkedSignal.signal.reason;
        if (linkedSignal.signal.aborted && reason instanceof Error && reason.name === "TimeoutError") throw reason;
      }
      if (bounded?.oversized) {
        return { text: "", sources: [], error: "deepseek sidecar response exceeded byte bound" };
      }
      const text = bounded ? new TextDecoder().decode(bounded.bytes) : "";
      if (!res.ok) {
        return { text: "", sources: [], error: "deepseek sidecar HTTP " + res.status + ": " + scrub(text).slice(0, 200) };
      }
      let payload: unknown = null;
      try { payload = JSON.parse(text); } catch { /* mapper reports the stable error */ }
      return mapDeepseekSearchResponse(payload);
    } finally {
      detachBodyGuard();
    }
  } catch (e) {
    const kind = e instanceof Error && e.name === "TimeoutError" ? "timeout" : "connect_error";
    console.warn("[web-search] deepseek sidecar " + kind + " (" + (Date.now() - t0) + "ms) provider=" + providerName);
    return { text: "", sources: [], error: scrub(e instanceof Error ? e.message : String(e)) };
  } finally {
    sidecarExit();
    linkedSignal.cleanup();
  }
}

/** Map a DeepSeek Chat Completions web-tool response to the sidecar outcome shape. */
export function mapDeepseekSearchResponse(payload: unknown): SidecarOutcome {
  if (!isRec(payload)) {
    return { text: "", sources: [], error: "deepseek sidecar returned a non-JSON or shapeless body" };
  }
  if (payload.error !== undefined && payload.error !== null) {
    const message = isRec(payload.error) && typeof payload.error.message === "string"
      ? payload.error.message : "upstream error";
    return { text: "", sources: [], error: "deepseek sidecar error: " + redactSecretString(message).slice(0, 200) };
  }
  const choices = Array.isArray(payload.choices) ? payload.choices : [];
  const first = choices.find(isRec);
  const message = first && isRec(first.message) ? first.message : undefined;
  if (!message) return { text: "", sources: [], error: "deepseek sidecar returned no message" };
  const text = typeof message.content === "string" ? message.content.trim() : "";
  if (!text) return { text: "", sources: [], error: "deepseek sidecar returned an empty answer" };
  const sources: WebSearchSource[] = [];
  const addSource = (rawUrl: unknown, rawTitle: unknown): void => {
    const url = cleanCitationUrl(rawUrl);
    if (!url) return;
    const title = typeof rawTitle === "string" && rawTitle.trim().length > 0 ? rawTitle.trim() : undefined;
    appendSafeWebSearchSource(sources, title === undefined ? { url } : { url, title });
  };
  if (Array.isArray(message.annotations)) {
    for (const annotation of message.annotations) {
      if (!isRec(annotation)) continue;
      const citation = annotation.url_citation;
      if (!isRec(citation)) continue;
      addSource(citation.url, citation.title);
    }
  }
  if (Array.isArray(message.server_tool_calls)) {
    for (const step of message.server_tool_calls) {
      if (!isRec(step) || !Array.isArray(step.calls)) continue;
      for (const call of step.calls) {
        if (!isRec(call) || !Array.isArray(call.sources)) continue;
        for (const source of call.sources) {
          if (!isRec(source)) continue;
          addSource(source.url, source.title);
        }
      }
    }
  }
  return { text, sources };
}

/** A search sidecar is a separate request: its refusals never seal the caller's turn. */
export function runDeepseekWebSearch(...args: Parameters<typeof runDeepseekWebSearchInHelperScope>): ReturnType<typeof runDeepseekWebSearchInHelperScope> {
  return runOutsideTurnReplay(() => runDeepseekWebSearchInHelperScope(...args));
}
