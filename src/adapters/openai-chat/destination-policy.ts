import { isCanonicalMistralChat } from "../../providers/mistral-transport";
import { isVeniceBackedProvider } from "./provider-privacy";
import { configuredReasoningEfforts, resolveEffortAtOrBelow } from "../../reasoning-effort";
import type { OcxProviderConfig } from "../../types";

const MISTRAL_CHAT_POLICY = {
  rename: { max_completion_tokens: "max_tokens" },
  omit: ["user", "store", "thinking", "include_reasoning", "reasoning", "top_k"],
  /** Replayed inside message history by reasoning-capable Chat clients; Mistral's schema rejects them. */
  omitMessageFields: ["reasoning_content"],
} as const;

/** Final wire projection shared by native and translated Chat; caller objects are not mutated. */
export function applyChatDestinationPolicy(body: Record<string, unknown>, provider: OcxProviderConfig): void {
  // Prefer the application's system instructions, not the hosted default prelude.
  if (isVeniceBackedProvider(provider)) {
    const current = body.venice_parameters;
    const existing = current !== null && typeof current === "object" && !Array.isArray(current)
      ? current as Record<string, unknown> : {};
    // Venice relay policy: keep thinking enabled and return reasoning content by default;
    // never inject the hosted Venice system prompt.
    body.venice_parameters = {
      ...existing,
      include_venice_system_prompt: false,
      disable_thinking: false,
      strip_thinking_response: false,
    };
    if (body.reasoning_effort === undefined && body.reasoning === undefined && body.thinking === undefined) {
      body.reasoning_effort = "high";
    }
    // Venice GLM-5.3 responds without any reasoning when reasoning_effort is spelled out
    // (including its documented "high"); omitting the field lets its default thinking run.
    const modelId = typeof body.model === "string" ? body.model : "";
    if (modelId === "glm-5-3-flash-uncensored" || modelId.startsWith("glm-5-3-flash-uncensored:")) {
      delete body.reasoning_effort;
      delete body.reasoning;
      delete body.thinking;
    }
    if (body.stream === true && body.stream_options === undefined) {
      body.stream_options = { include_usage: true };
    }
  }
  if (!isCanonicalMistralChat(provider)) return;
  for (const [source, target] of Object.entries(MISTRAL_CHAT_POLICY.rename)) {
    if ((body[target] === undefined || body[target] === null) && body[source] !== undefined) body[target] = body[source];
    delete body[source];
  }
  for (const field of MISTRAL_CHAT_POLICY.omit) delete body[field];
  const messages = body.messages;
  if (Array.isArray(messages)) {
    let sanitized: unknown[] | undefined;
    for (let index = 0; index < messages.length; index++) {
      const message = messages[index];
      if (message === null || typeof message !== "object" || Array.isArray(message)) continue;
      const record = message as Record<string, unknown>;
      if (!MISTRAL_CHAT_POLICY.omitMessageFields.some((field) => field in record)) continue;
      const copy = { ...record };
      for (const field of MISTRAL_CHAT_POLICY.omitMessageFields) delete copy[field];
      (sanitized ??= [...messages])[index] = copy;
    }
    if (sanitized) body.messages = sanitized;
  }
}

/** Native Chat normally preserves effort spelling; Mistral requires its declared model ladder. */
export function mistralNativeChatEffort(provider: OcxProviderConfig, modelId: string, effort: string): string | undefined {
  if (!isCanonicalMistralChat(provider) || effort === "none") return effort;
  const supported = configuredReasoningEfforts(provider, modelId);
  return supported === undefined ? effort : resolveEffortAtOrBelow(effort, supported);
}
