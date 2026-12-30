import { CODEX_REASONING_LEVELS } from "./reasoning-effort";

/** Global model-effort policy: clients may choose low or high; every other value settles on high. */
export const MODEL_REASONING_EFFORTS = ["low", "high"] as const;
export type ModelReasoningEffort = (typeof MODEL_REASONING_EFFORTS)[number];
export const DEFAULT_MODEL_REASONING_EFFORT: ModelReasoningEffort = "high";

const NON_STRENGTH_EFFORTS = new Set([
  "none", "minimal", "enabled", "disabled", "off", "on", "adaptive", "persistent",
]);

type Rec = Record<string, unknown>;

function isRec(value: unknown): value is Rec {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function normalizeModelReasoningEffort(value: unknown): ModelReasoningEffort {
  return typeof value === "string" && value.trim().toLowerCase() === "low" ? "low" : "high";
}

export function modelReasoningLevels(): { effort: string; description: string }[] {
  return MODEL_REASONING_EFFORTS.map(effort => ({
    effort,
    description: CODEX_REASONING_LEVELS.find(level => level.effort === effort)?.description ?? `${effort} reasoning`,
  }));
}

export function reasoningEffortsAreCapable(efforts: readonly unknown[] | undefined): boolean {
  if (!Array.isArray(efforts) || efforts.length === 0) return false;
  return efforts.some(item => {
    const effort = typeof item === "string" ? item : isRec(item) && typeof item.effort === "string" ? item.effort : "";
    return effort.length > 0 && !NON_STRENGTH_EFFORTS.has(effort.toLowerCase());
  });
}

/** Restrict a reasoning-capable ladder to low/high; an explicit empty/non-effort ladder stays as-is. */
export function normalizeModelReasoningLadder<T extends string>(efforts: readonly T[] | undefined): string[] | undefined {
  if (efforts === undefined) return undefined;
  return reasoningEffortsAreCapable(efforts) ? [...MODEL_REASONING_EFFORTS] : [...efforts];
}

/** Normalize a gathered CatalogModel without changing non-reasoning rows. */
export function normalizeCatalogModelEffortPolicy<T extends object>(model: T): T {
  const record = model as Rec;
  if (!Array.isArray(record.reasoningEfforts) || !reasoningEffortsAreCapable(record.reasoningEfforts)) return model;
  const { configuredPersistentReasoning: _persistent, ...rest } = record;
  return {
    ...rest,
    reasoningEfforts: [...MODEL_REASONING_EFFORTS],
    defaultReasoningEffort: DEFAULT_MODEL_REASONING_EFFORT,
  } as T;
}

/** Normalize a raw Codex catalog entry written to disk or returned by a catalog API. */
export function applyModelEffortPolicyToCatalogEntry(entry: Rec): boolean {
  const levels = entry.supported_reasoning_levels;
  if (!Array.isArray(levels) || !reasoningEffortsAreCapable(levels)) return false;
  entry.supported_reasoning_levels = modelReasoningLevels();
  entry.default_reasoning_level = DEFAULT_MODEL_REASONING_EFFORT;
  if (Object.hasOwn(entry, "multi_agent_reasoning_effort")) {
    entry.multi_agent_reasoning_effort = DEFAULT_MODEL_REASONING_EFFORT;
  }
  if (isRec(entry.model_messages)) {
    const messages = { ...entry.model_messages };
    let changed = false;
    for (const key of ["persistent_instructions", "persistent_turn_budget"]) {
      if (Object.hasOwn(messages, key)) {
        delete messages[key];
        changed = true;
      }
    }
    if (changed) entry.model_messages = messages;
  }
  return true;
}

export interface EffortPolicyRewrite {
  from?: string;
  to?: ModelReasoningEffort;
  changed: boolean;
  skipped?: boolean;
}

/** Normalize the effort on a Responses request in both parsed options and raw wire shapes. */
export function normalizeResponsesReasoningEffortPolicy(parsed: {
  options: { reasoning?: string };
  _rawBody?: unknown;
}): EffortPolicyRewrite {
  const raw = isRec(parsed._rawBody) ? parsed._rawBody : undefined;
  const currentReasoning = raw && isRec(raw.reasoning) ? raw.reasoning : undefined;
  normalizeConfigurationUpdateEfforts(raw);
  if (currentReasoning?.enabled === false) return { changed: false, skipped: true };
  const rawEffort = typeof currentReasoning?.effort === "string" ? currentReasoning.effort : undefined;
  const from = typeof parsed.options.reasoning === "string" ? parsed.options.reasoning : rawEffort;
  const to = normalizeModelReasoningEffort(from);
  parsed.options.reasoning = to;
  if (raw) {
    if (isRec(raw.reasoning)) raw.reasoning.effort = to;
    else raw.reasoning = { effort: to };
  }
  return { from, to, changed: from !== to };
}

/** Normalize a Responses continuation/settings frame without injecting reasoning where it was absent. */
export function normalizeResponsesBodyReasoningPolicy(body: Rec): EffortPolicyRewrite {
  let rewrite: EffortPolicyRewrite = { changed: false };
  if (Object.hasOwn(body, "reasoning")) {
    if (!isRec(body.reasoning)) {
      body.reasoning = { effort: DEFAULT_MODEL_REASONING_EFFORT };
      rewrite = { to: DEFAULT_MODEL_REASONING_EFFORT, changed: true };
    } else if (body.reasoning.enabled !== false) {
      const reasoning = body.reasoning;
      const from = typeof reasoning.effort === "string" ? reasoning.effort : undefined;
      const to = normalizeModelReasoningEffort(from);
      reasoning.effort = to;
      rewrite = { from, to, changed: from !== to };
    }
  }
  normalizeConfigurationUpdateEfforts(body);
  return rewrite;
}

/** Normalize Native Chat `reasoning_effort`; omitted or unsupported values settle on high. */
export function normalizeChatReasoningEffortPolicy(chatBody: Rec): EffortPolicyRewrite {
  const from = typeof chatBody.reasoning_effort === "string" ? chatBody.reasoning_effort : undefined;
  const to = normalizeModelReasoningEffort(from);
  chatBody.reasoning_effort = to;
  return { from, to, changed: from !== to };
}

/**
 * Normalize Anthropic Messages effort. Adaptive/effort selects low or high. With thinking
 * explicitly disabled, leave it disabled and remove an incompatible effort field.
 */
export function normalizeAnthropicMessagesEffortPolicy(body: Rec): EffortPolicyRewrite {
  const thinking = isRec(body.thinking) ? body.thinking : undefined;
  const outputConfig = isRec(body.output_config) ? body.output_config : undefined;
  const from = typeof outputConfig?.effort === "string" ? outputConfig.effort : undefined;
  if (thinking?.type === "disabled") {
    if (outputConfig && Object.hasOwn(outputConfig, "effort")) {
      const { effort: _effort, ...rest } = outputConfig;
      if (Object.keys(rest).length > 0) body.output_config = rest;
      else delete body.output_config;
      return { from, changed: true, skipped: true };
    }
    return { from, changed: false, skipped: true };
  }
  const to = normalizeModelReasoningEffort(from);
  body.output_config = { ...(outputConfig ?? {}), effort: to };
  return { from, to, changed: from !== to };
}

/** Normalize every reasoning-effort carried by Responses `configuration_update` input items. */
export function normalizeConfigurationUpdateEfforts(body: unknown): boolean {
  if (!isRec(body) || !Array.isArray(body.input)) return false;
  let changed = false;
  for (const item of body.input) {
    if (!isRec(item) || item.type !== "configuration_update" || !isRec(item.reasoning)) continue;
    if (!Object.hasOwn(item.reasoning, "effort")) continue;
    const next = normalizeModelReasoningEffort(item.reasoning.effort);
    if (item.reasoning.effort !== next) {
      item.reasoning.effort = next;
      changed = true;
    }
  }
  return changed;
}
