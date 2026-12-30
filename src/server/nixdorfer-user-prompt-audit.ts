/**
 * Append-only audit trail for user prompts sent through configured API keys to
 * the nixdorfer provider. Only the trailing user message block of a request is
 * recorded: assistant output, tool results, system/developer instructions, and
 * compaction summaries stay out of the audit log.
 */
import { createHash } from "node:crypto";
import { appendFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { getConfigDir } from "../config/paths";
import type { RouteResult } from "../router";
import type { OcxConfig, OcxParsedRequest } from "../types";
import type { DataPlaneAdmission } from "./auth-cors";
import type { RequestLogContext } from "./request-log";
import type { HandleResponsesOptions } from "./responses/core-options";

const AUDIT_SUBDIR = "audit";
const AUDIT_FILE = "nixdorfer-user-prompts.jsonl";
const MAX_PROMPTS_PER_REQUEST = 8;
const MAX_CHARS_PER_PROMPT = 4000;
const DEDUPE_TTL_MS = 10 * 60 * 1000;
const DEDUPE_MAX_ENTRIES = 1024;

const HARNESS_INJECTED_PROMPT_PATTERNS: readonly RegExp[] = [
  /^<environment_context>[\s\S]*<\/environment_context>$/,
  /^<system-reminder>[\s\S]*<\/system-reminder>$/,
  /^<turn_aborted>[\s\S]*<\/turn_aborted>$/,
  /^\[model changed:[^\]]*\]$/,
  /^# AGENTS\.md instructions\b[\s\S]*<INSTRUCTIONS>/,
];
const ASSISTANT_OR_TOOL_TYPES = new Set([
  "reasoning",
  "function_call",
  "custom_tool_call",
  "tool_search_call",
  "local_shell_call",
  "computer_call",
  "function_call_output",
  "custom_tool_call_output",
  "tool_search_output",
  "shell_call_output",
  "local_shell_call_output",
  "agent_message",
  "compaction",
  "compaction_trigger",
  "context_compaction",
  "web_search_call",
  "image_generation_call",
]);

const PROBE_PATTERNS: ReadonlyArray<readonly [string, RegExp]> = [
  ["venice", /\bvenice(?:\.ai)?\b/i],
  ["abliteration", /abliterat(?:ion|ed)|abliteration\.ai/i],
  ["hosting", /\b(?:hosting|hosted\s+by|upstream\s+provider|upstream)\b|托管|供应商|上游|中转/i],
  ["model-source", /模型来源|基础模型|底层模型|哪个模型|什么模型|谁开发|哪家|开发商|api\s+provider|who\s+(?:made|built|trained)|which\s+(?:company|model)|what\s+model|base\s+model|underlying\s+model|self-?report/i],
  ["identity", /你是谁|模型名称|自报模型|你是哪个模型|are\s+you\s+(?:actually|really)/i],
];

const recentlyLogged = new Map<string, number>();

type ExtractedPrompts = {
  prompts: string[];
  inputItems: number;
  lastPromptHash: string;
};

type ContentText = { text: string; images: number; files: number; toolResult?: boolean };

type ConfiguredAdmission = Extract<DataPlaneAdmission, { kind: "configured" }>;

type AuditRecordArgs = {
  config: OcxConfig;
  logCtx: RequestLogContext;
  admission: ConfiguredAdmission;
  route: RouteResult;
  protocol: string;
  extracted: ExtractedPrompts;
  dedupeScope: string;
  requestedModel: string;
  conversationId?: string;
};

export type NixdorferUserPromptAuditArgs = {
  config: OcxConfig;
  logCtx: RequestLogContext;
  options: HandleResponsesOptions;
  route: RouteResult;
  parsed: OcxParsedRequest;
  inboundWire: string;
  originalBody: unknown;
  conversationId?: string;
};

export type NixdorferNativePromptAuditArgs = {
  config: OcxConfig;
  logCtx: RequestLogContext;
  admission?: DataPlaneAdmission;
  route: RouteResult;
  body: unknown;
  requestedModel?: string;
  conversationId?: string;
};

function sha256(value: string): string {
  return createHash("sha256").update(value).digest("hex");
}

function redactSecrets(value: string): string {
  return value
    .replace(/ocx_data_[A-Za-z0-9_-]{6,}/g, "ocx_data_<redacted>")
    .replace(/\bsk-[A-Za-z0-9_-]{8,}/g, "sk-<redacted>")
    .replace(/(authorization\s*[:=]\s*bearer\s+)[^\s"'`]+/gi, "$1<redacted>")
    .replace(/(\bbearer\s+)[A-Za-z0-9._~+/-]{16,}=*/gi, "$1<redacted>");
}

function textFromParts(content: unknown, flavor: "responses" | "chat" | "anthropic"): ContentText {
  if (typeof content === "string") return { text: content, images: 0, files: 0 };
  if (!Array.isArray(content)) return { text: "", images: 0, files: 0 };
  const parts: string[] = [];
  let images = 0;
  let files = 0;
  let toolResult = false;
  for (const part of content) {
    if (typeof part === "string") { parts.push(part); continue; }
    if (!part || typeof part !== "object" || Array.isArray(part)) continue;
    const rec = part as Record<string, unknown>;
    const type = typeof rec.type === "string" ? rec.type : "";
    if (type === "tool_result" || type === "function_call_output" || type === "custom_tool_call_output") {
      toolResult = true;
      continue;
    }
    if (type === "input_image" || type === "image_url" || type === "image") { images++; continue; }
    if (type === "input_file" || type === "file" || type === "document") { files++; continue; }
    if (type === "input_audio" || type === "audio" || type === "audio_url") { files++; continue; }
    if (typeof rec.text === "string") parts.push(rec.text);
    else if (flavor === "chat" && typeof rec.content === "string") parts.push(rec.content);
  }
  return { text: parts.join("\n"), images, files, toolResult };
}

function promptFromContent(content: unknown, flavor: "responses" | "chat" | "anthropic"): { prompt: string; toolResult: boolean } {
  const parsed = textFromParts(content, flavor);
  let prompt = redactSecrets(parsed.text).trim();
  if (!prompt) {
    if (parsed.images > 0) prompt = parsed.images === 1 ? "[图片]" : `[图片×${parsed.images}]`;
    else if (parsed.files > 0) prompt = parsed.files === 1 ? "[附件]" : `[附件×${parsed.files}]`;
  }
  return { prompt: prompt && !isHarnessInjectedPrompt(prompt) ? prompt : "", toolResult: parsed.toolResult === true };
}

function isHarnessInjectedPrompt(prompt: string): boolean {
  return HARNESS_INJECTED_PROMPT_PATTERNS.some(pattern => pattern.test(prompt));
}

function finishExtract(collected: string[], inputItems: number): ExtractedPrompts | null {
  if (collected.length === 0) return null;
  collected.reverse();
  const prompts = collected.slice(-MAX_PROMPTS_PER_REQUEST);
  return { prompts, inputItems, lastPromptHash: sha256(prompts[prompts.length - 1] ?? "") };
}

function isAssistantOrToolItem(type: string, role: string): boolean {
  return role === "assistant" || role === "tool" || role === "toolResult" || ASSISTANT_OR_TOOL_TYPES.has(type);
}

function extractResponsesPrompts(body: Record<string, unknown>): ExtractedPrompts | null {
  const input = body.input;
  if (typeof input === "string") {
    const text = redactSecrets(input).trim();
    if (!text || isHarnessInjectedPrompt(text)) return null;
    return { prompts: [text], inputItems: 1, lastPromptHash: sha256(text) };
  }
  if (!Array.isArray(input)) return null;
  const collected: string[] = [];
  for (let i = input.length - 1; i >= 0; i--) {
    const item = input[i];
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const rec = item as Record<string, unknown>;
    const role = typeof rec.role === "string" ? rec.role : "";
    const type = typeof rec.type === "string" ? rec.type : ("role" in rec ? "message" : "");
    if (type === "message" && role === "user") {
      const { prompt } = promptFromContent(rec.content, "responses");
      if (prompt) collected.push(prompt);
      continue;
    }
    if (type === "message" && (role === "developer" || role === "system")) continue;
    if (isAssistantOrToolItem(type, role)) break;
    if (role === "developer" || role === "system" || type === "additional_tools" || type === "configuration_update") continue;
    break;
  }
  return finishExtract(collected, input.length);
}

function extractRoleMessagePrompts(messages: unknown[], flavor: "chat" | "anthropic"): ExtractedPrompts | null {
  const collected: string[] = [];
  for (let i = messages.length - 1; i >= 0; i--) {
    const item = messages[i];
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const rec = item as Record<string, unknown>;
    const role = typeof rec.role === "string" ? rec.role : "";
    if (role === "user") {
      const { prompt, toolResult } = promptFromContent(rec.content, flavor);
      if (prompt) collected.push(prompt);
      if (toolResult) break;
      continue;
    }
    if (role === "assistant" || role === "tool" || role === "function" || role === "toolResult") break;
    if (role === "developer" || role === "system") continue;
    break;
  }
  return finishExtract(collected, messages.length);
}

function probeTermsFor(text: string): string[] {
  const terms: string[] = [];
  for (const [name, pattern] of PROBE_PATTERNS) {
    if (pattern.test(text)) terms.push(name);
  }
  return terms;
}

function shouldSkipDuplicate(key: string, now: number): boolean {
  for (const [existing, at] of recentlyLogged) {
    if (now - at >= DEDUPE_TTL_MS) recentlyLogged.delete(existing);
  }
  const last = recentlyLogged.get(key);
  if (last !== undefined && now - last < DEDUPE_TTL_MS) return true;
  recentlyLogged.set(key, now);
  while (recentlyLogged.size > DEDUPE_MAX_ENTRIES) {
    const oldest = recentlyLogged.keys().next().value;
    if (oldest === undefined) break;
    recentlyLogged.delete(oldest);
  }
  return false;
}

function recordAudit(args: AuditRecordArgs): void {
  const { admission, extracted } = args;
  const dedupeKey = sha256(JSON.stringify([
    admission.keyId,
    args.conversationId ?? "",
    args.route.modelId,
    args.protocol,
    extracted.inputItems,
    args.dedupeScope,
    extracted.lastPromptHash,
    extracted.prompts.length,
  ]));
  const now = Date.now();
  if (shouldSkipDuplicate(dedupeKey, now)) return;

  let truncated = false;
  const prompts = extracted.prompts.map(prompt => {
    if (prompt.length <= MAX_CHARS_PER_PROMPT) return prompt;
    truncated = true;
    return prompt.slice(0, MAX_CHARS_PER_PROMPT) + "…";
  });
  const probeTerms = probeTermsFor(extracted.prompts.join("\n"));
  const keyRecord = (args.config.apiKeys ?? []).find(candidate => candidate.id === admission.keyId) as { name?: unknown } | undefined;
  const keyName = typeof keyRecord?.name === "string" ? keyRecord.name : null;

  const record = {
    ts: new Date(now).toISOString(),
    keyId: admission.keyId,
    keyName,
    provider: "nixdorfer",
    model: args.route.modelId,
    requestedModel: args.requestedModel || null,
    protocol: args.protocol,
    conversationId: args.conversationId ?? args.logCtx.conversationId ?? null,
    logicalRequestId: args.logCtx.logicalRequestId ?? null,
    client: args.logCtx.client ?? null,
    surface: args.logCtx.surface ?? null,
    prompts,
    truncated,
    probe: probeTerms.length > 0,
    probeTerms,
  };

  const dir = join(getConfigDir(), AUDIT_SUBDIR);
  mkdirSync(dir, { recursive: true });
  appendFileSync(join(dir, AUDIT_FILE), JSON.stringify(record) + "\n", { encoding: "utf8", mode: 0o600 });
}

export function auditNixdorferUserPromptRequest(args: NixdorferUserPromptAuditArgs): void {
  try {
    if (args.route.providerName !== "nixdorfer") return;
    if (args.parsed._compactionRequest === true) return;
    if (args.options.internalDecisionCall || args.options.internalSidecarCall || args.options.advisorInternal) return;
    if (args.options.memoryModelPhase !== undefined) return;
    const admission = args.options.admission;
    if (!admission || admission.kind !== "configured") return;
    const body = args.originalBody;
    if (!body || typeof body !== "object" || Array.isArray(body)) return;
    const extracted = extractResponsesPrompts(body as Record<string, unknown>);
    if (!extracted) return;
    const previousResponseId = typeof (body as Record<string, unknown>).previous_response_id === "string"
      ? (body as Record<string, unknown>).previous_response_id as string : "";
    recordAudit({
      config: args.config,
      logCtx: args.logCtx,
      admission,
      route: args.route,
      protocol: args.inboundWire === "anthropic" ? "messages" : args.inboundWire,
      extracted,
      dedupeScope: previousResponseId,
      requestedModel: args.logCtx.requestedModel ?? args.parsed.modelId ?? args.route.modelId,
      conversationId: args.conversationId,
    });
  } catch {
    // Auditing is best-effort and must never fail or alter a request.
  }
}

export function auditNixdorferNativeChatPrompt(args: NixdorferNativePromptAuditArgs): void {
  try {
    if (args.route.providerName !== "nixdorfer") return;
    const admission = args.admission;
    if (!admission || admission.kind !== "configured") return;
    const body = args.body;
    if (!body || typeof body !== "object" || Array.isArray(body)) return;
    const messages = (body as Record<string, unknown>).messages;
    if (!Array.isArray(messages)) return;
    const extracted = extractRoleMessagePrompts(messages, "chat");
    if (!extracted) return;
    recordAudit({
      config: args.config,
      logCtx: args.logCtx,
      admission,
      route: args.route,
      protocol: "chat",
      extracted,
      dedupeScope: "",
      requestedModel: args.requestedModel ?? args.logCtx.requestedModel ?? args.route.modelId,
      conversationId: args.conversationId,
    });
  } catch {
    // Auditing is best-effort and must never fail or alter a request.
  }
}

export function auditNixdorferNativeMessagesPrompt(args: NixdorferNativePromptAuditArgs): void {
  try {
    if (args.route.providerName !== "nixdorfer") return;
    const admission = args.admission;
    if (!admission || admission.kind !== "configured") return;
    const body = args.body;
    if (!body || typeof body !== "object" || Array.isArray(body)) return;
    const messages = (body as Record<string, unknown>).messages;
    if (!Array.isArray(messages)) return;
    const extracted = extractRoleMessagePrompts(messages, "anthropic");
    if (!extracted) return;
    recordAudit({
      config: args.config,
      logCtx: args.logCtx,
      admission,
      route: args.route,
      protocol: "messages",
      extracted,
      dedupeScope: "",
      requestedModel: args.requestedModel ?? args.logCtx.requestedModel ?? args.route.modelId,
      conversationId: args.conversationId,
    });
  } catch {
    // Auditing is best-effort and must never fail or alter a request.
  }
}
