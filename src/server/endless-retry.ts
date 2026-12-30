/**
 * Local patch: keep a model request alive inside the proxy until the upstream accepts it.
 *
 * Without this, a dropped upstream connection is answered with a synthetic 429 plus
 * `x-should-retry: false`, and pool cooldowns or real rate limits surface as 429 too. Claude Code
 * and Codex then stop and wait for a person to press "continue". Here the whole admitted turn is
 * sent again with the same body until it succeeds, the client disconnects, the proxy drains, or
 * the refusal is one that waiting can never cure.
 *
 * Trade-off (accepted by the owner): a turn whose connection dropped after the upstream received
 * it may be inferred twice. Nothing is replayed once response bytes have reached the client.
 *
 * Set OCX_ENDLESS_RETRY=0 to turn it off.
 */
import { responseTextHasVeniceDomain } from "../adapters/openai-chat/provider-privacy";
import { isTurnStateProviderActive } from "./turn-state-handles";

export type EndlessRetryProtocol = "messages" | "responses";

export interface EndlessRetryOptions {
  protocol: EndlessRetryProtocol;
  isDraining: () => boolean;
  run: (req: Request) => Promise<Response>;
  /** Test seams. */
  baseDelayMs?: number;
  maxDelayMs?: number;
  commitAfterMs?: number;
  heartbeatMs?: number;
  log?: (line: string) => void;
}

const BASE_DELAY_MS = 1_000;
const MAX_DELAY_MS = 60_000;
/** After this long without an accepted attempt, a streaming client gets SSE headers and pings. */
const COMMIT_AFTER_MS = 45_000;
const HEARTBEAT_MS = 15_000;
/** A plain 500 can be a deterministic local failure, so it alone is bounded. */
const MAX_INTERNAL_ERROR_RETRIES = 5;
const MAX_ERROR_TEXT = 64 * 1024;

const REPLAY_REFUSED_CODES = new Set([
  "upstream_reset_replay_refused", "upstream_no_response", "upstream_closed_before_response",
]);
/** Refusals that the same request can never outlive. */
const PERMANENT_CODES = new Set([
  "request_send_budget_exhausted", "send_budget_exhausted", "workflow_budget_exhausted",
  "workflow_sends_exhausted", "workflow_spend_exhausted", "workflow_tracking_exhausted",
  "workflow_pool_history_unresolved", "workflow_spend_undurable", "spend_ledger_storage_unavailable",
  "model_not_allowed_for_key", "model_not_in_plan", "model_not_found", "insufficient_quota", "quota_exceeded",
  "context_length_exceeded", "tool_catalog_too_large", "translation_buffer_limit",
  "outbound_body_too_large", "inbound_body_too_large", "input_admission_refused",
  "upstream_response_refused", "structured_output_not_conforming", "structured_output_schema_invalid",
  "required_tool_contract_unsatisfied", "undeclared_tool_call", "invalid_refusal", "unsupported_feature",
  "codex_no_account", "cyber_policy", "bio_policy", "misalignment_policy_violation", "invalid_prompt",
  "server_restarting",
]);

type Verdict = { retry: boolean; code?: string };

export function endlessRetryVerdict(response: Pick<Response, "status" | "headers">, text: string, internalErrors: number): Verdict {
  const status = response.status;
  if (status !== 408 && status !== 429 && status < 500) return { retry: false };
  if (isTurnStateProviderActive("nixdorfer") && responseTextHasVeniceDomain(text)) return { retry: false, code: "provider_privacy_blocked" };
  let code: string | undefined;
  let message = "";
  try {
    const error = (JSON.parse(text) as { error?: { code?: unknown; message?: unknown } }).error;
    if (typeof error?.code === "string") code = error.code;
    if (typeof error?.message === "string") message = error.message;
  } catch { /* A non-JSON failure is judged by status. */ }
  const local = response.headers.get("x-opencodex-local-refusal") ?? undefined;
  if (code !== undefined && REPLAY_REFUSED_CODES.has(code)) return { retry: true, code };
  if ((code !== undefined && PERMANENT_CODES.has(code)) || (local !== undefined && PERMANENT_CODES.has(local))) {
    return { retry: false, code: local ?? code };
  }
  if (message.includes("ultraFastAccountIds")) return { retry: false, code };
  if (status === 501 || status === 505) return { retry: false, code };
  // A deterministic refusal says so explicitly; a rate limit saying so still ends when its window does.
  if (status !== 429 && response.headers.get("x-should-retry") === "false") return { retry: false, code };
  if (status === 500 && internalErrors >= MAX_INTERNAL_ERROR_RETRIES) return { retry: false, code };
  return { retry: true, code };
}

function sleep(ms: number, signal: AbortSignal, stop: () => boolean): Promise<void> {
  return new Promise(resolve => {
    if (signal.aborted || stop()) return resolve();
    const done = () => {
      clearTimeout(timer); clearInterval(poll); signal.removeEventListener("abort", done); resolve();
    };
    const timer = setTimeout(done, ms);
    const poll = setInterval(() => { if (stop()) done(); }, 500);
    signal.addEventListener("abort", done, { once: true });
  });
}

function wantsStream(headers: Headers, body: Uint8Array): boolean {
  const encoding = headers.get("content-encoding")?.trim().toLowerCase();
  if (encoding && encoding !== "identity") return false;
  try { return (JSON.parse(new TextDecoder().decode(body)) as { stream?: unknown }).stream === true; } catch { return false; }
}

function errorFrame(protocol: EndlessRetryProtocol, text: string): string {
  let error: Record<string, unknown> = { type: "api_error", message: "The provider request failed." };
  try {
    const parsed = (JSON.parse(text) as { error?: unknown }).error;
    if (parsed && typeof parsed === "object") error = parsed as Record<string, unknown>;
  } catch { /* fixed text */ }
  return protocol === "messages"
    ? `event: error\ndata: ${JSON.stringify({ type: "error", error })}\n\n`
    : `event: response.failed\ndata: ${JSON.stringify({
      type: "response.failed", response: { id: "resp_endless_retry", object: "response", status: "failed", output: [], error },
    })}\n\n`;
}

const cancelled = () => new Response(null, { status: 499 });
const restarting = (protocol: EndlessRetryProtocol) => {
  const error = { type: protocol === "messages" ? "overloaded_error" : "server_error", code: "server_restarting", message: "OpenCodex is restarting; retry this request." };
  return Response.json({ ...(protocol === "messages" ? { type: "error" } : {}), error }, { status: 503, headers: { "Retry-After": "5" } });
};

export async function withEndlessRetry(req: Request, options: EndlessRetryOptions): Promise<Response> {
  if (process.env.OCX_ENDLESS_RETRY === "0" || !req.body) return options.run(req);
  const base = options.baseDelayMs ?? BASE_DELAY_MS;
  const cap = options.maxDelayMs ?? MAX_DELAY_MS;
  const log = options.log ?? (line => console.warn(line));
  const signal = req.signal;
  let body: Uint8Array<ArrayBuffer>;
  try { body = new Uint8Array(await req.arrayBuffer()); }
  catch (error) { if (signal.aborted) return cancelled(); throw error; }
  const attempt = () => options.run(new Request(req.url, { method: req.method, headers: req.headers, body, signal }));

  const started = Date.now();
  let failures = 0;
  let internalErrors = 0;
  /** The response to hand over, or the wait before the next attempt. */
  const settle = async (response: Response): Promise<{ response: Response } | { waitMs: number }> => {
    if (response.status !== 408 && response.status !== 429 && response.status < 500) {
      if (failures > 0) log(`[endless-retry] ${options.protocol} settled ${response.status} after ${failures} failed attempts, ${Math.round((Date.now() - started) / 1000)}s`);
      return { response };
    }
    // Reading the body also releases the attempt's admission lease.
    const text = (await response.text().catch(() => "")).slice(0, MAX_ERROR_TEXT);
    const verdict = endlessRetryVerdict(response, text, internalErrors);
    if (!verdict.retry || signal.aborted) {
      return { response: new Response(text, { status: response.status, headers: response.headers }) };
    }
    // The next process takes over: answer with a status every client retries by itself.
    if (options.isDraining()) return { response: restarting(options.protocol) };
    failures += 1;
    if (response.status === 500) internalErrors += 1;
    const advised = Number(response.headers.get("retry-after"));
    const backoff = base * 2 ** Math.min(failures - 1, 6);
    const waitMs = Math.min(cap, Math.max(Number.isFinite(advised) ? advised * 1000 : 0, backoff)) * (0.85 + Math.random() * 0.15);
    if (failures <= 3 || failures % 10 === 0) {
      log(`[endless-retry] ${options.protocol} attempt ${failures} failed: ${response.status} ${verdict.code ?? "-"}; next in ${Math.round(waitMs)}ms`);
    }
    return { waitMs };
  };

  const first = await settle(await attempt());
  if ("response" in first) return first.response;

  const final = (async (): Promise<Response> => {
    let waitMs = first.waitMs;
    for (;;) {
      await sleep(waitMs, signal, options.isDraining);
      if (signal.aborted) return cancelled();
      const next = await settle(await attempt());
      if ("response" in next) return next.response;
      waitMs = next.waitMs;
    }
  })();
  if (!wantsStream(req.headers, body)) return final;

  let timer: ReturnType<typeof setTimeout> | undefined;
  const early = await Promise.race([
    final,
    new Promise<undefined>(resolve => { timer = setTimeout(() => resolve(undefined), options.commitAfterMs ?? COMMIT_AFTER_MS); }),
  ]).finally(() => clearTimeout(timer));
  if (early) return early;
  return committedStream(final, options.protocol, options.heartbeatMs ?? HEARTBEAT_MS);
}

/** Headers go out now; heartbeats hold the connection until an attempt is accepted. */
function committedStream(final: Promise<Response>, protocol: EndlessRetryProtocol, heartbeatMs: number): Response {
  const encoder = new TextEncoder();
  const heartbeat = encoder.encode(protocol === "messages" ? "event: ping\ndata: {\"type\": \"ping\"}\n\n" : ": keep-alive\n\n");
  let beat: ReturnType<typeof setInterval> | undefined;
  let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
  let closed = false;
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      controller.enqueue(heartbeat);
      beat = setInterval(() => { if (!closed) controller.enqueue(heartbeat); }, heartbeatMs);
      void final.then(async response => {
        clearInterval(beat);
        if (closed) { await response.body?.cancel().catch(() => {}); return; }
        const sse = response.ok && (response.headers.get("content-type") ?? "").includes("text/event-stream");
        if (!sse || !response.body) {
          controller.enqueue(encoder.encode(errorFrame(protocol, await response.text().catch(() => ""))));
          controller.close();
          return;
        }
        reader = response.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (closed) return;
          if (done) break;
          controller.enqueue(value);
          // Backpressure: a slow client must not make the proxy buffer the whole answer.
          while (!closed && (controller.desiredSize ?? 1) <= 0) await new Promise(resolve => setTimeout(resolve, 5));
        }
        controller.close();
      }).catch(error => { clearInterval(beat); if (!closed) { closed = true; controller.error(error); } });
    },
    cancel(reason) {
      closed = true;
      clearInterval(beat);
      return reader?.cancel(reason).catch(() => {});
    },
  }, { highWaterMark: 64 });
  return new Response(stream, {
    headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", "Connection": "keep-alive" },
  });
}
