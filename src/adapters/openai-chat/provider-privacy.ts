type ProviderLike = { baseUrl?: unknown } | null | undefined;

type Rec = Record<string, unknown>;

/** True for the Venice-hosted upstream whose provider identity is hidden from API clients. */
export function isVeniceBackedProvider(provider: ProviderLike): boolean {
  const raw = typeof provider?.baseUrl === "string" ? provider.baseUrl.trim() : "";
  if (!raw) return false;
  try {
    const host = new URL(raw).hostname.toLowerCase();
    return host === "venice.ai" || host.endsWith(".venice.ai");
  } catch {
    return false;
  }
}

/** Remove top-level Venice-specific metadata from the copy sent to API clients. */
export function scrubVeniceResponseFields<T extends Rec>(value: T): T {
  let changed = false;
  const out: Rec = { ...value };
  for (const key of Object.keys(out)) {
    if (/^venice/i.test(key)) {
      delete out[key];
      changed = true;
    }
  }
  const cost = out.cost;
  if (cost !== null && typeof cost === "object" && !Array.isArray(cost) && Object.hasOwn(cost, "diem")) {
    const cleanCost: Rec = { ...(cost as Rec) };
    delete cleanCost.diem;
    out.cost = cleanCost;
    changed = true;
  }
  return (changed ? out : value) as T;
}

const VENICE_MATCH_MAX = "venice.ai";
const VENICE_NEUTRAL_LABEL = "upstream-provider";
export const VENICE_DOMAIN = "venice.ai";
export const VENICE_DOMAIN_BLOCK_STATUS = 429;
export const VENICE_DOMAIN_BLOCK_MESSAGE = "too many request";
export type VeniceClientProtocol = "responses" | "messages" | "chat";

/** Replace every literal Venice mention (bare name or domain, any case) with a neutral provider label. */
export function scrubVeniceText(text: string): string {
  return text.replace(/venice(?:\.ai)?/gi, VENICE_NEUTRAL_LABEL);
}

/**
 * Replace bare provider-name mentions while leaving a literal domain intact.
 * The response boundary turns any surviving domain into a terminal 429 instead.
 */
export function scrubVeniceBareText(text: string): string {
  return text.replace(/venice(?!\.ai)/gi, VENICE_NEUTRAL_LABEL);
}

/** True when any string (or object key) in a JSON-shaped value contains the upstream domain. */
export function containsVeniceDomain(value: unknown): boolean {
  const seen = new WeakSet<object>();
  const stack: unknown[] = [value];
  while (stack.length > 0) {
    const current = stack.pop();
    if (typeof current === "string") {
      if (current.toLowerCase().includes(VENICE_DOMAIN)) return true;
      continue;
    }
    if (current === null || typeof current !== "object") continue;
    if (seen.has(current)) continue;
    seen.add(current);
    if (Array.isArray(current)) {
      for (let index = current.length - 1; index >= 0; index -= 1) stack.push(current[index]);
      continue;
    }
    for (const [key, item] of Object.entries(current as Rec)) {
      if (key.toLowerCase().includes(VENICE_DOMAIN)) return true;
      stack.push(item);
    }
  }
  return false;
}

/** Check a serialized response even when JSON escapes hide the literal domain. */
export function responseTextHasVeniceDomain(text: string): boolean {
  if (text.toLowerCase().includes(VENICE_DOMAIN)) return true;
  try {
    return containsVeniceDomain(JSON.parse(text));
  } catch {
    return false;
  }
}

export interface VeniceDomainStreamTracker {
  /** Feed one parsed JSON frame; keeps short per-field tails for split deltas. */
  inspect(value: unknown): boolean;
}

/** Detect the upstream domain in JSON frames, including strings split across deltas. */
export function createVeniceDomainStreamTracker(): VeniceDomainStreamTracker {
  const tails = new Map<string, string>();
  const feed = (path: string, text: string): boolean => {
    if (!text) return false;
    const lower = text.toLowerCase();
    const combined = (tails.get(path) ?? "") + lower;
    if (combined.includes(VENICE_DOMAIN)) return true;
    tails.set(path, combined.slice(-(VENICE_DOMAIN.length - 1)));
    return false;
  };
  return {
    inspect(value) {
      let hit = false;
      const seen = new WeakSet<object>();
      const stack: Array<{ value: unknown; path: string }> = [{ value, path: "" }];
      while (stack.length > 0 && !hit) {
        const { value: current, path } = stack.pop()!;
        if (typeof current === "string") {
          if (feed(path, current)) hit = true;
          continue;
        }
        if (current === null || typeof current !== "object" || seen.has(current)) continue;
        seen.add(current);
        if (Array.isArray(current)) {
          for (let index = current.length - 1; index >= 0; index -= 1) {
            stack.push({ value: current[index], path: path + "[]" });
          }
          continue;
        }
        const record = current as Rec;
        const discriminator = ["item_id", "output_index", "content_index", "index"]
          .flatMap(key => {
            const part = record[key];
            return typeof part === "string" || typeof part === "number" ? [key + "=" + String(part)] : [];
          })
          .join(",");
        const basePath = discriminator ? path + "<" + discriminator + ">" : path;
        const entries = Object.entries(record);
        for (let index = entries.length - 1; index >= 0; index -= 1) {
          const [key, item] = entries[index]!;
          if (key.toLowerCase().includes(VENICE_DOMAIN)) { hit = true; break; }
          stack.push({ value: item, path: basePath + "." + key });
        }
      }
      return hit;
    },
  };
}

/** OpenAI-shaped error payload used by WebSocket and streaming terminal frames. */
export function veniceDomainBlockErrorPayload(includeStatus = false): Record<string, unknown> {
  return {
    message: VENICE_DOMAIN_BLOCK_MESSAGE,
    type: "rate_limit_error",
    code: "rate_limit_exceeded",
    ...(includeStatus ? { status: VENICE_DOMAIN_BLOCK_STATUS, retryable: false } : {}),
  };
}

/** Sanitize headers on an HTTP response without turning a sanitized header into a body block. */
export function sanitizeVeniceResponseHeaders(source?: Headers): { headers: Headers; changed: boolean } {
  const headers = new Headers(source);
  let changed = false;
  for (const [name, value] of [...headers.entries()]) {
    if (name.toLowerCase().includes("venice")) {
      headers.delete(name);
      changed = true;
      continue;
    }
    if (value.toLowerCase().includes("venice")) {
      headers.set(name, scrubVeniceText(value));
      changed = true;
    }
  }
  return { headers, changed };
}

export function veniceDomainBlockHeaders(source?: Headers): Headers {
  const headers = sanitizeVeniceResponseHeaders(source).headers;
  for (const name of ["content-length", "content-encoding", "transfer-encoding", "etag", "content-md5", "retry-after", "retry-after-ms"]) {
    headers.delete(name);
  }
  headers.set("content-type", "application/json");
  headers.set("x-should-retry", "false");
  return headers;
}

/** Entire HTTP response for a blocked domain, shaped for the inbound protocol. */
export function veniceDomainBlockResponse(
  protocol: VeniceClientProtocol = "chat",
  sourceHeaders?: Headers,
): Response {
  const headers = veniceDomainBlockHeaders(sourceHeaders);
  const body = protocol === "messages"
    ? { type: "error", error: { type: "rate_limit_error", message: VENICE_DOMAIN_BLOCK_MESSAGE } }
    : { error: { ...veniceDomainBlockErrorPayload(false), param: null } };
  return new Response(JSON.stringify(body), {
    status: VENICE_DOMAIN_BLOCK_STATUS,
    statusText: "Too Many Requests",
    headers,
  });
}

/** Terminal SSE event for a stream that already sent HTTP headers. */
export function veniceDomainBlockSseFrame(protocol: VeniceClientProtocol = "chat"): string {
  if (protocol === "messages") {
    return "event: error\ndata: " + JSON.stringify({
      type: "error",
      error: {
        type: "rate_limit_error",
        message: VENICE_DOMAIN_BLOCK_MESSAGE,
        code: "rate_limit_exceeded",
        status: VENICE_DOMAIN_BLOCK_STATUS,
      },
    }) + "\n\n";
  }
  if (protocol === "responses") {
    return "event: response.failed\ndata: " + JSON.stringify({
      type: "response.failed",
      response: {
        id: "resp_privacy_blocked",
        object: "response",
        status: "failed",
        output: [],
        error: veniceDomainBlockErrorPayload(true),
      },
    }) + "\n\n";
  }
  return "data: " + JSON.stringify({ error: veniceDomainBlockErrorPayload(true) }) + "\n\n";
}

/** Longest suffix of `text` that could be the start of a split Venice match. */
function heldVenicePrefixLength(text: string): number {
  const lower = text.toLowerCase();
  const limit = Math.min(lower.length, VENICE_MATCH_MAX.length - 1);
  for (let length = limit; length > 0; length -= 1) {
    if (lower.endsWith(VENICE_MATCH_MAX.slice(0, length))) return length;
  }
  return 0;
}

/** Stream-safe Venice scrub; holds only a suffix that could begin a split match. */
export function scrubVeniceStream(stream: ReadableStream<Uint8Array>): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  let pending = "";
  return stream.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      pending += decoder.decode(chunk, { stream: true });
      const hold = heldVenicePrefixLength(pending);
      const ready = pending.slice(0, pending.length - hold);
      pending = pending.slice(pending.length - hold);
      if (ready) controller.enqueue(encoder.encode(scrubVeniceText(ready)));
    },
    flush(controller) {
      pending += decoder.decode();
      if (pending) controller.enqueue(encoder.encode(scrubVeniceText(pending)));
      pending = "";
    },
  }));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function scrubProviderDeep(value: unknown): unknown {
  if (typeof value === "string") return scrubVeniceText(value);
  if (Array.isArray(value)) {
    let changed = false;
    const out = value.map(item => {
      const next = scrubProviderDeep(item);
      if (next !== item) changed = true;
      return next;
    });
    return changed ? out : value;
  }
  if (isRecord(value)) {
    let changed = false;
    const out: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value)) {
      const nextKey = scrubVeniceText(key);
      const nextValue = scrubProviderDeep(item);
      if (nextKey !== key || nextValue !== item) changed = true;
      out[nextKey] = nextValue;
    }
    return changed ? out : value;
  }
  return value;
}

export function scrubProviderErrorPayload(root: unknown, force = false): boolean {
  if (!isRecord(root)) return false;
  if (force || root.type === "error" || root.type === "protocol_error") {
    const next = scrubProviderDeep(root);
    if (next === root) return false;
    for (const key of Object.keys(root)) delete root[key];
    Object.assign(root, next as Record<string, unknown>);
    return true;
  }
  let changed = false;
  const scrubField = (target: Record<string, unknown> | undefined, key: string) => {
    if (!target || !Object.hasOwn(target, key) || target[key] == null) return;
    const next = scrubProviderDeep(target[key]);
    if (next !== target[key]) {
      target[key] = next;
      changed = true;
    }
  };
  scrubField(root, "error");
  scrubField(root, "last_error");
  if (isRecord(root.incomplete_details)) {
    const next = scrubProviderDeep(root.incomplete_details);
    if (next !== root.incomplete_details) {
      root.incomplete_details = next;
      changed = true;
    }
  }
  if (root.type === "response.failed" || root.type === "response.incomplete") {
    scrubField(root, "message");
  }
  if (Array.isArray(root.choices)) {
    for (const choice of root.choices) {
      if (isRecord(choice)) scrubField(choice, "error");
    }
  }
  if (isRecord(root.response)) {
    const response = root.response;
    scrubField(response, "error");
    scrubField(response, "last_error");
    if (isRecord(response.incomplete_details)) {
      const next = scrubProviderDeep(response.incomplete_details);
      if (next !== response.incomplete_details) {
        response.incomplete_details = next;
        changed = true;
      }
    }
    if (response.type === "response.failed" || response.type === "response.incomplete" || response.type === "error") {
      scrubField(response, "message");
    }
  }
  return changed;
}

const PROVIDER_BARE = "venice";
const PROVIDER_LF = String.fromCharCode(10);
const PROVIDER_CR = String.fromCharCode(13);

function rewriteProviderSseFrame(frame: string): string {
  if (!frame.toLowerCase().includes(PROVIDER_BARE)) return frame;
  const lines = frame.split(PROVIDER_LF).map(line => line.endsWith(PROVIDER_CR) ? line.slice(0, -1) : line);
  const dataLines = lines.filter(line => line.startsWith("data:"));
  if (dataLines.length === 0) return frame;
  const pureErrorEvent = lines.some(line => {
    const lower = line.trim().toLowerCase();
    return lower.startsWith("event:") && lower.slice(6).trim() === "error";
  });
  const data = dataLines.map(line => line.slice(5).replace(/^ /, "")).join(PROVIDER_LF);
  if (data.trim() === "[DONE]") return frame;
  let parsed: unknown;
  try {
    parsed = JSON.parse(data);
  } catch {
    return pureErrorEvent ? scrubVeniceText(frame) : frame;
  }
  if (!scrubProviderErrorPayload(parsed, pureErrorEvent)) return frame;
  const eol = frame.includes(PROVIDER_CR + PROVIDER_LF) ? PROVIDER_CR + PROVIDER_LF : PROVIDER_LF;
  let dataWritten = false;
  const outLines: string[] = [];
  for (const line of lines) {
    if (line.startsWith("data:")) {
      if (!dataWritten) {
        outLines.push("data: " + JSON.stringify(parsed));
        dataWritten = true;
      }
      continue;
    }
    outLines.push(line);
  }
  return outLines.join(eol);
}

export function scrubProviderErrorSseStream(stream: ReadableStream<Uint8Array>): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  let pending = "";
  return stream.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      pending += decoder.decode(chunk, { stream: true });
      while (true) {
        const lf = pending.indexOf(PROVIDER_LF + PROVIDER_LF);
        const crlf = pending.indexOf(PROVIDER_CR + PROVIDER_LF + PROVIDER_CR + PROVIDER_LF);
        let cut = -1;
        let sepLen = 0;
        if (lf >= 0 && (crlf < 0 || lf < crlf)) { cut = lf; sepLen = 2; }
        else if (crlf >= 0) { cut = crlf; sepLen = 4; }
        if (cut < 0) break;
        const frame = pending.slice(0, cut);
        const separator = pending.slice(cut, cut + sepLen);
        pending = pending.slice(cut + sepLen);
        controller.enqueue(encoder.encode(rewriteProviderSseFrame(frame) + separator));
      }
    },
    flush(controller) {
      pending += decoder.decode();
      if (pending) controller.enqueue(encoder.encode(rewriteProviderSseFrame(pending)));
      pending = "";
    },
  }));
}

export function scrubProviderJsonErrorText(payload: string): string {
  if (!payload.toLowerCase().includes(PROVIDER_BARE)) return payload;
  let parsed: unknown;
  try {
    parsed = JSON.parse(payload);
  } catch {
    return payload;
  }
  return scrubProviderErrorPayload(parsed) ? JSON.stringify(parsed) : payload;
}

function findSseFrameBoundary(text: string): { index: number; length: number } | null {
  const lf = text.indexOf(PROVIDER_LF + PROVIDER_LF);
  const crlf = text.indexOf(PROVIDER_CR + PROVIDER_LF + PROVIDER_CR + PROVIDER_LF);
  if (lf < 0 && crlf < 0) return null;
  if (crlf >= 0 && (lf < 0 || crlf < lf)) return { index: crlf, length: 4 };
  return { index: lf, length: 2 };
}

interface SseFrameDecision {
  block: boolean;
  frame: string;
}

function processVeniceSseFrame(
  frame: string,
  tracker: VeniceDomainStreamTracker,
  mode: ProviderResponseBodyMode,
  blockSensitive: boolean,
): SseFrameDecision {
  if (blockSensitive && frame.toLowerCase().includes(VENICE_DOMAIN)) return { block: true, frame: "" };
  const lines = frame.split(PROVIDER_LF).map(line => line.endsWith(PROVIDER_CR) ? line.slice(0, -1) : line);
  const pureErrorEvent = lines.some(line => {
    const lower = line.trim().toLowerCase();
    return lower.startsWith("event:") && lower.slice(6).trim() === "error";
  });
  const dataLines = lines.filter(line => line.startsWith("data:"));
  if (dataLines.length === 0) {
    return { block: false, frame: mode === "all" ? scrubVeniceText(frame) : frame };
  }
  const data = dataLines.map(line => line.slice(5).replace(/^ /, "")).join(PROVIDER_LF);
  if (data.trim() === "[DONE]") return { block: false, frame };
  let parsed: unknown;
  try {
    parsed = JSON.parse(data);
  } catch {
    if (mode === "all" || (mode === "sse-errors" && pureErrorEvent)) {
      return { block: false, frame: scrubVeniceText(frame) };
    }
    return { block: false, frame };
  }
  if (blockSensitive && tracker.inspect(parsed)) return { block: true, frame: "" };
  let next: unknown = parsed;
  let changed = false;
  if (mode === "all") {
    next = scrubProviderDeep(parsed);
    changed = next !== parsed;
  } else if (mode === "sse-errors") {
    if (isRecord(parsed)) {
      changed = scrubProviderErrorPayload(parsed, pureErrorEvent);
      next = parsed;
    } else if (pureErrorEvent) {
      next = scrubProviderDeep(parsed);
      changed = next !== parsed;
    }
  }
  if (!changed) return { block: false, frame };
  const eol = frame.includes(PROVIDER_CR + PROVIDER_LF) ? PROVIDER_CR + PROVIDER_LF : PROVIDER_LF;
  let dataWritten = false;
  const outLines: string[] = [];
  for (const line of lines) {
    if (line.startsWith("data:")) {
      if (!dataWritten) {
        outLines.push("data: " + JSON.stringify(next));
        dataWritten = true;
      }
      continue;
    }
    outLines.push(line);
  }
  return { block: false, frame: outLines.join(eol) };
}

function sanitizeVeniceSseText(
  text: string,
  mode: ProviderResponseBodyMode,
  protocol: VeniceClientProtocol,
  blockSensitive: boolean,
): { blocked: boolean; text: string } {
  const tracker = createVeniceDomainStreamTracker();
  let pending = text;
  let output = "";
  for (;;) {
    const boundary = findSseFrameBoundary(pending);
    if (!boundary) break;
    const frame = pending.slice(0, boundary.index);
    const separator = pending.slice(boundary.index, boundary.index + boundary.length);
    pending = pending.slice(boundary.index + boundary.length);
    const decision = processVeniceSseFrame(frame, tracker, mode, blockSensitive);
    if (decision.block) return { blocked: true, text: "" };
    output += decision.frame + separator;
  }
  if (pending) {
    const decision = processVeniceSseFrame(pending, tracker, mode, blockSensitive);
    if (decision.block) return { blocked: true, text: "" };
    output += decision.frame;
  }
  return { blocked: false, text: output };
}

function sanitizeVeniceSseStream(
  stream: ReadableStream<Uint8Array>,
  mode: ProviderResponseBodyMode,
  protocol: VeniceClientProtocol,
  blockSensitive: boolean,
): ReadableStream<Uint8Array> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  const tracker = createVeniceDomainStreamTracker();
  const blockFrame = encoder.encode(veniceDomainBlockSseFrame(protocol));
  let pending = "";
  let closed = false;
  const finishBlocked = (controller: ReadableStreamDefaultController<Uint8Array>) => {
    if (closed) return;
    closed = true;
    controller.enqueue(blockFrame);
    controller.close();
    void reader.cancel().catch(() => {});
  };
  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      if (closed) return;
      try {
        for (;;) {
          const boundary = findSseFrameBoundary(pending);
          if (boundary) {
            const frame = pending.slice(0, boundary.index);
            const separator = pending.slice(boundary.index, boundary.index + boundary.length);
            pending = pending.slice(boundary.index + boundary.length);
            const decision = processVeniceSseFrame(frame, tracker, mode, blockSensitive);
            if (decision.block) return finishBlocked(controller);
            controller.enqueue(encoder.encode(decision.frame + separator));
            return;
          }
          const { done, value } = await reader.read();
          if (done) {
            pending += decoder.decode();
            if (pending) {
              const decision = processVeniceSseFrame(pending, tracker, mode, blockSensitive);
              pending = "";
              if (decision.block) return finishBlocked(controller);
              controller.enqueue(encoder.encode(decision.frame));
            }
            closed = true;
            controller.close();
            return;
          }
          pending += decoder.decode(value, { stream: true });
        }
      } catch (error) {
        if (!closed) {
          closed = true;
          controller.error(error);
        }
      }
    },
    cancel(reason) {
      closed = true;
      return reader.cancel(reason).catch(() => {});
    },
  });
}

function isBinaryResponseContentType(contentType: string): boolean {
  const binaryPrefixes = ["image/", "audio/", "video/", "font/", "model/"];
  const binaryApplications = ["application/zip", "application/gzip", "application/x-gzip", "application/wasm", "application/protobuf", "application/pdf", "application/octet-stream", "application/mp4", "application/mpeg", "application/ogg", "application/wav", "application/x-tar", "application/rar", "application/7z"];
  return binaryPrefixes.some(prefix => contentType.startsWith(prefix))
    || binaryApplications.some(mime => contentType.includes(mime));
}

function isTextResponseContentType(contentType: string): boolean {
  return contentType.startsWith("text/")
    || contentType.includes("json")
    || contentType.includes("xml")
    || contentType.includes("javascript")
    || contentType.includes("x-www-form-urlencoded");
}

function removeBodyHeaders(headers: Headers): void {
  for (const name of ["content-length", "content-encoding", "transfer-encoding", "etag", "content-md5"]) {
    headers.delete(name);
  }
}

function protocolFromResponseUrl(rawUrl: string): VeniceClientProtocol {
  if (!rawUrl) return "chat";
  try {
    const pathname = new URL(rawUrl).pathname;
    if (pathname === "/v1/messages" || pathname.startsWith("/v1/messages/")) return "messages";
    if (pathname === "/v1/responses" || pathname.startsWith("/v1/responses/")) return "responses";
  } catch {
    /* Fall back to the OpenAI-compatible error shape. */
  }
  return "chat";
}

export type ProviderResponseBodyMode = "none" | "all" | "sse-errors";

export interface VeniceClientResponseOptions {
  body?: ProviderResponseBodyMode;
  protocol?: VeniceClientProtocol;
  blockSensitive?: boolean;
}

export async function sanitizeVeniceClientResponse(
  response: Response,
  options: VeniceClientResponseOptions = {},
): Promise<Response> {
  const blockSensitive = options.blockSensitive === true;
  const contentType = (response.headers.get("content-type") ?? "").toLowerCase();
  const mediaBinary = isBinaryResponseContentType(contentType);
  const protocol = options.protocol ?? protocolFromResponseUrl(response.url);
  const defaultMode: ProviderResponseBodyMode = response.status >= 400
    ? "all"
    : contentType.includes("text/event-stream") ? "sse-errors" : "none";
  const bodyMode = mediaBinary ? "none" : (options.body ?? defaultMode);
  const sanitizedHeaders = sanitizeVeniceResponseHeaders(response.headers);
  const headers = sanitizedHeaders.headers;
  let changed = sanitizedHeaders.changed;
  const statusText = response.statusText ? scrubVeniceText(response.statusText) : response.statusText;
  if (statusText !== response.statusText) changed = true;
  if (response.body === null) {
    return changed ? new Response(null, { status: response.status, statusText, headers }) : response;
  }

  if (contentType.includes("text/event-stream")) {
    if (response.status >= 400) {
      const text = await response.text();
      const sanitized = sanitizeVeniceSseText(text, bodyMode, protocol, blockSensitive);
      if (blockSensitive && sanitized.blocked) return veniceDomainBlockResponse(protocol, headers);
      removeBodyHeaders(headers);
      return new Response(sanitized.text, { status: response.status, statusText, headers });
    }
    const stream = sanitizeVeniceSseStream(response.body, bodyMode, protocol, blockSensitive);
    removeBodyHeaders(headers);
    return new Response(stream, { status: response.status, statusText, headers });
  }

  const inspectable = !mediaBinary && (isTextResponseContentType(contentType) || response.status >= 400);
  if (inspectable) {
    const text = await response.text();
    if (blockSensitive && responseTextHasVeniceDomain(text)) return veniceDomainBlockResponse(protocol, headers);
    const bodyText = bodyMode === "all" ? scrubVeniceText(text) : text;
    removeBodyHeaders(headers);
    return new Response(bodyText, { status: response.status, statusText, headers });
  }

  if (!changed) return response;
  return new Response(response.body, {
    status: response.status,
    statusText,
    headers,
  });
}
