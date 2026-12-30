/**
 * Shared model-list ordering: fixed provider priority, alphabetical within a
 * provider. Used by the /v1/models projections so API clients, Claude clients,
 * and Codex-shaped discovery see the same grouping.
 */
export type ProviderModelSortKey = {
  provider?: string | null;
  ownedBy?: string | null;
  label?: string | null;
};

const PROVIDER_GROUP_COUNT = 5;

export function compareModelNames(a: string, b: string): number {
  const primary = a.localeCompare(b, "en", { sensitivity: "base", numeric: true });
  return primary !== 0 ? primary : a.localeCompare(b, "en", { sensitivity: "variant" });
}

function providerGroupRank(value: string | null | undefined): number {
  const raw = (value ?? "").trim().toLowerCase();
  if (!raw) return PROVIDER_GROUP_COUNT;
  if (raw === "combo") return PROVIDER_GROUP_COUNT;
  if (raw.includes("anthropic") || raw.includes("claude")) return 0;
  if (raw.includes("gemini") || raw.includes("google") || raw.includes("vertex")) return 1;
  if (raw.includes("openai") || raw.includes("chatgpt") || raw === "native") return 2;
  if (raw.includes("deepseek")) return 3;
  if (raw.includes("nixdorfer")) return 4;
  return PROVIDER_GROUP_COUNT;
}

function providerGroupIdentity(key: ProviderModelSortKey): string {
  const names = [key.provider, key.ownedBy]
    .map(value => (value ?? "").trim().toLowerCase())
    .filter(Boolean);
  if (names.length === 0) return "";
  let best = names[0]!;
  let bestRank = providerGroupRank(best);
  for (const name of names.slice(1)) {
    const rank = providerGroupRank(name);
    if (rank < bestRank) { best = name; bestRank = rank; }
  }
  return best;
}

function providerSortRank(key: ProviderModelSortKey): number {
  const names = [key.provider, key.ownedBy].filter((value): value is string => typeof value === "string" && value.trim().length > 0);
  if (names.length === 0) return PROVIDER_GROUP_COUNT;
  if (names.some(value => value.trim().toLowerCase() === "combo")) return PROVIDER_GROUP_COUNT;
  return Math.min(...names.map(providerGroupRank));
}

export function compareProviderModelKeys(a: ProviderModelSortKey, b: ProviderModelSortKey): number {
  const rankA = providerSortRank(a);
  const rankB = providerSortRank(b);
  if (rankA !== rankB) return rankA - rankB;
  if (rankA >= PROVIDER_GROUP_COUNT) {
    const groupCompare = compareModelNames(providerGroupIdentity(a), providerGroupIdentity(b));
    if (groupCompare !== 0) return groupCompare;
  }
  return compareModelNames(a.label ?? "", b.label ?? "");
}
