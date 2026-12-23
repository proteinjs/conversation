import { inferProvider } from './resolveModel';

/**
 * What the count reads of one loop step: the step's usage as the provider itself stated it (`raw`,
 * which the provider packages hand on whole) and its tool results (the result of a tool the
 * provider ran carries `providerExecuted`).
 */
export type BilledWebSearchesStep = {
  usage?: { raw?: unknown };
  toolResults?: Array<{ providerExecuted?: boolean; output?: unknown }>;
};

/**
 * HOW MANY WEB SEARCHES A PROVIDER BILLED IN ONE STEP of a call — one request. A provider's own
 * web search is billed per search beside the tokens, and each provider says how many it billed in
 * its own way, so each is read its own way (their pages as read on 2026-12-23):
 *
 * - Anthropic states the count in the response's usage: `server_tool_use.web_search_requests`.
 *   The step's listed calls are not the count: a search that fails with an error is listed and
 *   not billed, and a search asked for beside a client tool is listed in the step that asked and
 *   run in the next request.
 *   https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool
 * - xAI states the count in the response's usage: `server_side_tool_usage_details.web_search_calls`.
 *   The step's listed calls are not the count: they hold every attempt, and only a successful run
 *   is billed.
 *   https://docs.grok.com/developers/rest-api-reference/inference/responses and
 *   https://docs.grok.com/developers/tools/tool-usage-details
 * - OpenAI states no count in a response's usage. A response lists one item for each web search
 *   call, and its guide says a search action carries the tool call's cost; the provider package
 *   hands each item on as the result of a tool the provider ran, whose action is a search, an
 *   opened page or a find in a page. The searches are counted.
 *   https://developers.openai.com/api/docs/guides/tools-web-search
 * - Google states no billed count on a response (the queries a response lists are not one), so
 *   nothing is counted for it. https://aistudio.google.com/docs/google-search
 *
 * The provider is the one the step's model NAME belongs to (`inferProvider`: the routing's own
 * patterns, and it never throws on a name). A name no provider's pattern knows is counted nothing.
 *
 * The count is what the provider billed, never what a search costs: the price of one search is a
 * pricing row's (`ModelApiCost.perWebSearchUsd`) and the math is `calculateUsageCostUsd`'s.
 */
export class BilledWebSearches {
  /** The web searches the provider of `model` billed in `step`; 0 where it billed none or states none. */
  static ofStep(step: BilledWebSearchesStep, model: string): number {
    switch (inferProvider(model)) {
      case 'anthropic':
        return BilledWebSearches.stated(step.usage?.raw, ['server_tool_use', 'web_search_requests']);
      case 'xai':
        return BilledWebSearches.stated(step.usage?.raw, ['server_side_tool_usage_details', 'web_search_calls']);
      case 'openai':
        return (step.toolResults ?? []).filter((result) => BilledWebSearches.isSearchTheProviderRan(result)).length;
      default:
        return 0;
    }
  }

  /** The result of a tool the provider ran whose action is a search: not an opened page, not a find in a page. */
  private static isSearchTheProviderRan(result: { providerExecuted?: boolean; output?: unknown }): boolean {
    return result.providerExecuted === true && BilledWebSearches.at(result.output, ['action', 'type']) === 'search';
  }

  /** The count a provider's usage states at `path`: a positive number, else 0 (the usage states none). */
  private static stated(usage: unknown, path: string[]): number {
    const count = BilledWebSearches.at(usage, path);
    return typeof count === 'number' && Number.isFinite(count) && count > 0 ? count : 0;
  }

  /** The value at a path of keys through nested objects; undefined where the path leaves them. */
  private static at(value: unknown, path: string[]): unknown {
    let inner = value;
    for (const key of path) {
      if (inner === null || typeof inner !== 'object') {
        return undefined;
      }
      inner = (inner as Record<string, unknown>)[key];
    }
    return inner;
  }
}
