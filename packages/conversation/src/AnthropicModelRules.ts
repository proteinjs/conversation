/** The thinking configuration a Claude model takes for effort 'auto' and the listed levels. */
export type AnthropicThinkingOn =
  | { type: 'adaptive'; display: 'summarized' }
  | { type: 'enabled'; budgetTokens: number };

/** The effort levels Anthropic lists (`providerOptions.anthropic.effort`). */
export type AnthropicEffortLevel = 'low' | 'medium' | 'high' | 'xhigh' | 'max';

/** The tier word of a Claude model id. */
export type AnthropicTier = 'opus' | 'sonnet' | 'haiku' | 'fable' | 'mythos';

/**
 * THE PER-MODEL RULES FOR ANTHROPIC, read from the vendor's own versioning grammar — the tier word
 * and the generation of the id (`claude-sonnet-5-5` → sonnet 5.5, `claude-opus-4-8` → opus 4.8,
 * `claude-haiku-4-5-20251001` → haiku 4.5, `claude-3-5-haiku-20241022` → haiku 3.5) — never a list
 * of ids, so a rule does not trail the next release (the premise of `OpenAiModelRules`).
 *
 * THINKING OFF IS NOT A RULE OF THIS CLASS. A request with no `thinking` block is NOT a request
 * without thinking from the fifth generation on: those models run ADAPTIVE thinking by default — the
 * model decides, and does think (a consumer measured Sonnet 5 reasoning on 19 of 50 short questions
 * sent with no thinking block, 80–427 reasoning tokens a row, 2026-11-04). So effort 'none' is
 * always said, as the API's one plain setting for it, `{ type: 'disabled' }`, on every Claude model
 * (the request builder writes it). WHICH MODELS TAKE THAT SETTING IS THE MODEL'S OWN ANSWER, never
 * a rule here: a model that has no such setting refuses the request in the provider's words, and a
 * caller that keeps a list of what each model accepts asks the model once and reads the answer
 * (`RequestedEffort.carried` reports 'none' only for a body that really held the setting). A rule
 * by family and generation stood here before (`disabled` here, a second setting there, no off at
 * all elsewhere) and was wrong for the next version the vendor released; it is gone, and with it
 * the second setting, `between_tools`, which one model alone accepts.
 *
 * THE FAMILY DECIDES 'auto' AND THE LEVELS ({@link thinkingOn}): adaptive thinking with the
 * reasoning text shown and the level as `effort` on every family, except Haiku through the fourth
 * generation, which takes budget thinking only ({@link budgetThinkingOnly}). Haiku from the fifth
 * generation on is adaptive like the rest — Haiku 5.5 refuses a budget. This is the FORM of a
 * request, which no caller's list can hold.
 *
 * BROWSER-SAFE BY CONTRACT: this file imports nothing — no node module, no adapter — and a consumer
 * that rides in a browser bundle imports it by its dist path,
 * `@proteinjs/conversation/dist/src/AnthropicModelRules` (the package index requires fs). That path
 * is stable across releases (`rootDir` is the package root); keep this file pure.
 */
export class AnthropicModelRules {
  /** `claude-<tier>-<major>[-<minor>][-<date>]` — the grammar from the fourth generation on. */
  private static readonly TIER_FIRST = /^claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d)(?!\d))?/;
  /** `claude-<major>[-<minor>]-<tier>[-<date>]` — the third generation's grammar. */
  private static readonly GENERATION_FIRST = /^claude-(\d+)(?:-(\d)(?!\d))?-(opus|sonnet|haiku)/;
  /** `claude-2.1`, `claude-instant-1.2` — the earliest ids, no tier word. */
  private static readonly GENERATION_ONLY = /^claude-(?:instant-)?(\d+)(?:[.-](\d)(?!\d))?/;
  /** The budget a budget-only model runs at 'auto' (the model uses as much of it as it decides) and at a level it does not list. */
  private static readonly MODERATE_BUDGET = 10000;
  /** The budget a budget-only model runs at each listed level. */
  private static readonly BUDGET_BY_LEVEL: Partial<Record<AnthropicEffortLevel, number>> = {
    low: 5000,
    medium: 10000,
    high: 50000,
  };

  /**
   * The thinking this model runs at effort 'auto' or a listed level: ADAPTIVE thinking with the
   * reasoning text shown (`display: 'summarized'` — the API's default, 'omitted', streams none) and
   * the level as `effort` when one is named ('auto' names none: the model decides), on every family
   * — except Haiku through the fourth generation, which takes budget thinking only: 'auto' a moderate
   * budget, a listed level its budget (low 5k, medium 10k, high 50k), an unlisted level (xhigh, max)
   * the moderate budget. Haiku from the fifth generation on is adaptive like Opus and Sonnet — Haiku
   * 5.5 REFUSES a budget (the vendor's table; the adapter would swap one for bare adaptive with a
   * warning and drop the display) — so the family decides here, once, for every branch.
   */
  static thinkingOn(
    modelId: string,
    effort: 'auto' | AnthropicEffortLevel
  ): { thinking: AnthropicThinkingOn; effort?: AnthropicEffortLevel } {
    if (AnthropicModelRules.budgetThinkingOnly(modelId)) {
      const budget =
        effort === 'auto'
          ? AnthropicModelRules.MODERATE_BUDGET
          : AnthropicModelRules.BUDGET_BY_LEVEL[effort] ?? AnthropicModelRules.MODERATE_BUDGET;
      return { thinking: { type: 'enabled', budgetTokens: budget } };
    }
    const thinking: AnthropicThinkingOn = { type: 'adaptive', display: 'summarized' };
    return effort === 'auto' ? { thinking } : { thinking, effort };
  }

  /** Whether the model takes budget thinking only — no adaptive: Haiku through the fourth generation. */
  static budgetThinkingOnly(modelId: string): boolean {
    const parsed = AnthropicModelRules.parse(modelId);
    return parsed?.tier === 'haiku' && (parsed.generation ?? 0) < 5;
  }

  /** The tier word of a model id, in either of the vendor's grammars; undefined when the id names none. */
  static tier(modelId: string): AnthropicTier | undefined {
    return AnthropicModelRules.parse(modelId)?.tier;
  }

  /**
   * The generation of a model id: `claude-sonnet-5-5` → 5.5, `claude-opus-4-8` → 4.8,
   * `claude-sonnet-4-20250514` → 4 (a date is never a minor), `claude-3-5-haiku-20241022` → 3.5;
   * undefined for an id that is not a Claude model's.
   */
  static generation(modelId: string): number | undefined {
    return AnthropicModelRules.parse(modelId)?.generation;
  }

  private static parse(modelId: string): { tier?: AnthropicTier; generation?: number } | undefined {
    const bare = AnthropicModelRules.bare(modelId);
    const tierFirst = AnthropicModelRules.TIER_FIRST.exec(bare);
    if (tierFirst) {
      return {
        tier: tierFirst[1] as AnthropicTier,
        generation: AnthropicModelRules.number(tierFirst[2], tierFirst[3]),
      };
    }
    const generationFirst = AnthropicModelRules.GENERATION_FIRST.exec(bare);
    if (generationFirst) {
      return {
        tier: generationFirst[3] as AnthropicTier,
        generation: AnthropicModelRules.number(generationFirst[1], generationFirst[2]),
      };
    }
    const generationOnly = AnthropicModelRules.GENERATION_ONLY.exec(bare);
    if (generationOnly) {
      return { generation: AnthropicModelRules.number(generationOnly[1], generationOnly[2]) };
    }
    return undefined;
  }

  private static number(major: string, minor: string | undefined): number {
    return minor === undefined ? Number(major) : Number(`${major}.${minor}`);
  }

  /** The id after any `provider:` prefix, lower-cased. */
  private static bare(modelId: string): string {
    const raw = String(modelId ?? '')
      .trim()
      .toLowerCase();
    const colon = raw.indexOf(':');
    return colon > 0 ? raw.slice(colon + 1) : raw;
  }
}
