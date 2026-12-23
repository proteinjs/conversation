import type { LanguageModel, ToolSet, LanguageModelUsage, ReasoningOutput, ModelMessage } from 'ai';
import type { ImagePart, TextPart, FilePart } from '@ai-sdk/provider-utils';
import type { LanguageModelV3Source } from '@ai-sdk/provider';
import {
  streamText,
  generateObject as aiGenerateObject,
  jsonSchema,
  asSchema,
  stepCountIs,
  hasToolCall,
  NoObjectGeneratedError,
  type StopCondition,
} from 'ai';
import { SdkContentParts } from './sdkContentParts';
import { ObjectGenerationError } from './ObjectGenerationError';
import type { RepairTextFunction } from 'ai';
import { Logger, LogLevel } from '@proteinjs/logger';
import { ConversationSkill, type SystemMessageSegment } from './ConversationSkill';
import { Function, ToolTimelineDetail } from './Function';
import { MessageModerator } from './history/MessageModerator';
import { MessageHistory } from './history/MessageHistory';
import {
  UsageData,
  UsageDataAccumulator,
  TokenUsage,
  StepUsage,
  StepToolUsage,
  calculateUsageCostUsd,
} from './UsageData';
import type { ModelDataResolver } from './ModelData';
import { FinishedSteps } from './FinishedSteps';
import { resolveModel, routedProvider } from './resolveModel';
import { EmptyDeltaMetadata } from './EmptyDeltaMetadata';
import { LlmTransportRetry, type LlmTransportRetryActivity } from './LlmTransportRetry';
import { ForcedToolChoice } from './ForcedToolChoice';
import { getModelCapabilities } from '@ai-sdk/anthropic/internal';
import { RequestedEffort, type EffortRefusal } from './RequestedEffort';
import { OpenAiModelRules, type OpenAiReasoningEffort } from './OpenAiModelRules';
import { AnthropicModelRules } from './AnthropicModelRules';
import { AnthropicStructuredOutputRules } from './AnthropicStructuredOutputRules';
import { OpenAiResponseRetention } from './OpenAiResponseRetention';
import { ToolStrictness } from './ToolStrictness';
import { ToolBudget, type ToolBudgetHost } from './ToolBudget';
import {
  ToolResultOverflow,
  MULTIMODAL_TOOL_RESULT,
  type ToolResultCeiling,
  type ToolResultRecord,
} from './ToolResultOverflow';
import { CutBoundary, type CutBoundaryKind } from './CutBoundary';
import { Utterance, type DrainedInput } from './Utterance';
import type { ToolInvocationProgressEvent, ToolInvocationResult } from './OpenAi';
import type { OpenAiServiceTier } from './OpenAiResponses';
import { OpenAiCitationMarkers } from './OpenAiCitationMarkers';
import { ProviderFailureLine } from './ProviderFailureLine';
import { TiktokenModel, Tiktoken, encoding_for_model } from 'tiktoken';

// Re-export for convenience
export type { ToolInvocationProgressEvent, ToolInvocationResult } from './OpenAi';

// ────────────────────────────────────────────────────────────────
// Public types
// ────────────────────────────────────────────────────────────────

export type ConversationParams = {
  name: string;
  /**
   * Pricing data for every model this conversation may route to — see
   * {@link ModelDataResolver}. REQUIRED: usage accounting runs inside the
   * transport on every request, and a conversation constructed without pricing
   * data would silently bill $0. The platform embedding this library passes
   * its one resolver here (n3xa: `modelDataResolver` from `@n3xah/chat-common`);
   * tests pass fixture rows.
   */
  modelData: ModelDataResolver;
  skills?: ConversationSkill[];
  logLevel?: LogLevel;
  defaultModel?: LanguageModel | string;
  limits?: {
    enforceLimits?: boolean;
    maxMessagesInHistory?: number;
    tokenLimit?: number;
  };
  /**
   * Keep only the most recent N image-bearing tool results in what is sent to
   * the model; older ones are replaced with a text placeholder. A stateless
   * per-step projection of the outbound request (never mutates history) for
   * image-heavy tool loops — e.g. computer use, where every action returns a
   * screenshot and stale frames carry little signal (the app is live; the model
   * can always look again). Evicts in batches (hysteresis) so the message
   * prefix stays prompt-cache-stable between evictions. User-message images are
   * never touched. Off when unset.
   */
  toolImageRetention?: number;
  /**
   * Cap the cumulative tokens of text/json tool-result outputs in what is sent
   * to the model each step; the OLDEST results over budget are replaced with a
   * text placeholder. Prevents the silent context-window blowout in long tool
   * loops: the loop resends every prior step's results on every step, and
   * nothing else bounds their bytes (only the step COUNT is bounded) — so a
   * 50-step chat turn or 1000-step dev-flow loop can grow the request past the
   * model window mid-turn, the provider 400s ("prompt is too long"), and the
   * turn dies with its accumulated work unrecoverable. Like
   * `toolImageRetention`, a stateless per-step projection (never mutates
   * history) with hysteresis (evict in one batch down to a floor, then hold)
   * so the message prefix stays prompt-cache-stable between evictions. The
   * results of the step the model has not yet responded to are never evicted.
   * Off when unset.
   */
  toolResultTokenBudget?: number;
  /**
   * The consumer's VETO of the provider's own web search for this conversation: `'off'` attaches
   * no provider web-search tool on any request it makes — Anthropic, OpenAI, xAI and Google alike —
   * and names none in `toolChoice`, whatever a request's `webSearch` asks (the veto answers the
   * ask, never the other way round). Omitted, the library's default stands: the tool-use providers
   * (Anthropic / OpenAI / xAI) carry the search on every request so the model decides when to
   * search; Google only on a request's ask. The roster a consumer mounts is its own to shape —
   * this is the one tool the library attaches by itself, so this is where a consumer whose turn
   * must not reach the web says no.
   */
  webSearch?: 'off';
};

/** Message format accepted by Conversation methods. */
export type ConversationMessage =
  | string
  | {
      role: 'system' | 'user' | 'assistant' | 'developer' | 'tool' | 'function' | (string & {});
      content?: string | null | unknown;
    };

/** @deprecated Use `GenerateObjectResult` instead. */
export type GenerateObjectOutcome<T> = GenerateObjectResult<T>;

export type ReasoningEffort = 'auto' | 'none' | 'low' | 'medium' | 'high' | 'max' | 'xhigh';

/** How the round loop takes a note that lands mid-text — see {@link GenerateStreamParams.interjection}. */
export type InterjectionShape = 'cut-and-continue' | 'after-generation';

/**
 * A model step the provider REFUSED — what the refusal ladder ({@link RefusalLadder}) is handed
 * when it decides the next rung. `modelId` is the model the refused step ran on, as this call
 * named it (the id string, or the instance's `modelId`); `declined` is every model that has
 * declined this same step, in order, the requested model first — the ladder walks DOWN from
 * the last of them and never names one of them again.
 */
export type RefusedStep = {
  modelId: string;
  declined: readonly string[];
  provider: string;
  /** The SDK's provider-normalized finish reason of the refused step (`content-filter`). */
  finishReason: string;
  /**
   * The provider's own stop reason when the SDK exposed it — Anthropic `refusal`, OpenAI
   * `content_filter`, Google `SAFETY` / `PROHIBITED_CONTENT` / `BLOCKLIST`, xAI `content_filter`.
   */
  rawFinishReason?: string;
  /** The provider's stop details when it gave any (Anthropic `stop_details.category`). */
  category?: string;
  /** The provider's stop details when it gave any (Anthropic `stop_details.explanation`). */
  explanation?: string;
};

/**
 * THE REFUSAL LADDER (see {@link GenerateStreamParams.refusalLadder}): asked once per refused step,
 * answers the model to re-run that step on — or undefined when nothing sits below the model that
 * declined, in which case the refusal surfaces as it stands. The rungs are the CALLER's data
 * (its own model catalog, its own order); this loop only walks what it is handed.
 */
export type RefusalLadder = (refused: RefusedStep) => LanguageModel | string | undefined;

/**
 * The request a call is about to send — every per-step request of a tool loop (the first step
 * included) and every single-shot request, with the FINAL outgoing messages after the per-step
 * projection (budget pruning, cache marks). What `beforeRequest` receives.
 */
export type OutgoingRequest = {
  messages: ModelMessage[];
  modelString: string;
  provider: string;
  /** The step's number within its call — 0 for the first request; absent for a side prompt built over the transcript. */
  stepNumber?: number;
  /**
   * The provider's own count of the previous step's request, when a step has finished and
   * reported one — an exact prefix a consumer's estimate can lean on.
   */
  previousRequestInputTokens?: number;
};

export type GenerateStreamParams = {
  messages: ConversationMessage[];
  model?: LanguageModel | string;
  reasoningEffort?: ReasoningEffort;
  webSearch?: boolean;
  tools?: Function[];
  onToolInvocation?: (evt: ToolInvocationProgressEvent) => void;
  onUsageData?: (usageData: UsageData) => Promise<void>;
  /**
   * Fired after EACH step (tool-call round) with the cumulative usage so far,
   * for live in-flight token/cost display. The running sum and the final `onUsageData`
   * are worked out from the same record of the steps that finished, so a running sum
   * never exceeds the final one, and the final one is handed over after every running
   * one. Only meaningful for multi-step requests — a single-step request fires this
   * once, at the end.
   */
  onPartialUsageData?: (usageData: UsageData) => Promise<void>;
  /**
   * Live transport-retry visibility for THIS call (see {@link LlmTransportRetryActivity}): every
   * transient provider failure the transport layer absorbs — at the initial request and at every
   * tool-loop step — reports here (`retrying` → `recovered`/`gave-up`), so callers can render
   * the wait (e.g. the chat turn's provider wait node in the thinking timeline). Observational
   * only; retry ownership stays with the one transport layer (LlmTransportRetry).
   */
  onTransportRetry?: (activity: LlmTransportRetryActivity) => void;
  abortSignal?: AbortSignal;
  /**
   * The JOB host (plans/DECISIONS.md 630 — the one-response class rule; see {@link ToolBudget}):
   * with a host here, a tool call whose function declares its job kind (`Function.job` — a
   * spawned agent, a shell, a watcher, an orchestration, a routine) is converted IN PLACE at its
   * start into a job of that kind the host owns (`convert`), and the model reads the typed
   * "started in the background — job {id}" result at the step boundary; every other call is
   * awaited whole, its result the reply's substance. Without a host every call is awaited (a
   * caller with no job machinery — the flow runner's own loop).
   */
  toolBudget?: ToolBudgetHost;
  maxToolCalls?: number;
  /**
   * THE PER-REQUEST SEAT: called with every request this call is about to send — each step of
   * the tool loop (the first included) and every side prompt built over its transcript —
   * carrying the final outgoing messages. A consumer that bounds requests (a model's input
   * window, measured its own way) checks HERE, because only here does it see what the loop has
   * accumulated: a check before the first send alone misses the later steps, where tool results
   * pile up until the provider refuses the request itself. A throw REFUSES that request before
   * the transport is asked: the call ends on the thrown error itself (the same object, so a typed
   * error stays classifiable by its owner). Synchronous by design: a count, never I/O.
   */
  beforeRequest?: (request: OutgoingRequest) => void;
  /**
   * THIS CALL'S OWN TOOL-RESULT BUDGET, used in place of the conversation's
   * ({@link ConversationParams.toolResultTokenBudget}) for every request this call sends: a
   * number, or a function of the call's first outgoing request that answers one. One conversation
   * can serve models whose windows differ several times over, and what the rest of a request holds
   * differs by caller and by call, so the room a call has for tool results is the caller's to
   * measure, its own way. A function is asked ONCE, at the first request the call projects,
   * whatever round that is, with that request as it stands before the budget acts (its messages,
   * `modelString`, `provider` and `stepNumber` 0). Its answer is held for the whole call: every
   * later step, every round the call starts again (a restart, a cut, a continuation, a step run
   * again on another model) and every side prompt built over the transcript. Zero or less means no
   * budget, for a number and for a function's answer alike; a caller that means "no room" answers
   * 1. Absent, the conversation's number stands, exactly as before. Synchronous by design, as
   * `beforeRequest` is: a count, never I/O. The object tool loop does not take it yet and keeps
   * the conversation's number.
   */
  toolResultTokenBudget?: number | ((firstRequest: OutgoingRequest) => number);
  /**
   * The per-result ceiling ({@link ToolResultCeiling}): a tool result over `tokensPerResult`
   * never enters the transcript whole — it is set aside (the whole kept: the conversation's own
   * registry, and the store's durable record) and its head + a pointer take its place; the model
   * opens it through the `read_tool_result` tool this call then offers (a range of lines, or a
   * search). Every tool the loop executes in-process is bound this way — function tools and a
   * skill's provider-defined tools alike. A result `toolResultTokenBudget` evicts gets the same
   * pointer instead of a dead placeholder. See {@link ToolResultOverflow}.
   */
  toolResultCeiling?: ToolResultCeiling;
  /**
   * Token ceiling for THIS call's whole tool loop: usage is checked at every step boundary
   * (the same stop-condition seam as `maxToolCalls`), and once the steps' cumulative total
   * tokens reach the ceiling the loop stops scheduling further steps — the call wraps up
   * cleanly and returns what it has. A budget guardrail for unattended callers (scheduled
   * routine ticks), not a meter: the step that crosses the ceiling completes, so actual usage
   * can exceed the ceiling by up to one step. Callers detect a breach by comparing the final
   * usage against the ceiling they passed. Streaming loop only (the background/polling path
   * has no step loop to stop).
   */
  maxTotalTokens?: number;
  /**
   * Tool names that END the loop when called: the step the tool is called in
   * is the last step, by construction. For turn-ending tools (e.g. a flow's
   * `askQuestion`) — instructions alone don't stop a model from continuing to
   * work after asking, which strands the recorded ask out of sync with the
   * work that follows it.
   */
  stopOnToolCalls?: string[];
  /**
   * Mid-call injected context: user input that arrives WHILE this call's tool loop runs. Called at
   * every step boundary (`prepareStep` — the earliest point the next outgoing request is
   * assembled); each returned string is spliced into the outgoing messages as a `role: 'user'`
   * message anchored where the conversation stood when it drained, and re-projected at that same
   * anchor on every later step of this call (the anchor is the raw step-message count at drain
   * time; steps only append, so the request prefix stays byte-stable — prompt-cache friendly —
   * and the note keeps its chronological position). The callback transfers ownership: it must
   * drain its source destructively (never hand the same item back twice) — this layer owns only
   * the splice; the caller owns transport, durability, and any acknowledgment bookkeeping.
   * NOT called at a boundary where the last assistant message is still open on a SERVER tool (a
   * provider-executed call with no result yet — Anthropic defers a web_search batched with a client
   * tool to the next request, and pauses long server-side loops): that request must carry nothing
   * after the client tool results, so the notes wait for the next boundary or the exit absorption.
   */
  drainInjectedContext?: () => Array<string | DrainedInput>;
  /**
   * Absorb exit notes: when the model's FINAL generation finishes and `drainInjectedContext`
   * still yields notes, extend the SAME call with continuation rounds (prior response messages +
   * the spliced notes) instead of leaving the notes for the caller's settle path. Opt-in — this
   * is the CHAT turn's zero-boundary steering hold. Callers with their own note-absorption
   * machinery downstream of the model loop (the flow runner's boundary drains + turn rotation)
   * must leave it off: their drain hooks carry side effects (artifact-izing, rotation events)
   * that an exit-time drain would fire at the wrong seam.
   */
  absorbExitNotes?: boolean;
  /**
   * Non-consuming peek at `drainInjectedContext`'s source. When provided, a note that arrives
   * while the model is still THINKING — before the current round has streamed any user-material
   * output (no text, no tool input) — RESTARTS the round: the in-flight call is aborted, the
   * notes are drained and appended as user messages, and a fresh call re-plans with everything
   * in hand. This is what turns a rapid second message into ONE reshaped answer instead of an
   * already-composed answer with the note's answer appended. Once text has streamed or a tool
   * has begun (visible content can't be unshown; tools have side effects), restarts stop and
   * notes ride the step-boundary splice as usual. Only meaningful alongside
   * `drainInjectedContext`.
   */
  peekInjectedContext?: () => boolean;
  /**
   * The clock-driven wake (plans/FREE_AGENT.md §M.3 part 2a/2b): a promise that resolves the next
   * time an input lands in `drainInjectedContext`'s source (at once when inputs already wait).
   * The round loop races the provider's next part against it — a note that lands while the model
   * is still THINKING restarts the round at once instead of waiting for a part to arrive (the
   * restart rule above, `peekInjectedContext`, unchanged in what it restarts), and a note that
   * lands while TEXT streams arms the cut-and-continue clock: the generation gets N
   * (`ToolBudget.softBudgetMs`) to finish on its own; past N the round is cut at the next paragraph
   * break, past N + 2 s at the next boundary of any kind, past the boundary window at the next
   * word boundary — never mid-word, never inside a code fence ({@link CutBoundary}, §M.16); the
   * text so far is committed exactly as the exit absorption commits a finished round, and the
   * SAME response continues with the note spliced. Only meaningful alongside
   * `drainInjectedContext` + `peekInjectedContext`.
   */
  inputArrived?: () => Promise<void>;
  /**
   * The mid-text INTERJECTION shape (plans/FREE_AGENT.md §M.16) — what the loop does with a note
   * that lands while TEXT streams:
   *  - `'cut-and-continue'` (the loop's own shape since 6.3.0, part 2b): the generation gets N to
   *    finish on its own; past N the round is cut at the next paragraph break, past N + 2 s at the
   *    next boundary of any kind (never mid-word, never inside a code fence — {@link CutBoundary}),
   *    the text so far commits, and the SAME response continues with the note spliced;
   *  - `'after-generation'` (the shape before part 2b): the generation always runs to its end, then
   *    the exit absorption (`absorbExitNotes`) continues the same response with the note.
   * Absent = `'cut-and-continue'`. The thinking-phase restart (`peekInjectedContext`, part 2a) is
   * not this knob's — nothing visible is lost by re-planning a round that has shown nothing.
   */
  interjection?: InterjectionShape;
  /**
   * The reasoning effort the side utterance ({@link GenerateStreamParams.sideUtterance}) is asked
   * at. This library keeps no catalog and applies NO default: the caller names the least thinking the model in hand
   * OFFERS — `none` only where it is a real off switch (a level the model lists: OpenAI, xAI; on
   * Anthropic the API's explicit `thinking: disabled`, where the caller's list says the model
   * takes it — a request without a thinking block is the model's adaptive default from the fifth
   * generation on, never off), else the model's lowest listed level. Gemini 3 and later have no
   * off switch — `low` is their least, and `none` there is refused by `buildProviderOptions` (the
   * call has no line; the step runs without it); a Claude model that has no off setting refuses
   * the request itself, and the call has no line either. Absent,
   * no level is named and the provider's default shape rides, exactly as on a step
   * with no level — never a no-thinking completion by default: that premise sent Gemini a request
   * with no thinking config at all, which is the model's own dynamic default, the opposite of
   * least (DECISIONS 1019). The one owner of the answer is the caller's catalog (chat-common
   * `ModelCatalogEntryValidity.leastThinking`); `RequestedEffort` still hears a provider's refusal
   * of a listed value once and re-issues without it.
   */
  utteranceEffort?: ReasoningEffort;
  /**
   * The SIDE utterance (plans/FREE_AGENT.md §M.3 part 5 — the nudge's door): a promise that resolves
   * when the host wants ONE LINE said right now, mid-round, without touching the round — the harness
   * asking the mind what it is doing after a long silence. The loop asks the mind for the line over
   * the round's transcript with the input's own ask ({@link DrainedInput.ask}), on the step's own
   * tool roster (its cache prefix; nothing runnable on the call), yields it as ONE `side-utterance`
   * part the moment it lands (no restart, no cut, no boundary needed), and frames it into the next
   * step (the input as a user message, the line as the agent's own prior message, the continue
   * instruction — {@link Utterance.framing}). Re-asked after each resolution; only raced while a
   * round is being consumed. Streaming consumers only. The bounded utterance — a separate call for
   * a one-line acknowledgment before every step that took an input in — was retired 2026-11-05
   * (DECISIONS 1099; see {@link Utterance}): the first words about an input are the step's own.
   */
  sideUtterance?: () => Promise<DrainedInput>;
  /**
   * The REFUSAL LADDER: when the provider REFUSES a model step of this call (the SDK's
   * `content-filter` finish — Anthropic `stop_reason: refusal`, OpenAI / xAI `content_filter`,
   * Google's safety finish reasons — on a step that produced NOTHING: no text, no tool call), the
   * loop asks the ladder for the next rung and re-runs THAT STEP on it, over the same transcript
   * the refused step was sent: prior steps' tool calls and results stay exactly as they ran (a
   * tool is never re-run — only the model step that declined is), and the response the consumer
   * sees stays ONE response: the refused attempt yields no text and no `step-finish`; a
   * `model-rerun` part records the switch for surfaces that show it (a timeline detail). Walked
   * rung by rung, one re-run per rung, never re-sending to a model that already declined this
   * step. When the ladder has nothing below (or is absent), the refusal surfaces exactly as it
   * does without one: the `content-filter` `step-finish`, carrying `declined` when rungs were
   * walked. A step the filter ended AFTER text or a tool call keeps what it produced — that text
   * was shown, that tool ran — and is never re-run. Streaming consumers only (the round loop).
   */
  refusalLadder?: RefusalLadder;

  // OpenAI-specific
  serviceTier?: OpenAiServiceTier;
  /**
   * @deprecated Ignored since 2026-09-22: the polling transport it selected is gone — every call
   * streams. Accepted for one wave so a caller that still passes it (a passthrough option in a
   * downstream conversation wrapper) compiles; removed with that caller's half.
   */
  backgroundMode?: boolean;
  /** @deprecated Ignored since 2026-09-22 (see `backgroundMode`). */
  maxBackgroundWaitMs?: number;
};

/**
 * A warning the SDK attached to one model request (its `CallWarning` shape, carried as data): an
 * `unsupported` feature the adapter dropped, a `compatibility` substitution a middleware made
 * (`RequestedEffort`'s omitted effort rides here with `feature: 'reasoningEffort'`), or an
 * `other` note. Forwarded verbatim on the `step-start` part so a consumer can READ what the
 * transport changed instead of inferring it from the answer.
 */
export type StreamWarning = {
  type: string;
  feature?: string;
  details?: string;
  message?: string;
  /**
   * On RequestedEffort's warning: WHO REFUSED the level asked — the provider, or the installed provider package (its
   * name and version) — with the level, the model id and the refusal's own words, as fields. `details` is the sentence
   * rendered from them (`RequestedEffort.describe`); a consumer reads these, never the sentence.
   */
  refusal?: EffortRefusal;
};

/** A single part emitted by the interleaved full stream. */
export type StreamPart =
  | {
      /**
       * A STEP (one model request) started, with the warnings the SDK attached to that request
       * — the `start-step` part's `warnings`, forwarded as data ({@link StreamWarning}). A
       * consumer that must know whether the request left as asked (the catalog's checks, a
       * timeline that says when the transport substituted something) reads them here; nothing
       * else in the stream carries them.
       */
      type: 'step-start';
      warnings: StreamWarning[];
      /**
       * The thinking level word this step's request CARRIED — read from the provider package's own
       * report of the body it sent (`RequestedEffort.carried`), never from the level asked; absent
       * when the body carried none (`auto`, a level omitted after a refusal, an id the library says
       * does not reason, a budget sent for a level). `none` when the body held the provider's off
       * setting, and only then. What a check that proves a level reads.
       */
      carriedEffort?: string;
    }
  | { type: 'text-delta'; textDelta: string }
  | { type: 'reasoning-start' }
  | { type: 'reasoning-delta'; textDelta: string }
  | { type: 'reasoning-end' }
  | { type: 'source'; source: StreamSource }
  | {
      type: 'tool-call';
      toolName: string;
      /**
       * The attempt's tool-call id (the SDK's `toolCallId`) — pairs this call-start part with
       * its `tool-settled` part so timeline consumers can update the call's node in place.
       */
      id: string;
      /**
       * A short, human-meaningful subject for the call when one can be derived
       * from the tool input (e.g. a web-search query, a created space/thought
       * title) — used to personalize the call's node in the thinking timeline.
       * A `ToolTimelineDetail` additionally carries a deep-link href the
       * rendering layer can make clickable.
       */
      detail?: string | ToolTimelineDetail;
      /**
       * The call's FULL input arguments, verbatim as executed (the audit trail — a bash call's
       * exact multi-line command, never the one-line `detail` summary). Present whenever the
       * SDK part carried a non-empty argument object; consumers persist it at full fidelity
       * and clamp only at display time.
       */
      input?: Record<string, unknown>;
      /**
       * True when this is a provider-defined tool (e.g. Anthropic's native
       * `text_editor` / `bash`) rather than a custom function tool. Custom tools
       * surface through the `onToolInvocation` callback, so stream consumers that
       * also listen there skip them here to avoid double-counting; provider-defined
       * tools have no callback and are surfaced ONLY through this stream part.
       */
      providerDefined: boolean;
    }
  | {
      /**
       * The call `id` SETTLED: `ok: true` on a tool result (unless the tool's own
       * `getTimelineOutcome` declared the result a failure via `ok: false` — the LLM-friendly
       * error-string convention means the SDK sees success either way), `ok: false` on a
       * thrown/invalid tool call (the SDK's `tool-error` part). Emitted for every call that
       * produces a result/error part, right before any `tool-outcome` relabel, so timeline
       * consumers settle the node's status first and relabel second.
       */
      type: 'tool-settled';
      id: string;
      toolName: string;
      ok: boolean;
      /**
       * The call CONVERTED to a background job under the tool-call budget (plans/FREE_AGENT.md
       * §M.3 part 1): what settled here is the hand-off, not the tool's work — the job carries
       * the same id (the timeline's one node whose kind moves tool → job, part 3) and `title` is
       * the job's visible NAME — a task in plain English, never the tool's name (the founder's
       * ruling, FREE_AGENT §M). `deduped` marks a repeat call answered by an already-running job
       * (§2.8) that never executed.
       */
      converted?: { jobId: string; title: string; deduped?: boolean };
    }
  | {
      /**
       * Outcome-aware relabel of the just-finished call's timeline node, from the tool's
       * `getTimelineOutcome` (e.g. an edit refused by a freshness/lock fence renders as
       * deferred, not done). `toolName` is the ORIGINAL tool name (as the `tool-call` part
       * carried it) so consumers can find the node; `name` replaces the node's tool name
       * (the `tool:variant` suffix convention lets presentation maps target it); `detail`
       * replaces the call-time detail when present. Emitted only for tools implementing
       * the hook, and only when it returns something — zero churn for everything else.
       */
      type: 'tool-outcome';
      toolName: string;
      name?: string;
      detail?: string | ToolTimelineDetail;
    }
  | {
      /**
       * A STEP (one model request in the agentic loop) finished. `finishReason` is the SDK's
       * provider-normalized reason: 'tool-calls' means more work follows this step (any text it
       * streamed was working narration), 'stop' means this step's text was the final response.
       * This is the single deterministic delimiter that classifies text per-step at the
       * producer (plans/SINGLE_OWNER_TURN_STREAM.md) — previously dropped by mapFullStream,
       * which forced every consumer to re-derive the answer by position heuristics.
       */
      type: 'step-finish';
      finishReason: string;
      /**
       * A `content-filter` finish after the refusal ladder ({@link GenerateStreamParams.refusalLadder})
       * was walked and EVERY rung declined this step: the models that declined, in the order they
       * were tried, the requested model first. Absent when no rung was walked.
       */
      declined?: string[];
    }
  | {
      /**
       * A SIDE utterance (plans/FREE_AGENT.md §M.3 part 5): one line the mind said mid-round at the
       * host's ask (`GenerateStreamParams.sideUtterance`) — the nudge's sentence, what it is doing
       * right now. Not a step: the round runs on around it; the consumer places the words where its
       * status lines live (the activity timeline), never in the response body.
       */
      type: 'side-utterance';
      text: string;
    }
  | {
      /**
       * A model step the provider REFUSED is being re-run on the next rung of the refusal ladder
       * ({@link GenerateStreamParams.refusalLadder}): `from` declined it, `to` runs it now over the
       * same transcript, `declined` is every model that has declined this step so far (the requested
       * model first). Emitted at the step boundary, before the re-run's first part; the refused
       * attempt contributed no text and no `step-finish`, so the response stays one response — this
       * part is for the surfaces that show what happened (a timeline detail), never for the body.
       */
      type: 'model-rerun';
      reason: 'refusal';
      from: string;
      to: string;
      declined: string[];
    };

/** The result of generateStream. All properties are available immediately for streaming consumption. */
export type StreamResult = {
  /** Async iterable of text content chunks. */
  textStream: AsyncIterable<string>;
  /** Async iterable of reasoning/thinking chunks (empty if model doesn't support reasoning). */
  reasoningStream: AsyncIterable<string>;
  /**
   * Interleaved stream of all parts (text, reasoning, sources) for real-time
   * consumption. Prefer this over consuming `textStream` and `reasoningStream`
   * separately, since those may share the same underlying data source and
   * cannot be consumed concurrently.
   */
  fullStream: AsyncIterable<StreamPart>;
  /** Resolves to the full text when generation completes. */
  text: Promise<string>;
  /** Resolves to the full reasoning text when generation completes. */
  reasoning: Promise<string>;
  /** Resolves to source citations (web search results, etc.). */
  sources: Promise<StreamSource[]>;
  /** Resolves to usage data when generation completes. */
  usage: Promise<UsageData>;
  /** Resolves to tool invocation results. */
  toolInvocations: Promise<ToolInvocationResult[]>;
  /**
   * Resolves, once the text has settled, to the error the round ended on — a provider's refusal
   * of the request (a 400 with its clause), an abort — or `undefined` when it ended cleanly. The
   * streaming egress throws it from `fullStream`; the buffered read (`generateResponse`) throws
   * it instead of returning an empty answer.
   */
  failure: Promise<unknown>;
};

export type StreamSource = {
  url?: string;
  title?: string;
};

export type GenerateObjectParams<T> = {
  messages: ConversationMessage[];
  model?: LanguageModel | string;
  schema: any; // Zod schema or JSON Schema
  reasoningEffort?: ReasoningEffort;
  temperature?: number;
  topP?: number;
  maxTokens?: number;
  abortSignal?: AbortSignal;
  onUsageData?: (usageData: UsageData) => Promise<void>;
  recordInHistory?: boolean;

  /**
   * Allow an agentic TOOL LOOP before the object is produced (investigate-then-answer): when > 1
   * and the conversation (or `tools`) carries functions, the model runs with those tools plus a
   * `submit_result` tool bound to `schema`, and the loop ends when it submits (or the step budget
   * runs out — an error). Provider-agnostic, so structured gates that must read the world first
   * (e.g. grep a repo) work on models with no server-side tool runtime. When absent (or ≤ 1),
   * generation is the plain single-shot object call.
   */
  maxToolCalls?: number;
  /** Extra tools for the tool loop, merged with the conversation's skill functions. */
  tools?: Function[];
  /** Tool-loop progress events (same shape as generateStream's). */
  onToolInvocation?: (evt: ToolInvocationProgressEvent) => void;
  /** The per-request seat — see `GenerateStreamParams.beforeRequest`; the single-shot call and every step of the tool loop pass through it. */
  beforeRequest?: (request: OutgoingRequest) => void;
  /** The per-result ceiling for the tool loop — see `GenerateStreamParams.toolResultCeiling`. */
  toolResultCeiling?: ToolResultCeiling;

  // OpenAI-specific
  serviceTier?: OpenAiServiceTier;
  /** @deprecated Ignored since 2026-09-22: every structured call goes through the model's own path. */
  backgroundMode?: boolean;
  /** @deprecated Ignored since 2026-09-22 (see `backgroundMode`). */
  maxBackgroundWaitMs?: number;
};

export type GenerateObjectResult<T> = {
  object: T;
  usage: UsageData;
  reasoning?: string;
  toolInvocations: ToolInvocationResult[];
  /**
   * The thinking level word the request that produced the object CARRIED (the tool loop's: its last step's) — read
   * from the provider package's own report of the body it sent, as the stream's `step-start` reports it; absent when
   * the body carried none.
   */
  carriedEffort?: string;
};

export type GenerateResponseResult = {
  text: string;
  reasoning?: string;
  sources: StreamSource[];
  usage: UsageData;
  toolInvocations: ToolInvocationResult[];
};

/**
 * A loop step as the usage mapper reads it — the fields of the SDK's `StepResult` it needs: the
 * step's own usage, its tool calls (id, name, input), its tool results (id, output — the bounded
 * output when the call's result was over the per-result ceiling) and the `tool-error` parts of
 * its content for a call that failed. Loose on purpose: the partial-usage path hands the mapper
 * placeholder steps carrying none of these.
 */
type UsageStep = {
  usage?: LanguageModelUsage;
  toolCalls?: Array<{ toolCallId?: string; toolName?: string; input?: unknown }>;
  toolResults?: Array<{ toolCallId?: string; output?: unknown }>;
  content?: Array<{ type?: string; toolCallId?: string; error?: unknown }>;
};

// ────────────────────────────────────────────────────────────────
// Default constants
// ────────────────────────────────────────────────────────────────

const DEFAULT_MODEL = 'gpt-4o' as TiktokenModel;
const DEFAULT_TOKEN_LIMIT = 50_000;

/**
 * Stop condition for `GenerateStreamParams.maxTotalTokens`: true once the completed steps'
 * cumulative total tokens reach `budget` — the loop stops scheduling further steps at that
 * boundary (the AI SDK `stopWhen` seam, alongside `stepCountIs`). Exported for tests.
 */
export function totalTokensReach(budget: number): (opts: { steps: Array<{ usage?: LanguageModelUsage }> }) => boolean {
  return ({ steps }) => {
    let total = 0;
    for (const step of steps) {
      total += step.usage?.totalTokens ?? (step.usage?.inputTokens ?? 0) + (step.usage?.outputTokens ?? 0);
    }
    return total >= budget;
  };
}

/**
 * The model a round of `generateStream` dispatches to, with what depends on it: the requested
 * model for every round until the refusal ladder moves a refused step one rung down.
 */
type DispatchRung = {
  model: LanguageModel;
  modelString: string;
  provider: string;
  providerOptions: Record<string, any>;
};

// ────────────────────────────────────────────────────────────────
// Conversation class
// ────────────────────────────────────────────────────────────────

export class Conversation {
  private tokenLimit: number;
  private history: MessageHistory;
  private systemMessages: ConversationMessage[] = [];
  /**
   * The skills' STABLE system blocks (the cached head): laid out ahead of every other system
   * message, whatever order the history was added in — see `buildAiSdkMessages`.
   */
  private readonly stableSystemBlocks = new Set<ConversationMessage>();
  private functions: Function[] = [];
  private messageModerators: MessageModerator[] = [];
  private logger: Logger;
  private params: ConversationParams;
  private skillsProcessed = false;
  private processingSkillsPromise: Promise<void> | null = null;
  // Invisible bounded retries for transient transport failures on EVERY LLM request this conversation
  // makes (each tool-loop step included) — see resolveModelInstance. The SDKs' own retries are disabled
  // (maxRetries: 0 at the streamText/generateObject call sites) so exactly one layer owns retrying.
  private transportRetry = new LlmTransportRetry();
  /** Tool results set aside whole (ToolResultOverflow) — shared across this conversation's calls so a later read finds an earlier set-aside. */
  private readonly setAsideToolResults = new Map<string, ToolResultRecord>();

  constructor(params: ConversationParams) {
    this.params = params;
    this.tokenLimit = params.limits?.tokenLimit ?? DEFAULT_TOKEN_LIMIT;
    this.history = new MessageHistory({
      maxMessages: params.limits?.maxMessagesInHistory,
      enforceMessageLimit: params.limits?.enforceLimits,
    });
    this.logger = new Logger({ name: params.name, logLevel: params.logLevel });
  }

  // ────────────────────────────────────────────────────────────
  // Public API
  // ────────────────────────────────────────────────────────────

  /**
   * Stream a text response from the model.
   *
   * Returns a `StreamResult` with async iterables for text and reasoning chunks,
   * plus promises that resolve when generation completes.
   *
   * ONE generation path per provider, at every effort and for every model id. Until 2026-09-22
   * OpenAI calls at high · xhigh · max effort — and every id carrying "pro" — were routed to a
   * polling transport that answered in one piece, asked for no reasoning summary, attached no
   * web-search tool and flattened image parts to text: a second, lesser product behind the same
   * setting (measured live on GPT-6 Sol and Astra: 80 reasoning pieces streamed at medium, none at
   * high). It was built (2026-01) because a pro model's long silent think "never returned" — and
   * the mechanism, measured live 2026-09-22, was ours: OpenAI keeps a silent stream alive with
   * `keepalive` events the SDK surfaces only as raw chunks, and the liveness guard counted mapped
   * parts only, so a legitimate think past the idle window was aborted as a dead connection. The
   * guard now hears the provider's keepalives (raw chunks ride the round's stream and are dropped
   * by the mapper), the polling transport is gone, and long runs stream like short ones: GPT-6
   * Astra at max streamed to a 272 s answer; GPT-6 Sol at max in ~60 s. (OpenAI's background
   * responses — https://developers.openai.com/api/docs/guides/background — remain the shape for
   * a run that must outlive one connection; nothing in the catalog needs it today.)
   */
  async generateStream(params: GenerateStreamParams): Promise<StreamResult> {
    return this.openTurn(params, 'streamed');
  }

  /**
   * The turn behind `generateStream` and `generateResponse`. A `streamed` turn is read by its
   * caller through `fullStream`. A `buffered` turn has no reader, so the library reads its one
   * round's stream itself, under the same idle check, and the answer's promises settle when that
   * read ends: with the answer, or empty when the stream failed in the middle of a read or went
   * silent (`generateResponse` then throws the failure that read met).
   */
  private async openTurn(params: GenerateStreamParams, read: 'streamed' | 'buffered'): Promise<StreamResult> {
    await this.ensureSkillsProcessed();

    const model = this.resolveModelInstance(params.model, params.onTransportRetry);
    const modelString = this.getModelString(params.model);
    const provider = routedProvider(params.model ?? this.params.defaultModel ?? DEFAULT_MODEL);

    this.logger.info({
      message: `generateStream`,
      obj: {
        model: modelString,
        provider,
        reasoningEffort: params.reasoningEffort,
        webSearch: params.webSearch,
        ...(this.params.webSearch === 'off' ? { webSearchVeto: 'off' } : {}),
      },
    });

    // Build messages for the AI SDK
    const built = this.buildAiSdkMessages(params.messages, provider);
    const messages = this.normalizeMessagesForProvider(provider, built.messages);

    // Build tools from skill functions + any extra tools. For providers
    // whose tool-result adapter strips image content (xAI — see
    // `buildAiSdkTools`' imageRedirect comment), pass a shared map that
    // lets `execute` stash images by toolCallId and `prepareStep` splice
    // them into a follow-up user message. Other providers skip this
    // machinery entirely.
    const needsUserMessageImageInjection = provider === 'xai';
    const pendingImageInjections = needsUserMessageImageInjection
      ? new Map<string, Array<TextPart | ImagePart | FilePart>>()
      : undefined;
    // The per-result ceiling's owner for this call, when the call sets one: it bounds every tool's
    // output below and offers the read door as one more function.
    const overflow = this.toolResultOverflow(params.toolResultCeiling);
    const allFunctions = [...this.functions, ...(params.tools ?? []), ...(overflow ? [overflow.readFunction()] : [])];
    // Ground truth for this call's tool outcomes (ok/error/timing), captured by the execute
    // wrapper — the SDK's step data can't distinguish a failed tool from a successful one.
    const capturedInvocations: ToolInvocationResult[] = [];
    // Calls the tool-call budget converted to jobs this loop (by tool-call id) — the settle part
    // of each carries its job so timeline consumers know the node's kind moved (§M.3 part 3).
    const convertedCalls = new Map<string, { jobId: string; title: string; deduped?: boolean }>();
    const tools = this.buildAiSdkTools(allFunctions, provider, {
      pendingImageInjections,
      onToolInvocation: params.onToolInvocation,
      recordInvocation: (r) => capturedInvocations.push(r),
      toolBudget: params.toolBudget,
      convertedCalls,
    });

    // Build provider options
    const providerOptions = this.buildProviderOptions(provider, params, modelString);

    // Include web search tools. For providers with true tool-use search
    // (Anthropic, OpenAI), always include so the model can autonomously
    // decide when to search.  For grounding-based providers (Google), only
    // include when the user explicitly requests search via the toggle. A
    // conversation built with `webSearch: 'off'` (the consumer's veto) attaches
    // none, for every provider.
    const webSearchTools = this.getWebSearchTools(provider, modelString, params.webSearch);

    // Provider-defined tools contributed by skills (e.g. Anthropic's native
    // text_editor / bash). Injected directly here — like webSearchTools —
    // rather than through buildAiSdkTools, since they are AI SDK provider
    // tools, not our `Function` shape.
    const skillProviderTools = this.getSkillProviderDefinedTools(provider, modelString);

    const unboundTools = { ...tools, ...webSearchTools, ...skillProviderTools };
    // Every in-process tool's output bounded at the one place the tool set is final — function
    // tools and a skill's provider-defined tools alike (ToolResultOverflow); then the tools tier's
    // cache breakpoint on the final set.
    const allTools = Conversation.applyAnthropicToolsTierCaching(
      provider,
      overflow ? overflow.wrapTools(unboundTools) : unboundTools
    );

    // Names of tools WE execute in-process (they carry an execute()) — the liveness guard
    // suspends its idle race while one of these is outstanding, because the SDK emits no
    // stream parts while awaiting local execution (see guardStreamLiveness). Provider
    // server-executed tools (e.g. Anthropic web_search) carry no execute and stay guarded.
    const locallyExecutedToolNames: ReadonlySet<string> = new Set(
      Object.entries(allTools)
        .filter(([, t]) => typeof (t as { execute?: unknown }).execute === 'function')
        .map(([name]) => name)
    );

    // When the user toggles search on, force the search tool on the FIRST step so the toggle has
    // a consistent "guarantee a search this turn" meaning across providers; from the second step
    // on the model returns to its default (auto) tool choice — `prepareStep` says so, since the
    // SDK otherwise carries a call-level toolChoice into every step (a client tool answered on
    // step 1 would have forced a second search on step 2).
    const webSearchToolChoice = this.getWebSearchToolChoice(provider, webSearchTools, params.webSearch);

    // Mid-call injected context (see GenerateStreamParams.drainInjectedContext): notes drained at a
    // step boundary are recorded here with the raw step-message count at drain time as their anchor,
    // then re-projected at that anchor on every subsequent step. Steps only append raw messages, so
    // the projection is deterministic and the prefix stays byte-stable between steps.
    const injectedContextSplices: Array<{ anchorIndex: number; message: ModelMessage }> = [];
    // The side utterance's queue + its pending framing (plans/FREE_AGENT.md §M.3 part 5): a line said
    // mid-round at the host's ask is yielded from here the moment it lands (raced beside the provider's
    // parts, boundary or not), and rides into the transcript at the next step — the ask as a user
    // message, the line as the agent's own, the continue instruction — ahead of anything that
    // boundary drains (the restart, cut and exit paths carry it the same way).
    const sideQueue = new StreamPartQueue();
    const pendingSideFramings: ModelMessage[] = [];
    const takeSideFramings = (): ModelMessage[] => pendingSideFramings.splice(0, pendingSideFramings.length);
    // Side asks that arrived while the transcript was OPEN on a server tool (R7 finding 9, at
    // prepareStep below): no request may carry a user block there — not the main step's, not a
    // side utterance's — so the ask waits for the next closed transcript (the boundary after the
    // server tool's result lands, or the exit continuation) and is said over that one.
    const heldSideAsks: DrainedInput[] = [];
    // The raw messages of the CURRENT round's latest step (what prepareStep was handed) — the
    // transcript a mid-text cut continues from (the aborted round's own response never settles).
    let latestStepMessages: ModelMessage[] = messages;
    // Whether that step's transcript is open on a server tool (set at prepareStep): the step that
    // runs a deferred search cannot be cut — its continuation would carry blocks behind the open
    // call, and only this step's response carries the search's result.
    let stepOpenOnServerTool = false;
    // The call's projection settings, made once for the call: every request it projects reads the
    // same ones, so the call's own tool-result budget is asked once and held here.
    const projection = {
      provider,
      tools: allTools,
      modelString,
      beforeRequest: params.beforeRequest,
      overflow,
      stableSystemBlocks: built.stableSystemBlocks,
      toolResultBudget: Conversation.heldToolResultBudget(params.toolResultTokenBudget),
    };

    // WHAT THIS TURN HANDS OVER AS ITS USE: the steps its calls finished, each kept as it finishes
    // (a round is a call, and so is a side request). The running sum after a step and the final
    // sum at the turn's end are both worked out from this one record, so a turn that ends early
    // (stopped by its caller, a later request refused, a stream that fails in the middle of a
    // read) still hands over the use of every step it finished, once. A step that was still in
    // flight states no use and is not counted.
    const finished = new FinishedSteps<UsageStep>();

    // Stream liveness guard (2026-07-10 hang, root-caused live): a stream's connection can die
    // SILENTLY — no error, no end, zero open sockets — and the SDK's fullStream iterator then
    // waits forever; no layer times out (transport retries only cover errors that surface). The
    // guard aborts the call when no stream part arrives within the idle window, turning an
    // invisible forever-hang into an honest, retryable failure.
    const livenessController = new AbortController();
    const combinedAbortSignal = params.abortSignal
      ? Conversation.anySignal([params.abortSignal, livenessController.signal])
      : livenessController.signal;

    // The hard input-cap guard and the caller's per-request seat run at every step's projection
    // (projectOutgoingStepMessages) — the first step included, and every step after it.

    // The model a round dispatches to. The requested model for every round of the call, until
    // the refusal ladder (params.refusalLadder) moves a refused step one rung down: from then
    // on the call's rounds run on that rung (its own provider options; the call's tools, tool
    // choice and stop conditions unchanged — the step is the same step).
    let rung: DispatchRung = { model, modelString, provider, providerOptions };

    // The error the round ended on, when it ended on one (a provider's 400, an abort) — the SDK
    // hands it to `onError` (and otherwise prints it with console.error); the buffered read
    // (`generateResponse`) throws it instead of returning an empty answer, so a refused request
    // is never read as "the model said nothing".
    let roundFailure: unknown;
    // Whether a step of this TURN has finished (set by the round loop below): the forced search
    // belongs to the turn's first step, so a continuation round (a cut, a length continuation,
    // an absorbed note) runs on the model's own tool choice, while a round restarted before any
    // step finished (the thinking-phase restart, a refused step on the ladder) is still the
    // first step and forces again.
    let turnHasFinishedStep = false;

    const startCall = (callMessages: ModelMessage[], roundSignal?: AbortSignal, callRung: DispatchRung = rung) => {
      const round = streamText({
        model: callRung.model,
        messages: callMessages,
        tools: Object.keys(allTools).length > 0 ? allTools : undefined,
        toolChoice: webSearchToolChoice,
        onError: this.streamErrorLine({ modelId: callRung.modelString, provider: callRung.provider }, (error) => {
          roundFailure = error;
        }),
        stopWhen: [
          stepCountIs(params.maxToolCalls ?? 50),
          ...(params.stopOnToolCalls ?? []).map((name) => hasToolCall(name)),
          ...(params.maxTotalTokens ? [totalTokensReach(params.maxTotalTokens)] : []),
          Conversation.turnComplete,
        ],
        // Retries are owned by LlmTransportRetry (the wrapped model) — disable the SDK's own layer so
        // budgets don't stack multiplicatively.
        maxRetries: 0,
        // The per-round signal exists for the thinking-phase restart (peekInjectedContext): it
        // aborts ONE round's call without touching the turn-level signal or the liveness guard.
        abortSignal: roundSignal ? Conversation.anySignal([combinedAbortSignal, roundSignal]) : combinedAbortSignal,
        // The provider's own liveness rides the stream as raw chunks: OpenAI sends `keepalive`
        // events through a long silent think (measured 2026-09-22 on a pro model: the first at 31 s,
        // no mapped part for 300 s), Anthropic its `ping`s. Without them the liveness guard read a
        // legitimate think as a dead connection and aborted it at the idle window — the "never
        // returned" that once justified a polling transport. The mapper drops them; only the
        // guard's idle timer sees them.
        includeRawChunks: true,
        providerOptions: callRung.providerOptions,
        prepareStep: async ({ messages: stepMessages, stepNumber, steps }) => {
          latestStepMessages = stepMessages;
          let next = stepMessages;
          // A boundary where the last assistant message is still OPEN on a server tool — the model
          // batched e.g. Anthropic web_search with a client tool, and the API stopped at the client
          // tool WITHOUT running the search — is not a boundary anything can ride. The API runs the
          // deferred server tool at the start of this request only if the follow-up carries nothing
          // but the client tool results; a user block after them ends the assistant turn, and the
          // unresolved server call fails the whole request ("`web_search` tool use with id … was
          // found without a corresponding `web_search_tool_result` block" — R7 finding 9, the
          // follow-up that killed the research turn; plans/FREE_AGENT.md §M.16 found (2), the nudge's
          // line asked over the same open transcript). Nothing is consumed here: the notes wait in
          // the caller's inbox, a side line's framing and a held side ask wait in theirs — all for
          // the next boundary (after the server tool's result has landed) or the exit absorption.
          const openServerTools = Conversation.openServerToolCallIds(stepMessages);
          stepOpenOnServerTool = openServerTools.length > 0;
          if (stepOpenOnServerTool) {
            this.logger.info({
              message: 'Mid-turn inputs wait: the assistant turn is still open on a server tool at this step boundary',
              obj: {
                openServerTools,
                inputsWaiting: params.peekInjectedContext?.(),
                sideFramingsWaiting: pendingSideFramings.length,
                sideAsksHeld: heldSideAsks.length,
              },
            });
          } else {
            // A side ask held at an open boundary is said now, over this closed transcript, ahead
            // of anything this boundary drains; its framing then rides with the others.
            for (const ask of heldSideAsks.splice(0, heldSideAsks.length)) {
              await sayAside(
                ask,
                this.projectOutgoingStepMessages(
                  Conversation.spliceInjectedContext(stepMessages, injectedContextSplices),
                  projection
                )
              );
            }
            for (const message of takeSideFramings()) {
              injectedContextSplices.push({ anchorIndex: stepMessages.length, message });
            }
            if (params.drainInjectedContext) {
              const drained = Conversation.drainTexts(params.drainInjectedContext);
              if (drained.length > 0) {
                // The inputs splice in as user messages: the step about to start takes them in,
                // and its own first words are what the person reads about them (the consumer's
                // acknowledgment window — no separate call precedes the step).
                for (const message of Conversation.inputMessages(drained)) {
                  injectedContextSplices.push({ anchorIndex: stepMessages.length, message });
                }
              }
            }
          }
          if (injectedContextSplices.length > 0) {
            next = Conversation.spliceInjectedContext(next, injectedContextSplices);
          }
          if (pendingImageInjections) {
            next = this.injectPendingImageUserMessages(next, pendingImageInjections).messages;
          }
          // Whether the screenshot shortening replaced anything is its own answer (it hands back the
          // very list it was given when it replaces nothing), handed on to the projection, which
          // owns what a shortened request leaves out.
          let shortened = false;
          if (this.params.toolImageRetention != null) {
            const kept = Conversation.pruneStaleToolImages(next, this.params.toolImageRetention);
            shortened = kept !== next;
            next = kept;
          }
          // The forced search is the turn's FIRST step's; every step after it runs on the model's
          // own tool choice (the SDK would otherwise carry the call-level forcing into each step).
          const firstStepOfTurn = stepNumber === 0 && !turnHasFinishedStep;
          return {
            messages: this.projectOutgoingStepMessages(next, {
              ...projection,
              stepNumber,
              previousRequestInputTokens: Conversation.lastStepInputTokens(steps),
              shortened,
            }),
            ...(webSearchToolChoice && !firstStepOfTurn ? { toolChoice: 'auto' as const } : {}),
          };
        },
        // The finished step joins the turn's record first. The running sum, where the caller asked
        // for one, is then worked out from the record and handed over: the sum and the count of
        // requests so far, with no list of steps. The stream waits for this hook, so it ends only
        // after the hand-over has returned.
        onStepFinish: async (step) => {
          call?.add(step);
          if (params.onPartialUsageData) {
            await params.onPartialUsageData(
              this.mapSdkUsage(
                finished.sum(),
                modelString,
                finished.steps().map(() => ({})),
                undefined,
                finished.byModel()
              )
            );
          }
        },
      });
      const call = finished.begin(callRung.modelString);
      // The call's stream has ended when the client library's own read of it to the end returns,
      // which it does at a close, a stop and a failure alike.
      call.endsWith(round.consumeStream());
      return round;
    };

    // Every round gets its own controller so the thinking-phase restart (peekInjectedContext)
    // can abort ONE round without ending the turn.
    let roundController = new AbortController();
    let liveResult: ReturnType<typeof startCall> | undefined;
    // The side utterance said over a transcript (plans/FREE_AGENT.md §M.3 part 5): one call over the
    // step's roster (nothing runnable on it) with the input's own ask; the line lands as ONE
    // `side-utterance` part and its framing rides
    // the next step (`pendingSideFramings`). The transcript must be CLOSED (no server tool open —
    // `openServerToolCallIds`); the callers own that check.
    const sayAside = async (ask: DrainedInput, transcript: ModelMessage[]): Promise<void> => {
      const line = await this.utter({
        model,
        provider,
        modelString,
        abortSignal: combinedAbortSignal,
        utteranceEffort: params.utteranceEffort,
        tools: allTools,
        transcript,
        inputs: [ask],
        finished,
      });
      if (!line) {
        return;
      }
      sideQueue.push({ type: 'side-utterance', text: line });
      pendingSideFramings.push(...Utterance.framing([ask], line));
      this.logger.info({ message: 'Side utterance said mid-round', obj: { chars: line.length } });
    };
    const startRound = (roundMessages: ModelMessage[], roundRung?: DispatchRung): ReturnType<typeof startCall> => {
      if (roundRung) {
        rung = roundRung;
      }
      roundController = new AbortController();
      const round = startCall(roundMessages, roundController.signal, rung);
      // The round's promises are read lazily, or never (a restarted or cut round's reject with
      // the abort) — no unhandled rejections from them.
      Promise.resolve(round.finishReason).catch(() => {});
      Promise.resolve((round as any).rawFinishReason).catch(() => {});
      Promise.resolve(round.response).catch(() => {});
      liveResult = round;
      latestStepMessages = roundMessages;
      return round;
    };
    // The first round starts NOW — for a buffered consumer (generateResponse reads the promises
    // without touching fullStream) and for a streaming call alike.
    const result = startRound(messages);

    // ── Boundary-note absorption (the steering hold) ──
    // A note that arrives DURING the final generation step never meets prepareStep (it only runs
    // when there is a NEXT step), so it used to fall through to the caller's settle path and come
    // back as a SECOND response after this one — out-of-order reading, two bands for one thought.
    // Instead, when the SDK's stream completes while the drain still holds notes, this continues
    // the SAME logical response: the finished call's transcript (raw step messages = original +
    // response messages, which is exactly what the splice anchors were recorded against) gets the
    // outstanding splices materialized, the notes append as user messages, and a follow-up call
    // streams into the same fullStream. Repeats until the drain is quiet at exit — one turn, one
    // response, ordered after everything it absorbed.
    const MAX_CONTINUATION_ROUNDS = 10;

    // Usage and tool invocations must cover ALL rounds as ONE logical response (downstream
    // recorders key/dedupe on the response message id — per-round reporting would drop every
    // round after the first). Deferred: resolved when the combined stream finishes.
    let resolveUsage!: (u: UsageData) => void;
    let rejectUsage!: (e: unknown) => void;
    const usagePromise = new Promise<UsageData>((res, rej) => {
      resolveUsage = res;
      rejectUsage = rej;
    });
    let resolveToolInvocations!: (t: ToolInvocationResult[]) => void;
    const toolInvocationsPromise = new Promise<ToolInvocationResult[]>((res) => {
      resolveToolInvocations = res;
    });
    const finalizeAcrossRounds = async () => {
      try {
        // The final sum waits for nothing but the calls' streams to end, and a stream ends only
        // after the hook at its last finished step has returned: so it is the sum of the whole
        // record, handed over once, after every running one.
        await finished.settled();
        const allSteps = finished.steps();
        const usage = this.mapSdkUsage(finished.sum(), modelString, allSteps, capturedInvocations, finished.byModel());
        if (params.onUsageData) {
          await params.onUsageData(usage);
        }
        resolveUsage(usage);
        resolveToolInvocations(
          await this.buildToolInvocationsPromise({ steps: Promise.resolve(allSteps) }, capturedInvocations)
        );
      } catch (error) {
        // A caller's usage callback that throws is said here; the turn's usage then reads as zeros.
        this.logger.error({
          message: 'The usage of a turn could not be handed over',
          error: error instanceof Error ? error : new Error(String(error)),
        });
        rejectUsage(error);
        resolveToolInvocations(capturedInvocations);
      }
    };

    // Finalization fires exactly once, from whichever path completes the call:
    // - streaming consumers (fullStream) finalize when the combined generator ends;
    // - buffered consumers (generateResponse awaits the promises without touching fullStream)
    //   finalize when the first round's stream has ended — boundary absorption doesn't apply to
    //   them (there is no live stream to hold open), and without this they'd deadlock on the
    //   deferred usage promise.
    let finalized = false;
    let generatorStarted = false;
    const finalizeOnce = () => {
      if (finalized) {
        return;
      }
      finalized = true;
      void finalizeAcrossRounds();
    };
    void finished.settled().then(() => {
      if (!generatorStarted) {
        finalizeOnce();
      }
    });

    // THE BUFFERED READ ENDS WHEN ITS STREAM ENDS. Nobody reads the combined stream for a buffered
    // consumer, so the library reads the round's stream to its end itself, under the same idle
    // check as a streamed read, and keeps the failure that read met: a stream that fails in the
    // middle of a read, or goes silent past the idle window, ends the read instead of leaving the
    // answer's promises waiting without end.
    const ownRead: Promise<{ failure?: unknown }> | undefined =
      read === 'buffered'
        ? (async () => {
            try {
              const parts = this.guardStreamLiveness(
                result.fullStream,
                livenessController,
                modelString,
                locallyExecutedToolNames
              );
              for await (const part of parts) {
                void part;
              }
              return {};
            } catch (failure) {
              return { failure };
            }
          })()
        : undefined;
    /** A part of the answer, read at the stream's end: empty when the buffered read of the stream failed. */
    const atTheEnd = <T>(empty: T, answer: () => Promise<T>): Promise<T> =>
      ownRead ? ownRead.then(({ failure }) => (failure === undefined ? answer() : empty)) : answer();

    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const self = this;
    const combinedSdkStream = (async function* () {
      generatorStarted = true;
      let currentMessages = messages;
      let rounds = 0;
      // TURN-scoped (2026-07-29 lost-response fix): once ANY round has streamed user-material
      // (text shown, or a tool side effect begun), no later round may restart — including
      // CONTINUATION rounds after exit-note absorption. This was round-scoped before, so a
      // continuation round reset it and could restart AFTER the answer had already streamed;
      // the restarted round's tool call then made the saver's position-based split file the
      // entire streamed answer as a timeline reasoning node and persist content=''.
      let turnMaterial = false;
      // Output-limit continuations used this turn (bounded — a runaway generator must still
      // terminate). Distinct from `rounds`: note absorption and length continuation are
      // different budgets.
      let lengthContinuations = 0;
      // The refusal ladder's record for this call (params.refusalLadder): every model that
      // refused a step, in the order tried — the requested model first. Never re-sent to.
      const refusalDeclined: string[] = [];
      // The step budget's clocks (plans/FREE_AGENT.md §M.2, §M.3 part 2b, §M.16): N is the round's
      // one number (no longer a clock on any tool call — DECISIONS 630); a note that lands while
      // text streams gets N for the generation to finish on its own, then the cut at the next
      // paragraph break; past N + the grace (the deadline) at the next boundary of any kind; past
      // the window at the next word boundary — never mid-word, never inside a code fence (CutBoundary).
      const softBudgetMs = ToolBudget.softBudgetMs();
      // The side utterance (part 5): the host's ask, raced beside every provider part while a round is
      // consumed; the line is asked for over the round's latest transcript and lands as ONE part.
      let sideWake: Promise<DrainedInput> | undefined;
      let sideInFlight = false;
      const sideLine = async (ask: DrainedInput): Promise<void> => {
        const transcript = self.projectOutgoingStepMessages(
          Conversation.spliceInjectedContext(latestStepMessages, injectedContextSplices),
          projection
        );
        // The round's transcript is open on a server tool (the step running a deferred search):
        // a user block behind the open call fails the request, the side utterance's included — the
        // ask is held for the next closed transcript (prepareStep, or the exit continuation).
        const openServerTools = Conversation.openServerToolCallIds(transcript);
        if (openServerTools.length > 0) {
          heldSideAsks.push(ask);
          self.logger.info({
            message:
              'Side utterance held: the assistant turn is open on a server tool — asked at the next closed transcript',
            obj: { openServerTools, held: heldSideAsks.length },
          });
          return;
        }
        await sayAside(ask, transcript);
      };
      // The first round: already running (started with the call).
      let current: ReturnType<typeof startCall> = result;
      try {
        while (true) {
          // ── One round, consumed part by part ──
          // Each part is raced against the input wake (a note landing mid-thinking restarts the
          // round at once; a note landing mid-text arms the cut clock), the cut deadline, and the
          // side utterance's door. `turnMaterial` flips at the first user-material part: tool
          // parts BEFORE the restart check (input streaming means execution is imminent — never
          // abort into a side effect), text AFTER it (the first text-delta hasn't been yielded yet,
          // so restarting right at it shows nothing).
          let restartRequested = false;
          let cutRequested = false;
          // The current step's streamed text (a cut continues from it) and the finished step's.
          let stepText = '';
          let finishedStepText = '';
          // Inside a text run with no tool part since it began — the only window a cut may fire in.
          let streamingText = false;
          // The moment a note was seen waiting while text streamed — the cut clock's origin.
          let noteSeenAt: number | undefined;
          // The cut clock's next phase edge (N, the deadline, the window's end), armed while a note
          // waits; the boundary scanner of the current step's text — where the cut may land (§M.16).
          let cutClock: Promise<void> | undefined;
          let boundary = new CutBoundary();
          // A restart the wake asked for, pending the grace: the SDK executes a tool inside its
          // own transform BEFORE the call's parts reach this reader, so a note that lands during a
          // fast tool's first milliseconds wakes the loop with the tool part still buffered —
          // never abort into that side effect. The next part (if one is already there) decides;
          // the grace, if none is, restarts.
          let restartGrace: Promise<void> | undefined;
          // The round's terminal step-finish, held until the round's disposition is decided: a
          // continuation must land its joiner INSIDE the finished step's text (before the commit),
          // and a cut round has no step-finish of its own.
          let heldFinish: any;
          // The current step carried a tool part (a call began, ran, or settled): the step is
          // user-material whatever it finished on — a refusal after it is never re-run.
          let stepTool = false;
          // Between steps (after a step-finish, or before the round's first part).
          let atBoundary = true;
          const iterator = self
            .guardStreamLiveness(current.fullStream, livenessController, rung.modelString, locallyExecutedToolNames)
            [Symbol.asyncIterator]();
          let pendingNext: Promise<IteratorResult<any>> | undefined;
          let wake: Promise<void> | undefined;
          const restartEligible = () =>
            !turnMaterial &&
            !!params.peekInjectedContext &&
            !!params.drainInjectedContext &&
            rounds < MAX_CONTINUATION_ROUNDS &&
            !combinedAbortSignal.aborted;
          const cutEligible = () =>
            streamingText &&
            !stepOpenOnServerTool &&
            params.interjection !== 'after-generation' &&
            !!params.absorbExitNotes &&
            !!params.peekInjectedContext &&
            !!params.drainInjectedContext &&
            rounds < MAX_CONTINUATION_ROUNDS &&
            !combinedAbortSignal.aborted;
          const abortRound = (why: 'restart' | 'cut') => {
            if (why === 'restart') {
              restartRequested = true;
            } else {
              cutRequested = true;
            }
            roundController.abort();
            void Promise.resolve(iterator.return?.(undefined)).catch(() => undefined);
          };
          try {
            while (true) {
              if (!pendingNext) {
                pendingNext = iterator.next();
                pendingNext.catch(() => undefined);
              }
              const racers: Promise<'part' | 'input' | 'cut' | 'restart' | 'side' | 'side-part'>[] = [
                pendingNext.then(() => 'part' as const),
              ];
              if (params.sideUtterance) {
                sideWake ??= params.sideUtterance();
                racers.push(sideWake.then(() => 'side' as const));
                racers.push(sideQueue.wait().then(() => 'side-part' as const));
              }
              if (
                params.inputArrived &&
                ((restartEligible() && !restartGrace) || (cutEligible() && noteSeenAt === undefined))
              ) {
                wake ??= params.inputArrived();
                racers.push(wake.then(() => 'input' as const));
              }
              if (restartGrace) {
                racers.push(restartGrace.then(() => 'restart' as const));
              }
              if (noteSeenAt !== undefined && streamingText && cutEligible()) {
                // The cut clock's next edge (N, the deadline, the window's end): at it the text so
                // far may already rest on a boundary the new phase allows — asked with no part in
                // flight, so a stream at rest is cut the moment the phase turns.
                const edge = Conversation.nextCutEdge(noteSeenAt, softBudgetMs, Date.now());
                if (edge !== undefined) {
                  cutClock ??= Conversation.sleep(edge - Date.now());
                  racers.push(cutClock.then(() => 'cut' as const));
                }
              }
              const won = await Promise.race(racers);
              if (won === 'side-part') {
                for (const queued of sideQueue.take()) {
                  yield queued;
                }
                continue;
              }
              if (won === 'side') {
                const ask = await sideWake!;
                sideWake = undefined;
                if (!sideInFlight && !combinedAbortSignal.aborted) {
                  sideInFlight = true;
                  void sideLine(ask)
                    .catch((error) =>
                      self.logger.warn({
                        message: 'The side utterance failed',
                        obj: {
                          error: ProviderFailureLine.mark(error, {
                            modelId: rung.modelString,
                            provider: rung.provider,
                          }),
                        },
                      })
                    )
                    .finally(() => {
                      sideInFlight = false;
                    });
                }
                continue;
              }
              if (won === 'input') {
                wake = undefined;
                if (!params.peekInjectedContext?.()) {
                  continue; // drained meanwhile (a boundary took it)
                }
                if (restartEligible()) {
                  restartGrace ??= Conversation.sleep(Conversation.RESTART_GRACE_MS);
                  continue;
                }
                if (cutEligible()) {
                  noteSeenAt ??= Date.now();
                }
                continue;
              }
              if (won === 'restart') {
                restartGrace = undefined;
                if (restartEligible() && params.peekInjectedContext!()) {
                  abortRound('restart');
                  break;
                }
                continue;
              }
              if (won === 'cut') {
                cutClock = undefined;
                if (
                  cutEligible() &&
                  noteSeenAt !== undefined &&
                  boundary.split('', Conversation.cutKinds(Date.now() - noteSeenAt, softBudgetMs)) >= 0
                ) {
                  abortRound('cut');
                  break;
                }
                continue;
              }
              const step = await pendingNext;
              pendingNext = undefined;
              if (step.done) {
                break;
              }
              const part = step.value;
              const partType = (part as { type?: string }).type;
              if (heldFinish && partType !== 'finish') {
                // A step followed the held step-finish after all (a provider-deferred server tool);
                // the stream's own terminal `finish` part is not a step and releases nothing.
                yield heldFinish;
                heldFinish = undefined;
              }
              if (partType === 'tool-input-start' || partType === 'tool-call' || partType === 'tool-result') {
                turnMaterial = true;
                stepTool = true;
                streamingText = false;
                noteSeenAt = undefined;
                cutClock = undefined;
              }
              if (restartEligible() && params.peekInjectedContext!()) {
                abortRound('restart');
                break;
              }
              if (partType === 'text-delta') {
                turnMaterial = true;
                streamingText = true;
                const delta = String(part.delta ?? part.text ?? part.textDelta ?? '');
                if (noteSeenAt === undefined && cutEligible() && params.peekInjectedContext!()) {
                  noteSeenAt = Date.now();
                }
                // The cut lands only where the text rests (§M.16): the scanner sees every delta
                // (its fence state is line-grained) with the kinds this moment allows — a paragraph
                // break past N, any boundary past the deadline, a word boundary past the window —
                // and answers where in the delta the text so far first ends at one. The text up to
                // it is shown; the tail past it is dropped for the continuation to say again.
                const splitAt = boundary.split(
                  delta,
                  noteSeenAt === undefined || !cutEligible()
                    ? CutBoundary.NONE
                    : Conversation.cutKinds(Date.now() - noteSeenAt, softBudgetMs)
                );
                if (splitAt >= 0) {
                  const shown = delta.slice(0, splitAt);
                  if (shown.length > 0) {
                    stepText += shown;
                    yield { type: 'text-delta', delta: shown };
                  }
                  atBoundary = false;
                  abortRound('cut');
                  break;
                }
                stepText += delta;
              }
              if (partType === 'finish-step') {
                streamingText = false;
                noteSeenAt = undefined;
                cutClock = undefined;
                boundary = new CutBoundary();
                finishedStepText = stepText;
                stepText = '';
                atBoundary = true;
                const reason = String(part.finishReason?.unified ?? part.finishReason ?? '');
                // A refused step (the ladder's case) is not a finished step of the turn — its
                // re-run on the next rung is still the first step.
                turnHasFinishedStep = turnHasFinishedStep || reason !== 'content-filter';
                if (reason !== 'tool-calls') {
                  // A refused step that produced nothing is the ladder's case (decided below, once
                  // the round ends); the tool flag rides the held part so that decision sees it.
                  heldFinish = stepTool ? { ...part, stepTool: true } : part;
                  stepTool = false;
                  continue;
                }
                stepTool = false;
                yield part;
                continue;
              }
              atBoundary = false;
              yield part;
            }
          } catch (error) {
            if (!restartRequested && !cutRequested) {
              throw error;
            }
            // The abort WE fired surfacing through the stream — swallowed; the restart / cut below
            // owns the round.
          }
          if (restartRequested) {
            // Nothing user-material streamed: re-plan the SAME response with the notes in hand —
            // one reshaped answer instead of a composed answer with the note's answer appended.
            // The aborted round finished no step, so it adds nothing to the turn's record of
            // finished steps; its stream has ended, which is all the final sum waits for.
            // Close any reasoning block the abort cut mid-stream: without this, downstream
            // consumers never see the discarded round's reasoning-end and merge its thinking
            // into the restarted round's (one run-together reasoningSteps entry).
            yield { type: 'reasoning-end' };
            const drained = Conversation.drainTexts(params.drainInjectedContext!);
            let nextMessages = [...currentMessages];
            if (injectedContextSplices.length > 0) {
              // Splices projected by the aborted round's prepareStep — materialize them once
              // (anchors were recorded against this raw shape), same as the continuation path.
              nextMessages = Conversation.spliceInjectedContext(nextMessages, injectedContextSplices);
              injectedContextSplices.length = 0;
            }
            nextMessages = [...nextMessages, ...takeSideFramings(), ...Conversation.inputMessages(drained)];
            self.logger.info({
              message: 'Restarting thinking-phase round with mid-turn notes',
              obj: { noteCount: drained.length, round: rounds + 1 },
            });
            current = startRound(nextMessages);
            currentMessages = nextMessages;
            rounds++;
            continue;
          }
          if (cutRequested) {
            // The mid-text cut (part 2b): the text so far is committed exactly as a finished
            // round's — the joiner inside it, then a step-finish — and the SAME response continues
            // from the transcript the step was running on plus that text, with the notes spliced.
            if (stepText.length > 0) {
              // The joiner completes the paragraph break the cut text may already carry part of —
              // the continuation that follows is its own paragraph.
              const trailingNewlines = /\n*$/.exec(stepText)![0].length;
              if (trailingNewlines < 2) {
                yield { type: 'text-delta', delta: '\n'.repeat(2 - trailingNewlines) };
              }
            }
            yield { type: 'finish-step', finishReason: 'stop' };
            const drained = Conversation.drainTexts(params.drainInjectedContext!);
            let nextMessages = [...latestStepMessages];
            if (injectedContextSplices.length > 0) {
              nextMessages = Conversation.spliceInjectedContext(nextMessages, injectedContextSplices);
              injectedContextSplices.length = 0;
            }
            if (stepText.trim().length > 0) {
              nextMessages = [...nextMessages, { role: 'assistant', content: stepText.trimEnd() } as ModelMessage];
            }
            nextMessages = [...nextMessages, ...takeSideFramings(), ...Conversation.inputMessages(drained)];
            self.logger.info({
              message: 'Cut the streaming round for mid-turn notes — the text so far committed, continuing',
              obj: { noteCount: drained.length, round: rounds + 1, textChars: stepText.length },
            });
            current = startRound(nextMessages);
            currentMessages = nextMessages;
            rounds++;
            continue;
          }
          // A round cut off by the OUTPUT LIMIT ('length') is not an answer — it stops
          // mid-sentence. Continue the same response automatically (bounded): resend the
          // transcript incl. the partial assistant message plus a continue instruction, and
          // join with NO separator so the text flows on from where it stopped. The user never
          // sees a truncated reply; if the bound is exhausted, the partial persists honestly
          // and the client's manual Continue affordance remains the fallback.
          const heldReason = heldFinish
            ? String(heldFinish.finishReason?.unified ?? heldFinish.finishReason ?? '')
            : '';
          // THE REFUSAL LADDER (params.refusalLadder): the provider refused the step and the step
          // produced NOTHING — no text was shown, no tool ran — so nothing the user saw is lost by
          // running it again. The ladder names the next rung; the SAME transcript the refused step
          // was sent (prior steps' tool calls and results included — the tool never re-runs; the
          // mid-turn notes drained at that boundary materialized once, as the cut path does) goes to
          // that model, and the response stays one response: the refused attempt yields no
          // step-finish, a `model-rerun` part records the switch. A model that declined this step
          // is never sent it again — a ladder answering one of them is treated as having nothing
          // below. Nothing below = the refusal surfaces as it stands, the step-finish carrying the
          // models that declined.
          if (
            heldFinish &&
            !combinedAbortSignal.aborted &&
            !finalized &&
            heldReason === 'content-filter' &&
            !heldFinish.stepTool &&
            finishedStepText.trim().length === 0 &&
            params.refusalLadder
          ) {
            refusalDeclined.push(rung.modelString);
            const refused = self.refusedStep(heldFinish, rung, refusalDeclined);
            const next = params.refusalLadder(refused);
            const nextModelString = next === undefined ? undefined : self.getModelString(next);
            if (next !== undefined && nextModelString !== undefined && !refusalDeclined.includes(nextModelString)) {
              const nextRung = self.dispatchRung(next, params);
              heldFinish = undefined;
              yield {
                type: 'model-rerun',
                reason: 'refusal',
                from: rung.modelString,
                to: nextRung.modelString,
                // The rung's provider, for reading its steps' request bodies (mapFullStream); not forwarded.
                provider: nextRung.provider,
                declined: [...refusalDeclined],
              };
              let nextMessages = [...latestStepMessages];
              if (injectedContextSplices.length > 0) {
                nextMessages = Conversation.spliceInjectedContext(nextMessages, injectedContextSplices);
                injectedContextSplices.length = 0;
              }
              self.logger.warn({
                message: 'Provider refused the step — re-running it on the next rung of the refusal ladder',
                obj: {
                  from: rung.modelString,
                  to: nextRung.modelString,
                  declined: [...refusalDeclined],
                  rawFinishReason: refused.rawFinishReason,
                  category: refused.category,
                },
              });
              current = startRound(nextMessages, nextRung);
              currentMessages = nextMessages;
              continue;
            }
            self.logger.error({
              message: 'Provider refused the step and the refusal ladder has nothing below — surfacing the refusal',
              obj: {
                declined: [...refusalDeclined],
                rawFinishReason: refused.rawFinishReason,
                category: refused.category,
              },
            });
            if (refusalDeclined.length > 1) {
              heldFinish = { ...heldFinish, declined: [...refusalDeclined] };
            }
          }
          if (
            heldFinish &&
            !combinedAbortSignal.aborted &&
            !finalized &&
            lengthContinuations < 2 &&
            heldReason === 'length'
          ) {
            yield heldFinish;
            heldFinish = undefined;
            lengthContinuations++;
            const responseMessages = (await current.response).messages as ModelMessage[];
            let nextMessages = [...currentMessages, ...responseMessages];
            if (injectedContextSplices.length > 0) {
              nextMessages = Conversation.spliceInjectedContext(nextMessages, injectedContextSplices);
              injectedContextSplices.length = 0;
            }
            nextMessages = [
              ...nextMessages,
              {
                role: 'user',
                content:
                  'Your previous message was cut off by the output limit. Continue EXACTLY where it left off — no preamble, no repetition, no restarted sentences; resume mid-sentence if needed, preserving any open markdown or code structure.',
              } as ModelMessage,
            ];
            self.logger.warn({
              message: 'Round finished at the output limit — auto-continuing the response',
              obj: { lengthContinuations, round: rounds + 1 },
            });
            current = startRound(nextMessages);
            currentMessages = nextMessages;
            rounds++;
            continue;
          }
          const release = function* () {
            if (heldFinish) {
              const part = heldFinish;
              heldFinish = undefined;
              yield part;
            }
          };
          if (combinedAbortSignal.aborted || !params.absorbExitNotes || !params.drainInjectedContext || finalized) {
            yield* release();
            break;
          }
          if (rounds >= MAX_CONTINUATION_ROUNDS) {
            // Don't drain what we can't absorb — the caller's settle reconciliation owns the rest.
            self.logger.warn({
              message: 'Boundary-note absorption hit the continuation cap; leaving remaining notes to settle',
              obj: { rounds },
            });
            yield* release();
            break;
          }
          // The finished round's transcript, read BEFORE the drain (the drain is destructive): a
          // response paused on a server tool (`pause_turn` — the provider stopped its server-side
          // loop with a server call still open) cannot take a note after it either — the user block
          // would end the turn and the request would fail on the unresolved server call, exactly as at
          // a step boundary. Those notes stay for the caller's settle path, which re-raises them.
          let responseMessages: ModelMessage[];
          try {
            responseMessages = (await current.response).messages as ModelMessage[];
          } catch {
            // The round settled no response (it errored or was aborted): nothing to continue from.
            yield* release();
            break;
          }
          const openServerTools = Conversation.openServerToolCallIds(responseMessages);
          if (openServerTools.length > 0) {
            self.logger.warn({
              message:
                'Boundary-note absorption skipped: the response is paused on a server tool; leaving notes to settle',
              obj: { openServerTools, rounds },
            });
            yield* release();
            break;
          }
          const drained = Conversation.drainTexts(params.drainInjectedContext);
          if (drained.length === 0) {
            yield* release();
            break;
          }
          // The continuation's prose is a new paragraph, not a run-on of the draft's last
          // sentence: the joiner rides the finished step's text, ahead of its commit (consumers
          // join consecutive text-deltas with nothing in between).
          if (finishedStepText.length > 0 && !finishedStepText.endsWith('\n\n')) {
            yield { type: 'text-delta', delta: '\n\n' };
          }
          yield* release();
          let nextMessages = [...currentMessages, ...responseMessages];
          if (injectedContextSplices.length > 0) {
            // Mid-loop splices were projected per step, never stored — materialize them into the
            // transcript once (the anchors were recorded against exactly this raw shape), then
            // clear so the follow-up call's prepareStep doesn't re-project them at stale anchors.
            nextMessages = Conversation.spliceInjectedContext(nextMessages, injectedContextSplices);
            injectedContextSplices.length = 0;
          }
          // A side ask held at an open boundary: this transcript is closed (checked above) — said
          // here, ahead of the inputs, its framing riding with theirs.
          for (const ask of heldSideAsks.splice(0, heldSideAsks.length)) {
            await sayAside(ask, self.projectOutgoingStepMessages(nextMessages, projection));
          }
          nextMessages = [...nextMessages, ...takeSideFramings(), ...Conversation.inputMessages(drained)];
          self.logger.info({
            message: 'Absorbing boundary notes into the same response',
            obj: { noteCount: drained.length, round: rounds + 1 },
          });
          current = startRound(nextMessages);
          currentMessages = nextMessages;
          rounds++;
        }
      } finally {
        if (heldSideAsks.length > 0) {
          // The turn ended before a closed transcript came: a nudge's ask with nothing to say it over.
          self.logger.info({
            message: 'Side asks held to the end of the turn were dropped (no closed transcript to ask over)',
            obj: { dropped: heldSideAsks.length },
          });
          heldSideAsks.length = 0;
        }
        finalizeOnce();
      }
    })();

    // IMPORTANT: We must NOT eagerly evaluate result.text, result.reasoning,
    // or result.sources here. In AI SDK v6, these getters trigger internal
    // stream consumers that compete with result.fullStream for the same
    // underlying data. Eager evaluation causes text/reasoning from later
    // tool-call steps to be consumed by the promise path instead of
    // fullStream, resulting in missing content on the streaming path.
    //
    // Instead, we use lazy helpers that only start consuming when the
    // promise is actually awaited (i.e. in generateResponse). The catch
    // handlers still prevent unhandled rejections on abort.

    // Lazy promise factories — only trigger AI SDK stream consumption on access. They read from
    // liveResult (the newest continuation round) so post-completion consumers — e.g. the sources
    // fallback that runs after the combined stream ends — see the final round's data.
    const lazySafeText = () =>
      Promise.resolve(liveResult?.text ?? '')
        // OpenAI web-search output embeds PUA-delimited citation-marker runs in the
        // text itself; strip them at this egress so buffered consumers (generateResponse)
        // see the same clean text the streaming egress emits — see OpenAiCitationMarkers.
        .then((t: string) => (provider === 'openai' ? OpenAiCitationMarkers.strip(t) : t))
        .catch((err) => {
          this.logger.error({ message: 'Error resolving text from stream', obj: { error: err?.message ?? err } });
          return '';
        });
    const lazySafeReasoning = () =>
      Promise.resolve(liveResult?.reasoning ?? [])
        .then((parts: ReasoningOutput[]) =>
          parts
            ? parts
                .filter((part) => part.type === 'reasoning')
                .map((part) => part.text)
                .join('')
            : ''
        )
        .catch(() => '');
    const lazySafeSources = () =>
      (provider === 'openai'
        ? // OpenAI's sources are its searches' pages and its answer's citations, admitted once
          // per page in arrival order — the buffered read runs the streaming egress's rule over the
          // round's every step's content (see mapFullStream's tool-result and source branches; the
          // SDK's `content` alone is the LAST step's, and a house tool called between a search and
          // the answer makes a second step), so it is the list the stream carried for the round.
          Promise.resolve(liveResult?.steps ?? []).then(
            (steps: ReadonlyArray<{ content: readonly unknown[] }>): StreamSource[] =>
              OpenAiCitationMarkers.sourcesOfRound((steps ?? []).flatMap((step) => step.content ?? []))
          )
        : Promise.resolve(liveResult?.sources ?? []).then((s: LanguageModelV3Source[]) =>
            (s ?? []).map((source) => ({
              url: source.sourceType === 'url' ? source.url : undefined,
              title: source.sourceType === 'url' ? source.title : undefined,
            }))
          )
      ).catch(() => [] as StreamSource[]);

    const safeUsage = usagePromise.catch(
      () =>
        ({
          model: modelString,
          initialRequestTokenUsage: {
            inputTokens: 0,
            cachedInputTokens: 0,
            cacheWriteTokens: 0,
            reasoningTokens: 0,
            outputTokens: 0,
            totalTokens: 0,
          },
          initialRequestCostUsd: { inputUsd: 0, cachedInputUsd: 0, reasoningUsd: 0, outputUsd: 0, totalUsd: 0 },
          totalTokenUsage: {
            inputTokens: 0,
            cachedInputTokens: 0,
            cacheWriteTokens: 0,
            reasoningTokens: 0,
            outputTokens: 0,
            totalTokens: 0,
          },
          totalCostUsd: { inputUsd: 0, cachedInputUsd: 0, reasoningUsd: 0, outputUsd: 0, totalUsd: 0 },
          totalRequestsToAssistant: 0,
          callsPerTool: {},
          totalToolCalls: 0,
        }) as UsageData
    );
    const safeToolInvocations = toolInvocationsPromise.catch(() => [] as ToolInvocationResult[]);

    // Cache for lazy promises — ensures each getter returns the same promise
    let _textPromise: Promise<string> | undefined;
    let _reasoningPromise: Promise<string> | undefined;
    let _sourcesPromise: Promise<StreamSource[]> | undefined;

    return {
      // OpenAI's Responses text embeds PUA-delimited citation-marker runs when web
      // search runs; every text egress of this result is stripped at the same owner
      // (OpenAiCitationMarkers) so no read path leaks them.
      textStream: !result
        ? (async function* () {})()
        : provider === 'openai'
          ? OpenAiCitationMarkers.stripStream(result.textStream)
          : result.textStream,
      reasoningStream: (async function* () {
        // Reasoning is available via the promise after generation completes.
        // For real-time streaming, use fullStream instead.
      })(),
      // Liveness is guarded per round INSIDE the combined stream (each continuation call gets its
      // own guarded iteration; one idle window spans them via the shared controller).
      fullStream: this.mapFullStream(combinedSdkStream, provider, modelString, convertedCalls),
      // Lazy getters: only start consuming the AI SDK stream when accessed.
      // This prevents dual-consumption when the caller uses fullStream instead.
      get text() {
        return (_textPromise ??= atTheEnd('', lazySafeText));
      },
      get reasoning() {
        return (_reasoningPromise ??= atTheEnd('', lazySafeReasoning));
      },
      get sources() {
        return (_sourcesPromise ??= atTheEnd([] as StreamSource[], lazySafeSources));
      },
      usage: safeUsage,
      toolInvocations: safeToolInvocations,
      // Read after the text settles (the same lazy read — never a second consumer of the stream).
      // The failure a buffered read of the stream met itself comes first: the client library's
      // error callback hears only a failure that arrives as a part of the stream.
      get failure() {
        return (_textPromise ??= atTheEnd('', lazySafeText)).then(async () => (await ownRead)?.failure ?? roundFailure);
      },
    };
  }

  /**
   * Generate a strongly-typed structured object from the model.
   *
   * This is promise-based (not streaming-first) to guarantee the
   * type contract. Reasoning is available on the result after completion.
   *
   * One path per provider (the polling transport for pro models and high efforts is gone —
   * see generateStream).
   */
  async generateObject<T>(params: GenerateObjectParams<T>): Promise<GenerateObjectResult<T>> {
    await this.ensureSkillsProcessed();

    const model = this.resolveModelInstance(params.model);
    const modelString = this.getModelString(params.model);
    const provider = routedProvider(params.model ?? this.params.defaultModel ?? DEFAULT_MODEL);

    const built = this.buildAiSdkMessages(params.messages, provider);
    const messages = this.normalizeMessagesForProvider(provider, built.messages);

    // Schema normalization. Strict-mode rewriting (every property required) is an OpenAI
    // Structured Outputs requirement ONLY — other providers get the schema as authored.
    // Forcing all-required on Anthropic makes models serialize nested objects as JSON STRINGS
    // (observed on claude-fable-5: `patch` arrived double-encoded, reading as an empty plan).
    const isZod = this.isZodSchema(params.schema);
    const normalizedSchema = isZod
      ? params.schema
      : jsonSchema(provider === 'openai' ? this.strictifyJsonSchema(params.schema) : params.schema);

    // Investigate-then-answer: when the call allows a tool budget and tools exist, run an agentic
    // loop that ends with a `submit_result` call bound to the schema. Plain single-shot object
    // generation (no tools) cannot serve gates that must read the world first — and unlike
    // OpenAI's hosted-tool background mode, this works on every provider.
    const loopFunctions = [...this.functions, ...(params.tools ?? [])];
    if ((params.maxToolCalls ?? 0) > 1 && loopFunctions.length > 0) {
      return this.generateObjectViaToolLoop<T>(params, {
        model,
        modelString,
        provider,
        messages,
        stableSystemBlocks: built.stableSystemBlocks,
        loopFunctions,
        normalizedSchema,
      });
    }

    // Liveness ceiling (see guardStreamLiveness): a non-streaming call whose connection dies
    // silently wedges its single await forever — bound it and hand the failure to retry handling.
    const objectTimeoutMs = Number(process.env.CONVERSATION_OBJECT_TIMEOUT_MS || 600_000);
    const objectSignals = [AbortSignal.timeout(objectTimeoutMs), ...(params.abortSignal ? [params.abortSignal] : [])];

    // Loud pre-dispatch failure when a hard-capped model's input would overflow (see
    // assertInputWithinModelCap).
    this.assertInputWithinModelCap(messages, modelString);
    // The caller's per-request seat (GenerateStreamParams.beforeRequest): the one request this call sends.
    params.beforeRequest?.({ messages, modelString, provider, stepNumber: 0 });

    // THE STRUCTURED OUTPUT MODE IS THE HOUSE'S DECISION (AnthropicStructuredOutputRules, read by
    // buildProviderOptions): the JSON schema the adapter will gate on — a Zod schema's conversion, a JSON
    // schema as authored, resolved the way `generateObject` resolves it for the provider — rides with the
    // provider options so the mode is said from the API's documented limits on every object request,
    // never left to the adapter's 'auto' (which demotes any schema past its own 10 optional properties
    // to its json tool, silently; 3.0.13x under the ^3.0.138 floor).
    const responseSchema = await asSchema(normalizedSchema).jsonSchema;

    // What the client library raises ABOVE the transport leaves through here: an answer that was
    // not the object becomes the library's typed error, by finish reason (typeObjectFailure —
    // nothing re-issued, nothing repaired through the model); every error is marked for log lines.
    const result = await aiGenerateObject({
      model,
      messages,
      schema: normalizedSchema,
      // Retries are owned by LlmTransportRetry (the wrapped model) — disable the SDK's own layer.
      maxRetries: 0,
      abortSignal: Conversation.anySignal(objectSignals),
      maxOutputTokens: params.maxTokens,
      temperature: params.temperature,
      topP: params.topP,
      providerOptions: this.buildProviderOptions(provider, { ...params, responseSchema }, modelString),
      experimental_repairText: (async ({ text }) => {
        const cleaned = String(text ?? '')
          .trim()
          .replace(/^```(?:json)?/i, '')
          .replace(/```$/, '');
        try {
          JSON.parse(cleaned);
          return cleaned;
        } catch {
          return null;
        }
      }) as RepairTextFunction,
    }).catch(async (error: unknown) => {
      // A request that ran to its end but whose answer was not the object states its use on the
      // client library's error: that use is handed over, once, before the typed error. A usage
      // callback that throws here is said in the log and never hides the request's failure.
      if (params.onUsageData && NoObjectGeneratedError.isInstance(error) && error.usage) {
        await params.onUsageData(this.processAiSdkUsage({ usage: error.usage }, modelString)).catch((handOverError) =>
          this.logger.error({
            message: 'The usage of an object request could not be handed over',
            error: handOverError instanceof Error ? handOverError : new Error(String(handOverError)),
          })
        );
      }
      throw ProviderFailureLine.mark(this.typeObjectFailure(error, { params, modelString, provider }), {
        modelId: modelString,
        provider,
      });
    });

    // Record in history
    if (params.recordInHistory !== false) {
      try {
        const toRecord = typeof result?.object === 'object' ? JSON.stringify(result.object) : '';
        if (toRecord) {
          this.addAssistantMessagesToHistory([toRecord]);
        }
      } catch {
        /* ignore */
      }
    }

    const usage = this.processAiSdkUsage(result, modelString);

    if (params.onUsageData) {
      await params.onUsageData(usage);
    }

    // Extract reasoning if available
    const reasoning = this.extractReasoningFromResult(result);
    const carriedEffort = RequestedEffort.carried(provider, result?.request?.body);

    return {
      object: (result?.object ?? {}) as T,
      usage,
      reasoning: reasoning || undefined,
      toolInvocations: [],
      ...(carriedEffort !== undefined ? { carriedEffort } : {}),
    };
  }

  /**
   * The investigate-then-answer object path (see `GenerateObjectParams.maxToolCalls`): an agentic
   * streamed tool loop (`streamText`) over the conversation's tools plus a `submit_result` tool
   * whose input IS the requested schema. The loop stops when the model submits (or the step budget runs out —
   * an error, surfaced to the caller's retry handling). The submitted input arrives validated:
   * the SDK enforces the tool's inputSchema before `execute` runs.
   */
  private async generateObjectViaToolLoop<T>(
    params: GenerateObjectParams<T>,
    args: {
      model: LanguageModel;
      modelString: string;
      provider: string;
      messages: ModelMessage[];
      /** The cached head's size in system messages (`buildAiSdkMessages`). */
      stableSystemBlocks: number;
      loopFunctions: Function[];
      normalizedSchema: unknown;
    }
  ): Promise<GenerateObjectResult<T>> {
    if (this.isZodSchema(params.schema)) {
      // The submit tool rides the Function shape (JSON-schema parameters). Extend when a caller
      // actually needs Zod here; a silent partial conversion would be worse than a clear error.
      throw new Error('generateObject with maxToolCalls requires a JSON schema (Zod is not supported on this path).');
    }

    let submitted: T | undefined;
    const submitFunction: Function = {
      definition: {
        name: 'submit_result',
        description:
          'Submit the FINAL structured result. Call exactly once, when your investigation is complete — it ends the loop.',
        // Same provider split as the direct path: strict-mode rewriting is OpenAI-only — and the
        // rewritten schema is DECLARED strict (the one tool here whose schema is written for strict
        // mode; every other tool is non-strict — see ToolStrictness).
        ...(args.provider === 'openai'
          ? { parameters: this.strictifyJsonSchema(params.schema), strict: true }
          : { parameters: params.schema }),
      },
      call: async (input: unknown) => {
        submitted = input as T;
        return 'Result recorded.';
      },
    };

    const capturedInvocations: ToolInvocationResult[] = [];
    const overflow = this.toolResultOverflow(params.toolResultCeiling);
    const loopTools = this.buildAiSdkTools(
      [...args.loopFunctions, submitFunction, ...(overflow ? [overflow.readFunction()] : [])],
      args.provider,
      {
        onToolInvocation: params.onToolInvocation,
        recordInvocation: (r) => capturedInvocations.push(r),
      }
    );
    // Every in-process tool's output bounded at the one place the loop's tool set is final; then
    // the tools tier's cache breakpoint on the final set.
    const tools = Conversation.applyAnthropicToolsTierCaching(
      args.provider,
      overflow ? overflow.wrapTools(loopTools) : loopTools
    );

    // The submit contract rides a system message — inserted at the END of the LEADING system
    // block (messages arrive system-first for Anthropic/Google, which reject system messages
    // after user/assistant turns).
    const contract: ModelMessage = {
      role: 'system',
      content:
        'Use the available tools to investigate as needed. When you have everything required, call ' +
        '`submit_result` exactly once with the final structured result — that submission is your answer; ' +
        'any prose you produce is discarded.',
    };
    let leadingSystemCount = 0;
    while (leadingSystemCount < args.messages.length && args.messages[leadingSystemCount].role === 'system') {
      leadingSystemCount++;
    }
    const loopMessages = [
      ...args.messages.slice(0, leadingSystemCount),
      contract,
      ...args.messages.slice(leadingSystemCount),
    ];

    // Liveness ceiling (see guardStreamLiveness): generous — investigation loops legitimately run
    // long — but bounded, so a silently dead connection can't wedge the loop forever.
    const loopTimeoutMs = Number(process.env.CONVERSATION_TOOL_LOOP_TIMEOUT_MS || 1_200_000);
    const loopSignals = [AbortSignal.timeout(loopTimeoutMs), ...(params.abortSignal ? [params.abortSignal] : [])];
    const loopAbortSignal = Conversation.anySignal(loopSignals);

    // The hard input-cap guard and the caller's per-request seat run at every step's projection.

    // Streamed call shape: the previous non-streaming `generateText` held each step's whole
    // response server-side until completion — a large step (e.g. a fresh review context on a
    // big model) took minutes before the FIRST response byte and died on undici's Headers
    // Timeout, burning the transport retry budget (observed live: 5-min stall → Headers
    // Timeout). Streaming returns headers at first byte, retiring that failure class; loop
    // semantics (stopWhen, tool execution, the submit contract) are unchanged.
    //
    // WHAT THE LOOP HANDS OVER AS ITS USE: the steps it finished, each kept as it finishes, summed
    // and handed over ONCE: at the loop's clean end, or before it throws. A loop that ends early
    // (its caller stops it, a later request is refused, a later step's stream breaks off) still
    // reports the use of every step it finished; a step still in flight states no use.
    const finished = new FinishedSteps<UsageStep>();
    const handOverUse = async (): Promise<UsageData> => {
      const usage = this.processAiSdkUsage({ usage: finished.sum() }, args.modelString);
      if (params.onUsageData) {
        await params.onUsageData(usage);
      }
      return usage;
    };
    const result = streamText({
      model: args.model,
      messages: loopMessages,
      onError: this.streamErrorLine({ modelId: args.modelString, provider: args.provider }),
      onStepFinish: (step) => call?.add(step),
      tools,
      stopWhen: [stepCountIs(params.maxToolCalls ?? 50), hasToolCall('submit_result')],
      // Retries are owned by LlmTransportRetry (the wrapped model) — disable the SDK's own layer.
      maxRetries: 0,
      abortSignal: loopAbortSignal,
      maxOutputTokens: params.maxTokens ?? Conversation.defaultMaxOutputTokens(args.provider, args.modelString),
      temperature: params.temperature,
      topP: params.topP,
      providerOptions: this.buildProviderOptions(args.provider, params, args.modelString),
      // The shared per-step projection — most importantly the Anthropic cache breakpoints.
      // Without this every step re-sent the entire accumulated context (gather context +
      // all prior tool results) at full input price: review-shaped gates measured 0% cache
      // reads, the dominant cost of a dev-skill implement leg.
      prepareStep: ({ messages: stepMessages, stepNumber, steps }) => ({
        messages: this.projectOutgoingStepMessages(stepMessages, {
          provider: args.provider,
          tools,
          modelString: args.modelString,
          stepNumber,
          previousRequestInputTokens: Conversation.lastStepInputTokens(steps),
          beforeRequest: params.beforeRequest,
          overflow,
          stableSystemBlocks: args.stableSystemBlocks,
        }),
      }),
    });

    const call = finished.begin(args.modelString);
    call.endsWith(result.consumeStream());

    // Drain the stream. `streamText` never rejects — terminal failures arrive as `error`
    // parts (same contract the writer loop's mapFullStream handles), so rethrow them here
    // to preserve the non-streaming shape's error/retry semantics for callers.
    try {
      for await (const part of result.fullStream) {
        if (part.type === 'error') {
          throw Conversation.streamFailure((part as { error?: unknown }).error, {
            modelId: args.modelString,
            provider: args.provider,
          });
        }
        if (part.type === 'abort') {
          // The non-streaming shape rejected with the signal's reason (timeout/caller abort) —
          // keep that visible instead of falling through to a bogus "no submit_result" error.
          const reason = loopAbortSignal.aborted ? loopAbortSignal.reason : undefined;
          throw reason instanceof Error ? reason : new Error('generateObject tool loop aborted');
        }
      }
    } catch (error) {
      // The loop ended early: the use of the steps it finished is handed over before the throw.
      // A usage callback that throws here is said in the log and never hides the loop's failure.
      await handOverUse().catch((handOverError) =>
        this.logger.error({
          message: 'The usage of an object request could not be handed over',
          error: handOverError instanceof Error ? handOverError : new Error(String(handOverError)),
        })
      );
      throw error;
    }
    const [steps, reasoningParts] = await Promise.all([result.steps, result.reasoning]);

    const usage = await handOverUse();

    if (submitted === undefined) {
      throw new Error(
        `No object generated: the model finished the tool loop without calling submit_result (steps: ${steps?.length ?? 0}).`
      );
    }

    if (params.recordInHistory !== false) {
      try {
        this.addAssistantMessagesToHistory([JSON.stringify(submitted)]);
      } catch {
        /* ignore */
      }
    }

    const carriedEffort = RequestedEffort.carried(args.provider, steps?.[steps.length - 1]?.request?.body);
    return {
      object: submitted,
      usage,
      reasoning: this.extractReasoningFromResult({ reasoning: reasoningParts }) || undefined,
      toolInvocations: capturedInvocations,
      ...(carriedEffort !== undefined ? { carriedEffort } : {}),
    };
  }

  /**
   * Non-streaming convenience: generates a text response and waits for completion. A round that
   * ended on an error with no answer — the provider refused the request (its 400 and clause), the
   * call was aborted — THROWS that error, as the streaming egress and the polling path do; an
   * empty answer is only ever what the model said. A stream that fails in the middle of a read,
   * or goes silent past the idle window, ends the read the same way: the use of the steps that
   * finished is handed over, then that failure is thrown.
   */
  async generateResponse(params: GenerateStreamParams): Promise<GenerateResponseResult> {
    const stream = await this.openTurn(params, 'buffered');
    const [text, reasoning, sources, usage, toolInvocations, failure] = await Promise.all([
      stream.text,
      stream.reasoning,
      stream.sources,
      stream.usage,
      stream.toolInvocations,
      stream.failure,
    ]);
    if (failure !== undefined && !text) {
      throw Conversation.streamFailure(failure, {
        modelId: this.getModelString(params.model),
        provider: routedProvider(params.model ?? this.params.defaultModel ?? DEFAULT_MODEL),
      });
    }
    return { text, reasoning: reasoning || undefined, sources, usage, toolInvocations };
  }

  // ────────────────────────────────────────────────────────────
  // History management (public, for callers like ThoughtConversation)
  // ────────────────────────────────────────────────────────────

  addSystemMessagesToHistory(messages: string[], unshift = false) {
    const formatted: ConversationMessage[] = messages.map((m) => ({ role: 'system' as const, content: m }));
    this.addMessagesToHistory(formatted, unshift);
  }

  addAssistantMessagesToHistory(messages: string[], unshift = false) {
    const formatted: ConversationMessage[] = messages.map((m) => ({ role: 'assistant' as const, content: m }));
    this.addMessagesToHistory(formatted, unshift);
  }

  addUserMessagesToHistory(messages: string[], unshift = false) {
    const formatted: ConversationMessage[] = messages.map((m) => ({ role: 'user' as const, content: m }));
    this.addMessagesToHistory(formatted, unshift);
  }

  addMessagesToHistory(messages: ConversationMessage[], unshift = false) {
    // Convert to the format MessageHistory expects (ChatCompletionMessageParam-like)
    const historyMessages = messages.map((m) => {
      if (typeof m === 'string') {
        return { role: 'user' as const, content: m };
      }
      return m;
    });

    const systemMsgs = historyMessages.filter((m) => m.role === 'system');

    if (unshift) {
      this.history.getMessages().unshift(...(historyMessages as any[]));
      this.history.prune();
      this.systemMessages.unshift(...systemMsgs);
    } else {
      this.history.push(historyMessages as any[]);
      this.systemMessages.push(...systemMsgs);
    }
  }

  // ────────────────────────────────────────────────────────────
  // Skill system
  // ────────────────────────────────────────────────────────────

  private async ensureSkillsProcessed(): Promise<void> {
    if (this.skillsProcessed) {
      return;
    }
    if (this.processingSkillsPromise) {
      return this.processingSkillsPromise;
    }

    this.processingSkillsPromise = this.processSkills();
    try {
      await this.processingSkillsPromise;
      this.skillsProcessed = true;
    } catch (error) {
      this.logger.error({ message: 'Error processing skills', obj: { error } });
      this.processingSkillsPromise = null;
      throw error;
    }
  }

  private async processSkills(): Promise<void> {
    if (!this.params.skills || this.params.skills.length === 0) {
      return;
    }

    for (const skill of this.params.skills) {
      const skillName = skill.getName();
      const heading = `The following are instructions from the ${skillName} skill:\n`;

      // System messages: by segments when the skill declares them (the stable-first layout —
      // see `systemBlocksBySegment`), else one stable block.
      if (skill.getSystemMessageSegments) {
        const segments = await Promise.resolve(skill.getSystemMessageSegments());
        for (const block of Conversation.systemBlocksBySegment(heading, segments)) {
          this.addSkillSystemBlock(block.text, block.stable);
        }
      } else {
        const rawSystem = await Promise.resolve(skill.getSystemMessages());
        const sysArr = Array.isArray(rawSystem) ? rawSystem : rawSystem ? [rawSystem] : [];
        const trimmed = sysArr.map((s) => String(s ?? '').trim()).filter(Boolean);
        if (trimmed.length > 0) {
          this.addSkillSystemBlock(`${heading}${trimmed.join('. ')}`, true);
        }
      }

      // Functions
      const skillFunctions = skill.getFunctions();
      this.functions.push(...skillFunctions);

      // Function instructions
      let functionInstructions = `The following are instructions from functions in the ${skillName} skill:`;
      let hasInstructions = false;
      for (const f of skillFunctions) {
        if (f.instructions && f.instructions.length > 0) {
          hasInstructions = true;
          const paragraph = f.instructions.join('. ');
          functionInstructions += ` ${f.definition.name}: ${paragraph}.`;
        }
      }
      if (hasInstructions) {
        this.addSkillSystemBlock(functionInstructions, true);
      }

      // Message moderators
      this.messageModerators.push(...skill.getMessageModerators());
    }
  }

  /** One of a skill's system blocks into the history, remembered as the head's when it is stable. */
  private addSkillSystemBlock(text: string, stable: boolean): void {
    const block: ConversationMessage = { role: 'system', content: text };
    this.addMessagesToHistory([block]);
    if (stable) {
      this.stableSystemBlocks.add(block);
    }
  }

  /**
   * A segmented skill's system blocks (the stable-first layout). The segments' texts, concatenated
   * in order, are the one message the skill renders, trimmed at its ends as every skill's message
   * is; the STABLE segments join into one block under the skill's heading, and each VOLATILE
   * segment is a block of its own, verbatim. A skill with no stable text puts its heading on its
   * first volatile block. Nothing is added and nothing is dropped: the blocks' texts, less the
   * heading, are the message's bytes — regrouped by stability, never reworded. A whitespace-only
   * segment rides into the block that follows it (a provider rejects a text block with no text).
   */
  private static systemBlocksBySegment(
    heading: string,
    segments: SystemMessageSegment[]
  ): Array<{ text: string; stable: boolean }> {
    const texts = segments.map((segment) => String(segment.text ?? ''));
    const whole = texts.join('');
    const lead = whole.length - whole.trimStart().length;
    const trail = whole.trimEnd().length;
    const kept: Array<{ text: string; stable: boolean }> = [];
    let offset = 0;
    let carried = '';
    for (let index = 0; index < texts.length; index++) {
      const text = texts[index];
      const start = Math.max(offset, lead);
      const end = Math.min(offset + text.length, trail);
      offset += text.length;
      const slice = end > start ? whole.slice(start, end) : '';
      if (!slice) {
        continue;
      }
      if (!slice.trim()) {
        carried += slice;
        continue;
      }
      kept.push({ text: carried + slice, stable: segments[index].stable });
      carried = '';
    }
    const stable = kept
      .filter((segment) => segment.stable)
      .map((segment) => segment.text)
      .join('');
    const volatile = kept.filter((segment) => !segment.stable).map((segment) => segment.text);
    const blocks: Array<{ text: string; stable: boolean }> = [];
    if (stable) {
      blocks.push({ text: `${heading}${stable}`, stable: true });
    }
    for (let index = 0; index < volatile.length; index++) {
      blocks.push({ text: `${!stable && index === 0 ? heading : ''}${volatile[index]}`, stable: false });
    }
    return blocks;
  }

  // ────────────────────────────────────────────────────────────
  // AI SDK message building
  // ────────────────────────────────────────────────────────────

  /**
   * Normalize the assembled message list into a shape every provider accepts.
   *
   * 1. Google and Anthropic require all system messages at the beginning of the
   *    conversation (Anthropic's converter rejects non-leading system messages
   *    outright — and callers legitimately mix them in, e.g. a flow's system
   *    preludes appended after recorded conversation history). Reorder so system
   *    messages come first, preserving relative order within each group.
   * 2. Skill-driven utility calls (topic grouping, thought summaries, markdown
   *    extraction) pass `messages: []` — the whole task lives in skill system
   *    messages. Anthropic (and Google) reject a request with no conversation
   *    turns ("messages: at least one message is required"), so when the list
   *    contains no user/assistant turns, append a minimal kickoff user turn.
   *    Applied uniformly across providers so prompt assembly has one shape.
   */
  private normalizeMessagesForProvider(provider: string, built: ModelMessage[]): ModelMessage[] {
    let messages = built;

    if (provider === 'google' || provider === 'anthropic') {
      const system = messages.filter((m) => m.role === 'system');
      const nonSystem = messages.filter((m) => m.role !== 'system');
      messages = [...system, ...nonSystem];
    }

    if (!messages.some((m) => m.role === 'user' || m.role === 'assistant')) {
      messages = [...messages, { role: 'user', content: 'Proceed with the task defined in the system prompt.' }];
    }

    return messages;
  }

  /**
   * THE STABLE-FIRST LAYOUT. The skills' stable system blocks (the cached head: instructions, conduct,
   * function instructions — `stableSystemBlocks`) come first, in skill order; then everything else
   * in the order it was added — the history's own system blocks (a caller's summaries and
   * preludes), the skills' volatile blocks (a document, an index, a tree, a per-user line), the
   * transcript — and the call's messages last. Providers that hoist system messages to the prompt's
   * head keep this relative order, so the head's cache breakpoint lands on the last stable block
   * (`applyAnthropicPromptCaching`) and a volatile change rewrites only what follows it. Returns
   * the head's size beside the messages: the breakpoint builder counts system messages to it.
   *
   * `provider` is the provider the messages are handed to: it decides the form a file part takes (`SdkContentParts`).
   */
  private buildAiSdkMessages(
    callMessages: ConversationMessage[],
    provider: string
  ): {
    messages: ModelMessage[];
    stableSystemBlocks: number;
  } {
    const head: ModelMessage[] = [];
    const result: ModelMessage[] = [];

    // Add history messages — the stable skill blocks to the head, the rest in order
    for (const msg of this.history.getMessages()) {
      const built = this.toModelMessage(msg as unknown as Record<string, unknown>, provider);
      if (built) {
        (this.stableSystemBlocks.has(msg as unknown as ConversationMessage) ? head : result).push(built);
      }
    }

    // Add call messages
    for (const msg of callMessages) {
      if (typeof msg === 'string') {
        if (msg.trim()) {
          result.push({ role: 'user', content: msg });
        }
        continue;
      }
      const built = this.toModelMessage(msg as unknown as Record<string, unknown>, provider);
      if (built) {
        result.push(built);
      }
    }

    return { messages: [...head, ...result], stableSystemBlocks: head.length };
  }

  /**
   * Map a loose ConversationMessage-shape to a Vercel AI SDK ModelMessage,
   * preserving structured content (text + image + file parts) for user/assistant
   * roles. System messages are flattened to string since the SDK only accepts
   * string content there.
   *
   * Returns `undefined` for empty messages — callers skip those to avoid sending
   * empty content to providers that reject it.
   */
  private toModelMessage(msg: Record<string, unknown>, provider: string): ModelMessage | undefined {
    const rawRole = String(msg.role ?? 'user');
    const role = (rawRole === 'system' ? 'system' : rawRole === 'assistant' ? 'assistant' : 'user') as
      | 'system'
      | 'user'
      | 'assistant';
    const rawContent = msg.content;

    // System messages: the SDK only accepts string content here.
    if (role === 'system') {
      const text = this.flattenContentToText(rawContent);
      return text.trim() ? ({ role, content: text } as ModelMessage) : undefined;
    }

    // Structured content: keep image / file parts alongside text.
    if (Array.isArray(rawContent)) {
      const parts = SdkContentParts.toUserContentParts(rawContent, provider);
      if (parts.length > 0) {
        return { role, content: parts } as ModelMessage;
      }
      // Array produced no mappable parts — fall through to string handling.
    }

    const text = this.flattenContentToText(rawContent);
    return text.trim() ? ({ role, content: text } as ModelMessage) : undefined;
  }

  private flattenContentToText(content: unknown): string {
    if (typeof content === 'string') {
      return content;
    }
    if (Array.isArray(content)) {
      return content
        .map((p: unknown) => {
          if (typeof p === 'string') {
            return p;
          }
          if (p && typeof p === 'object' && (p as { type?: unknown }).type === 'text') {
            return String((p as { text?: unknown }).text ?? '');
          }
          return '';
        })
        .join('\n');
    }
    return '';
  }

  // ────────────────────────────────────────────────────────────
  // AI SDK tool building
  // ────────────────────────────────────────────────────────────

  /**
   * Build the AI SDK tool set from our `Function` array, wiring in the
   * multimodal tool-result plumbing and (optionally) an xAI-style image
   * redirect: when a tool returns image parts and the provider's adapter can't
   * carry images inside a `role:'tool'` message, the images are stashed in
   * `pendingImageInjections` keyed by toolCallId and a text-only tool result
   * is sent back. A `prepareStep` callback on `streamText` then splices those
   * images into a synthetic `role:'user'` message right after the tool
   * message, so the model sees them via the well-tested user-content path.
   */
  private buildAiSdkTools(
    functions: Function[],
    /** The provider the tools are handed to — it decides what each tool says about strict mode. */
    provider: string,
    options?: {
      pendingImageInjections?: Map<string, Array<TextPart | ImagePart | FilePart>>;
      onToolInvocation?: (evt: ToolInvocationProgressEvent) => void;
      /**
       * Ground-truth capture of each invocation's outcome (same result object the 'finished'
       * event carries) — `buildToolInvocationsPromise` prefers these over rows fabricated from
       * SDK steps, which have no failure signal.
       */
      recordInvocation?: (result: ToolInvocationResult) => void;
      /** The tool-call budget's host (see `GenerateStreamParams.toolBudget`); absent = unbudgeted calls. */
      toolBudget?: ToolBudgetHost;
      /** Calls converted to jobs this loop, by tool-call id — read by `mapFullStream` at the settle part. */
      convertedCalls?: Map<string, { jobId: string; title: string; deduped?: boolean }>;
    }
  ): ToolSet {
    const tools: ToolSet = {};
    const pendingImageInjections = options?.pendingImageInjections;
    const onToolInvocation = options?.onToolInvocation;
    const recordInvocation = options?.recordInvocation;
    const toolBudget = options?.toolBudget;
    const convertedCalls = options?.convertedCalls;
    const imageRedirectEnabled = !!pendingImageInjections;

    // Sentinel for tool returns that produced multimodal content parts.
    // The execute() function must return a "bare" result (the SDK treats
    // non-string returns as JSON payloads), and the structured
    // `ToolResultOutput` shape is only respected when it comes out of the
    // `toModelOutput` hook (see ai/dist/index.js `createToolModelOutput`:
    // when `toModelOutput` is absent, the SDK wraps output as
    // `{type: 'json', value: toJSONValue(output)}` — i.e. our careful
    // `{type:'content', value: [...image-data...]}` would get re-wrapped
    // inside a json payload and the model would see only metadata).
    // Solution: resolve content parts eagerly inside execute(), stash them
    // on a sentinel, and let toModelOutput project them into the SDK's
    // ToolResultOutput shape for the provider adapter.
    const MULTIMODAL_SENTINEL = MULTIMODAL_TOOL_RESULT;
    const debugToolResults = !!process.env.CONVERSATION_DEBUG_TOOL_RESULTS;
    const logger = this.logger;

    for (const f of functions) {
      const def = f.definition;
      if (!def?.name) {
        continue;
      }
      const parameters = this.normalizeToolParameters(def.parameters);
      tools[def.name] = {
        description: def.description,
        // A budgeted executor offers the model the `task` label on every tool (the work's plain-
        // English name — the job's, should the call be one); an unbudgeted one sends the schema untouched.
        inputSchema: jsonSchema(toolBudget ? ToolBudget.withTaskParameter(parameters) : parameters),
        // Optional properties stay optional: OpenAI reads a tool that states nothing as strict and
        // force-fills every optional property (see ToolStrictness).
        ...ToolStrictness.statementFor(provider, def),
        execute: async (rawArgs: any, executionOptions: { toolCallId: string }) => {
          const toolStartedAt = new Date();
          // The `task` label is the harness's, never the tool's: split off before anything reads
          // the arguments (the timeline detail, the dedupe key, the tool itself, the record).
          const { args, task } = toolBudget ? ToolBudget.splitTask(rawArgs) : { args: rawArgs, task: undefined };
          const timelineDetail = await this.resolveToolTimelineDetail(def.name, args);
          onToolInvocation?.({
            type: 'started',
            id: executionOptions.toolCallId,
            name: def.name,
            startedAt: toolStartedAt,
            input: args,
            detail: timelineDetail,
          });
          let result: unknown;
          try {
            if (toolBudget) {
              // The class rule (plans/DECISIONS.md 630): a kind-declared call is handed to the
              // host as a job at its start and the model reads the typed hand-off as this call's
              // result, so the loop reaches its next step boundary — where the next input drains
              // — while the job runs on (never cancelled by the yield, §2.3 #1); every other call
              // is awaited whole and its own result is what the model reads.
              const outcome = await new ToolBudget({
                host: toolBudget,
                fn: f,
                toolCallId: executionOptions.toolCallId,
                input: args,
                ...(task ? { task } : {}),
                detail: typeof timelineDetail === 'string' ? timelineDetail : timelineDetail?.text,
              }).run();
              if (outcome.kind === 'converted') {
                const converted = {
                  jobId: outcome.jobId,
                  title: outcome.title,
                  ...(outcome.deduped ? { deduped: true } : {}),
                };
                convertedCalls?.set(executionOptions.toolCallId, converted);
                const convertedInvocation: ToolInvocationResult = {
                  id: executionOptions.toolCallId,
                  name: def.name,
                  startedAt: toolStartedAt,
                  finishedAt: new Date(),
                  input: args,
                  ok: true,
                  data: outcome.text,
                  converted,
                };
                recordInvocation?.(convertedInvocation);
                onToolInvocation?.({ type: 'finished', result: convertedInvocation });
                return outcome.text;
              }
              result = outcome.result;
            } else {
              result = await f.call(args);
            }
          } catch (toolError) {
            const failedInvocation: ToolInvocationResult = {
              id: executionOptions.toolCallId,
              name: def.name,
              startedAt: toolStartedAt,
              finishedAt: new Date(),
              input: args,
              ok: false,
              error: {
                message: toolError instanceof Error ? toolError.message : String(toolError),
                stack: toolError instanceof Error ? toolError.stack : undefined,
              },
            };
            recordInvocation?.(failedInvocation);
            onToolInvocation?.({ type: 'finished', result: failedInvocation });
            throw toolError;
          }
          // Outcome-aware relabel: the result can rename the call's timeline node (e.g. a
          // refused edit renders as deferred) and/or declare it settled-failed (`ok: false`).
          // Carried on the invocation so the flow lane's tool-progress events and recorded
          // invocations see the same outcome mapFullStream surfaces on the streaming path.
          // Best-effort — never let it break a tool call.
          let outcome: { name?: string; detail?: string | ToolTimelineDetail; ok?: boolean } | undefined;
          if (f.getTimelineOutcome) {
            try {
              const resolved = await f.getTimelineOutcome(args, result);
              if (resolved && (resolved.name || resolved.detail || resolved.ok === false)) {
                outcome = resolved;
              }
            } catch {
              // outcome is best-effort
            }
          }
          const okInvocation: ToolInvocationResult = {
            id: executionOptions.toolCallId,
            name: def.name,
            startedAt: toolStartedAt,
            finishedAt: new Date(),
            input: args,
            ok: true,
            data: result,
            ...(outcome ? { outcome } : {}),
          };
          recordInvocation?.(okInvocation);
          onToolInvocation?.({ type: 'finished', result: okInvocation });
          if (typeof result === 'undefined') {
            return { result: 'Function executed successfully' };
          }
          // If the tool returned OpenAI-shape content parts (directly or via a
          // `ChatCompletionMessageParamFactory` like `getFiles`), stash them
          // on a sentinel object that `toModelOutput` will unwrap. Tools
          // returning primitives / plain JSON objects are unaffected.
          const contentParts = await SdkContentParts.extractContentPartsFromToolReturn(result);
          if (!contentParts || contentParts.length === 0) {
            return result;
          }
          const toolResultParts = SdkContentParts.toToolResultContentParts(contentParts, provider);

          // xAI-style redirect: when the provider adapter can't transport
          // image content inside a tool result (xAI collapses `type: 'content'`
          // to JSON.stringify in its chat-completions adapter — see
          // node_modules/@ai-sdk/xai/dist/index.js ~line 134), peel the image
          // parts off into `pendingImageInjections`. A `prepareStep` hook on
          // `streamText` splices them into a synthetic user message right
          // after this tool's result, so the model sees the image through the
          // user-content path (which xAI handles correctly). Non-image parts
          // stay in the tool result so the tool-call/result pairing is intact.
          if (imageRedirectEnabled) {
            const textOnlyParts = toolResultParts.filter((p) => p.type === 'text');
            const hasImages = textOnlyParts.length !== toolResultParts.length;
            if (hasImages) {
              pendingImageInjections!.set(
                executionOptions.toolCallId,
                SdkContentParts.toUserContentParts(contentParts, provider)
              );
              const placeholderParts = [
                ...textOnlyParts,
                {
                  type: 'text' as const,
                  text: 'The file content has been attached as a user message immediately following this tool result. Read the image(s) there to answer.',
                },
              ];
              return { [MULTIMODAL_SENTINEL]: placeholderParts };
            }
          }

          return { [MULTIMODAL_SENTINEL]: toolResultParts };
        },
        toModelOutput: ({ output }: { output: unknown }) => {
          // Sentinel path: execute() resolved content parts; project them
          // into a structured multimodal ToolResultOutput.
          if (output && typeof output === 'object' && MULTIMODAL_SENTINEL in (output as object)) {
            const sdkParts = (output as Record<symbol, unknown>)[MULTIMODAL_SENTINEL] as ReturnType<
              typeof SdkContentParts.toToolResultContentParts
            >;
            if (debugToolResults) {
              logger.info({
                message: `tool-result multimodal payload`,
                obj: {
                  toolName: def.name,
                  parts: sdkParts.map((p) => {
                    if (p.type === 'image-data') {
                      return { type: p.type, mediaType: p.mediaType, bytes: p.data.length };
                    }
                    if (p.type === 'image-url') {
                      return { type: p.type, url: p.url };
                    }
                    if (p.type === 'file-data') {
                      return { type: p.type, mediaType: p.mediaType, bytes: p.data.length };
                    }
                    return { type: p.type, textLength: p.text?.length ?? 0 };
                  }),
                },
              });
            }
            return { type: 'content', value: sdkParts };
          }
          // Default path: preserve the SDK's historical behavior — string →
          // text, everything else → json — JSON-SAFE: the value rides the step
          // transcript, which the side utterance replays as a fresh prompt
          // the SDK validates (a Date or a date library's object in a tool
          // result fails that validation; see `jsonSafeToolOutput`).
          return typeof output === 'string'
            ? { type: 'text', value: output }
            : { type: 'json', value: Conversation.jsonSafeToolOutput(output) as unknown as any };
        },
      } as any;
    }

    return tools;
  }

  /**
   * `prepareStep` callback used only for providers whose tool-result adapter
   * strips image content (xAI today). Walks the outgoing messages, finds any
   * tool-result parts whose `toolCallId` has stashed image parts pending in
   * `pendingImageInjections`, and inserts a `role: 'user'` message carrying
   * those image parts directly after the tool message. The map entry is
   * cleared once the injection is emitted so the same images aren't
   * re-injected on subsequent steps.
   */
  private injectPendingImageUserMessages(
    messages: ModelMessage[],
    pendingImageInjections: Map<string, Array<TextPart | ImagePart | FilePart>>
  ): { messages: ModelMessage[] } {
    if (pendingImageInjections.size === 0) {
      return { messages };
    }

    const out: ModelMessage[] = [];
    for (const msg of messages) {
      out.push(msg);
      if (msg.role !== 'tool' || !Array.isArray(msg.content)) {
        continue;
      }
      const injected: Array<TextPart | ImagePart | FilePart> = [];
      for (const part of msg.content) {
        const toolCallId = (part as { toolCallId?: string }).toolCallId;
        if (
          (part as { type?: string }).type === 'tool-result' &&
          toolCallId &&
          pendingImageInjections.has(toolCallId)
        ) {
          injected.push(...pendingImageInjections.get(toolCallId)!);
          pendingImageInjections.delete(toolCallId);
        }
      }
      if (injected.length > 0) {
        out.push({ role: 'user', content: injected } as ModelMessage);
      }
    }
    return { messages: out };
  }

  /**
   * Re-project mid-call injected context (see `GenerateStreamParams.drainInjectedContext`) into a
   * step's outgoing messages: each spliced note is inserted after the first `anchorIndex` RAW
   * messages (its drain-time position). Runs on the raw step messages BEFORE the other per-step
   * projections, so anchors stay valid (steps only append raw messages) and later projections
   * (image injection, pruning, cache marking) see the final ordering. Stateless per-step
   * projection like `pruneStaleToolImages` — history is never mutated.
   */
  /**
   * The provider-executed (server) tool calls the transcript's LAST assistant message is still
   * waiting on: a `tool-call` part with `providerExecuted` whose id has no `tool-result` part in that
   * same message. The shape Anthropic returns when the model batches a server tool (web_search,
   * web_fetch) with a client tool — `stop_reason: tool_use`, the server tool deferred to the next
   * request — and when it pauses its server-side loop (`pause_turn`). While it holds, the next
   * request may carry nothing after the client tool results: a user block there ends the assistant
   * turn and the unresolved server call fails the request. Read by `prepareStep` and the exit
   * absorption before they drain (see `GenerateStreamParams.drainInjectedContext`).
   */
  /**
   * The loop's own end: a step after which the transcript shows no reason to go on — no client
   * tool call to answer, no provider-executed call still open — ENDS the loop. The AI SDK also
   * continues on its own bookkeeping of deferred server tools (`pendingDeferredToolCalls`, ai
   * 6.0.14): a call enters it when the API stops at a client tool batched with it, and leaves it
   * only on a `tool-result` — a search that then settles with an ERROR streams as `tool-error` and
   * never leaves. After the model's final text the SDK then issued one more request, over a
   * transcript ending on the assistant's own text: Anthropic 400 "This model does not support
   * assistant message prefill. The conversation must end with a user message." (plans/FREE_AGENT.md
   * §M.16 found (3), the control run's seventh request). The transcript decides, not the
   * bookkeeping; a response still open on a server tool (`pause_turn`) is left to the SDK as before.
   */
  private static readonly turnComplete: StopCondition<ToolSet> = ({ steps }) => {
    const last = steps[steps.length - 1];
    if (!last) {
      return false;
    }
    if (last.toolCalls.some((call) => !call.providerExecuted)) {
      return false;
    }
    return Conversation.openServerToolCallIds(last.response.messages as ModelMessage[]).length === 0;
  };

  private static openServerToolCallIds(messages: ModelMessage[]): string[] {
    for (let i = messages.length - 1; i >= 0; i--) {
      const msg = messages[i];
      if (msg.role !== 'assistant') {
        continue;
      }
      if (!Array.isArray(msg.content)) {
        return [];
      }
      const parts = msg.content as Array<{ type: string; toolCallId?: string; providerExecuted?: boolean }>;
      const settled = new Set(parts.filter((part) => part.type === 'tool-result').map((part) => part.toolCallId));
      return parts
        .filter(
          (part) => part.type === 'tool-call' && part.providerExecuted === true && typeof part.toolCallId === 'string'
        )
        .map((part) => part.toolCallId as string)
        .filter((id) => !settled.has(id));
    }
    return [];
  }

  private static spliceInjectedContext(
    messages: ModelMessage[],
    splices: Array<{ anchorIndex: number; message: ModelMessage }>
  ): ModelMessage[] {
    const out: ModelMessage[] = [];
    for (let i = 0; i <= messages.length; i++) {
      for (const splice of splices) {
        if (splice.anchorIndex === i) {
          out.push(splice.message);
        }
      }
      if (i < messages.length) {
        out.push(messages[i]);
      }
    }
    return out;
  }

  /**
   * Guarantee every assistant tool-call carries an OBJECT `input` before it goes on the wire.
   *
   * When the model emits empty/malformed arguments for a tool that has required fields, the AI SDK
   * marks the call invalid and leaves its `input` as the raw string (e.g. `""`) — then copies that
   * verbatim into the assistant message it re-sends on the next (continuation) step. The Anthropic
   * adapter forwards it as-is, and the API rejects the whole request:
   * `messages.N.content.M.tool_use.input: Input should be an object` (HTTP 400) — killing the turn.
   *
   * We can't force the model to always emit valid args, so we enforce the on-wire invariant here
   * (the layer we own): coerce any non-object tool-call input to `{}`. The call was already flagged
   * invalid and carries a tool-error result, so the model still sees the failure and recovers — the
   * request just no longer crashes. Runs on every step; continuations are where a prior step's
   * invalid tool-call gets re-serialized.
   */
  private sanitizeToolCallInputs(messages: ModelMessage[]): ModelMessage[] {
    let mutated = false;
    const out = messages.map((msg) => {
      if (msg.role !== 'assistant' || !Array.isArray(msg.content)) {
        return msg;
      }
      let contentMutated = false;
      const content = msg.content.map((part) => {
        if ((part as { type?: string }).type !== 'tool-call') {
          return part;
        }
        const input = (part as { input?: unknown }).input;
        const isObject = typeof input === 'object' && input !== null && !Array.isArray(input);
        if (isObject) {
          return part;
        }
        contentMutated = true;
        return { ...(part as object), input: {} };
      });
      if (!contentMutated) {
        return msg;
      }
      mutated = true;
      return { ...msg, content } as ModelMessage;
    });
    return mutated ? out : messages;
  }

  /**
   * Map a `computer` tool action to a timeline display category + human detail
   * (e.g. `click` + `(200,125)`, `type` + `"hello…"`). Returns undefined when the
   * input doesn't look like a computer action — the caller falls back to the
   * plain tool name.
   */
  private static describeComputerAction(
    input: Record<string, unknown>
  ): { suffix: string; detail?: string } | undefined {
    const action = typeof input.action === 'string' ? input.action : undefined;
    if (!action) {
      return undefined;
    }
    const at = Array.isArray(input.coordinate) ? `(${input.coordinate[0]},${input.coordinate[1]})` : undefined;
    const text = typeof input.text === 'string' ? input.text : undefined;
    const truncate = (value: string, max = 40) => (value.length > max ? `${value.slice(0, max)}…` : value);
    switch (action) {
      case 'screenshot':
        return { suffix: 'screenshot' };
      case 'left_click':
      case 'right_click':
      case 'middle_click':
      case 'double_click':
      case 'triple_click':
        return { suffix: 'click', detail: at };
      case 'type':
        return { suffix: 'type', detail: text ? `"${truncate(text)}"` : undefined };
      case 'key':
      case 'hold_key':
        return { suffix: 'key', detail: text };
      case 'scroll': {
        const direction = typeof input.scroll_direction === 'string' ? input.scroll_direction : '';
        const amount = typeof input.scroll_amount === 'number' ? ` ×${input.scroll_amount}` : '';
        return { suffix: 'scroll', detail: `${direction}${amount}`.trim() || undefined };
      }
      case 'left_click_drag': {
        const from = Array.isArray(input.start_coordinate)
          ? `(${input.start_coordinate[0]},${input.start_coordinate[1]})`
          : undefined;
        return { suffix: 'drag', detail: from && at ? `${from} → ${at}` : at };
      }
      case 'mouse_move':
      case 'cursor_position':
        return { suffix: 'move', detail: at };
      case 'wait':
        return { suffix: 'wait', detail: typeof input.duration === 'number' ? `${input.duration}s` : undefined };
      default:
        return { suffix: action.replace(/_/g, '-'), detail: at };
    }
  }

  /**
   * Keep only the most recent `keepLast` image-bearing tool results in the
   * outgoing messages; older ones have their image output replaced with a text
   * placeholder. A stateless per-step projection (`prepareStep`) — persisted and
   * in-memory history are never mutated. Only tool-result outputs are touched;
   * images in user messages are preserved. See `ConversationParams.toolImageRetention`.
   */
  private static pruneStaleToolImages(
    messages: ModelMessage[],
    keepLast: number,
    // Hysteresis: only evict once the excess reaches a batch, so the message
    // prefix stays byte-stable between evictions (prompt-cache friendly) instead
    // of shifting by one image every step.
    evictionBatch = 4
  ): ModelMessage[] {
    type ToolOutput = { type?: string; value?: unknown };
    type ToolResultLike = { type?: string; output?: ToolOutput };
    const hasImageOutput = (part: ToolResultLike): boolean => {
      if (part.type !== 'tool-result' || !part.output || part.output.type !== 'content') {
        return false;
      }
      const value = part.output.value;
      return (
        Array.isArray(value) &&
        value.some((p: { type?: string }) => p?.type === 'media' || p?.type === 'file-data' || p?.type === 'image-data')
      );
    };

    // Pass 1: count image-bearing tool results so we know which fall outside the keep window.
    let imageCount = 0;
    for (const msg of messages) {
      if (msg.role !== 'tool' || !Array.isArray(msg.content)) {
        continue;
      }
      for (const part of msg.content) {
        if (hasImageOutput(part as ToolResultLike)) {
          imageCount++;
        }
      }
    }
    const keep = Math.max(0, keepLast);
    if (imageCount < keep + Math.max(1, evictionBatch)) {
      return messages;
    }
    const pruneCount = imageCount - keep;

    // Pass 2: replace the oldest `pruneCount` image outputs with a text placeholder.
    let pruned = 0;
    return messages.map((msg) => {
      if (msg.role !== 'tool' || !Array.isArray(msg.content) || pruned >= pruneCount) {
        return msg;
      }
      let changed = false;
      const content = msg.content.map((part) => {
        if (pruned < pruneCount && hasImageOutput(part as ToolResultLike)) {
          pruned++;
          changed = true;
          return {
            ...(part as object),
            output: {
              type: 'text',
              value: '[stale screenshot removed — superseded by more recent screenshots]',
            },
          };
        }
        return part;
      });
      return changed ? ({ ...msg, content } as ModelMessage) : msg;
    });
  }

  /** Placeholder that replaces an evicted tool result's output — tells the model how to recover. */
  private static readonly TOOL_RESULT_PRUNED_PLACEHOLDER =
    '[tool result pruned to fit the context budget — re-run the tool if you still need it]';

  /**
   * Token counts memoized per tool-result part OBJECT: the SDK reuses the same
   * part objects as the loop accumulates steps, so each result is encoded once
   * per turn instead of once per step. WeakMap → entries die with the turn.
   */
  private static toolResultTokenCounts = new WeakMap<object, number>();

  /** Shared encoder, created on first use and kept for the process lifetime (WASM setup isn't free). */
  private static toolResultEncoder: Tiktoken | undefined;

  /**
   * The same `gpt-4o` (o200k_base) encoder every other budgeting layer uses
   * (history tiers, MessagePager), so counts line up across layers.
   * `encode_ordinary` treats special-token strings in tool output (arbitrary
   * file/tool bytes in dev loops) as plain text instead of throwing.
   */
  private static countToolResultTokens(text: string): number {
    if (!Conversation.toolResultEncoder) {
      Conversation.toolResultEncoder = encoding_for_model('gpt-4o');
    }
    return Conversation.toolResultEncoder.encode_ordinary(text).length;
  }

  /**
   * A tool's non-string result as the model reads it: its JSON form — `toJSON()` honoured (a
   * Date, a moment, any date library's object → its ISO string), functions and `undefined`
   * dropped, `undefined` itself → null. The one owner of JSON-safety for tool results: the value
   * rides the step transcript, and every fresh prompt built over that transcript (the side
   * utterance) is validated by the SDK as a prompt — a raw Date or an object
   * with methods fails that validation (InvalidPromptError) before any provider call. Tools return
   * what they return; nothing they return can put an unserializable value into the transcript.
   */
  private static jsonSafeToolOutput(output: unknown): unknown {
    const json = JSON.stringify(output);
    return json === undefined ? null : JSON.parse(json);
  }

  /**
   * The shared final projection every tool-loop step passes through immediately before
   * dispatch — the ONE seam where outgoing per-step requests get tool-result budget
   * pruning, Anthropic cache breakpoints, tool-call input sanitization, and the
   * outgoing-request dump. Both loops (`generateStream`'s writer loop and
   * `generateObjectViaToolLoop`) MUST route their `prepareStep` through this: the
   * generateObject loop ran without it for months and every review-shaped gate re-sent
   * its full context uncached (0% cache reads at ~10x the input price).
   *
   * A SHORTENED REQUEST TO A CLAUDE MODEL SENDS BACK NO THINKING. Both shortenings (an old tool result
   * over the budget set aside here; an old screenshot replaced just before, its answer handed in as
   * `shortened`) change something that was already sent, and Anthropic's newer models bind each
   * thinking block to the conversation that produced it: a block sent back after an earlier result
   * changed is refused, and the whole request with it ("bound to a different conversation"). All of a
   * conversation's thinking may be left out; some of it from the middle may not. So once a shortening
   * replaced anything in the list, every thinking part of every assistant message is left out of that
   * request ({@link withoutThinkingParts}), before the cache marks are placed. No record is kept
   * between requests and none is needed: the shortenings are replayed from the start before every
   * request over a list that only grows, so what one request replaced the next replaces too, and a
   * reply that left once without its thinking leaves without it from then on. A call's own budget is
   * asked once and held for the call for the same reason: with one number for a call the replay stays
   * a pure function of that growing list, where an answer that differed by request could replace a
   * different set at a later request and put back a result an earlier request had replaced. A request
   * that shortens nothing is sent as it is, and no other provider's request is touched. Which Claude
   * models check is not asked: no list of models stands here, and a model that never checked gives its
   * notes up too.
   */
  private projectOutgoingStepMessages(
    stepMessages: ModelMessage[],
    args: {
      provider: string;
      tools: ToolSet;
      modelString: string;
      /** The step within its call; absent for a side prompt built over the transcript. */
      stepNumber?: number;
      previousRequestInputTokens?: number;
      /** The caller's per-request seat (GenerateStreamParams.beforeRequest). */
      beforeRequest?: (request: OutgoingRequest) => void;
      /** The call's per-result ceiling owner — an evicted result becomes its pointer, never a dead placeholder. */
      overflow?: ToolResultOverflow;
      /** The cached head's size in system messages (`buildAiSdkMessages`); 0 = no stable skill block. */
      stableSystemBlocks?: number;
      /** Whether a shortening that ran before this projection (the screenshot shortening) replaced anything in the messages. */
      shortened?: boolean;
      /** The call's own tool-result budget, held for the call ({@link heldToolResultBudget}); absent, the conversation's number stands. */
      toolResultBudget?: (firstRequest: OutgoingRequest) => number;
    }
  ): ModelMessage[] {
    let next = stepMessages;
    let shortened = args.shortened === true;
    // A call that gives a budget uses it in place of the conversation's number. The request handed
    // to it is this one as it stands before the budget acts; only the call's first is ever read.
    const budget = args.toolResultBudget
      ? args.toolResultBudget({ messages: next, modelString: args.modelString, provider: args.provider, stepNumber: 0 })
      : this.params.toolResultTokenBudget;
    if (budget != null) {
      const overflow = args.overflow;
      const withinBudget = Conversation.pruneToolResultsOverBudget(
        next,
        budget,
        undefined,
        undefined,
        overflow ? (part, text) => overflow.evicted(part, text) : undefined
      );
      // It hands back the very list it was given when it sets nothing aside.
      shortened = shortened || withinBudget !== next;
      next = withinBudget;
    }
    if (args.provider === 'anthropic') {
      if (shortened) {
        next = Conversation.withoutThinkingParts(next);
      }
      // Runs for every step including the first, so this is the single seam
      // where outgoing Anthropic requests get cache breakpoints (after pruning —
      // marks must land on the final per-step messages).
      next = Conversation.applyAnthropicPromptCaching(next, args.stableSystemBlocks ?? 0);
    }
    // Coerce non-object tool-call inputs LAST, so it sees the final per-step
    // messages (after pruning + cache marking).
    const finalMessages = this.sanitizeToolCallInputs(next);
    Conversation.dumpOutgoingRequest(finalMessages, args.tools, args.modelString);
    // The two refusals that run BEFORE the transport is asked, on the request as it will be sent —
    // every step, the first included: the library's own hard input cap, then the caller's seat.
    this.assertInputWithinModelCap(finalMessages, args.modelString);
    args.beforeRequest?.({
      messages: finalMessages,
      modelString: args.modelString,
      provider: args.provider,
      ...(args.stepNumber !== undefined ? { stepNumber: args.stepNumber } : {}),
      ...(args.previousRequestInputTokens !== undefined
        ? { previousRequestInputTokens: args.previousRequestInputTokens }
        : {}),
    });
    return finalMessages;
  }

  /** The per-result ceiling's owner for one call — none when the call sets no ceiling. */
  private toolResultOverflow(ceiling: ToolResultCeiling | undefined): ToolResultOverflow | undefined {
    if (!ceiling) {
      return undefined;
    }
    return new ToolResultOverflow({
      ceiling,
      registry: this.setAsideToolResults,
      countTokens: Conversation.countToolResultTokens,
      logger: this.logger,
    });
  }

  /**
   * A call's own tool-result budget as its projection settings carry it
   * (`GenerateStreamParams.toolResultTokenBudget`): none when the call gives none, a number as it
   * is, and a function asked once, with the first request it is handed, its answer held from then on.
   */
  private static heldToolResultBudget(
    budget: GenerateStreamParams['toolResultTokenBudget']
  ): ((firstRequest: OutgoingRequest) => number) | undefined {
    if (budget == null) {
      return undefined;
    }
    if (typeof budget === 'number') {
      return () => budget;
    }
    let held: { answer: number } | undefined;
    return (firstRequest) => (held ??= { answer: budget(firstRequest) }).answer;
  }

  /** The provider's count of the last finished step's request (the SDK's step usage). */
  private static lastStepInputTokens(steps: ReadonlyArray<{ usage?: LanguageModelUsage }>): number | undefined {
    const input = steps[steps.length - 1]?.usage?.inputTokens;
    return typeof input === 'number' ? input : undefined;
  }

  /**
   * Keep the cumulative tokens of text/json tool-result outputs in the outgoing
   * messages under `budget`; the oldest results over budget have their output
   * replaced with a text placeholder. A stateless per-step projection
   * (`prepareStep`) like `pruneStaleToolImages` — persisted and in-memory
   * history are never mutated. See `ConversationParams.toolResultTokenBudget`.
   *
   * Hysteresis (the `tier1EvictionFloorRatio` idiom): eviction epochs are
   * REPLAYED deterministically over the accumulated results in order — when the
   * running total of live results crosses the budget, the oldest live evictable
   * results are evicted in ONE batch down to the floor, then the projection
   * holds byte-stable until the next crossing (prompt-cache friendly) instead
   * of sliding by one result every step. Because each step's message array is
   * the previous step's plus appended results, the replay reproduces the prior
   * steps' eviction decisions exactly.
   *
   * The TRAILING tool results (every tool message after the last assistant
   * message — the step the model has not yet responded to) are counted but
   * never evicted: the model must see each result at least once.
   */
  private static pruneToolResultsOverBudget(
    messages: ModelMessage[],
    budget: number,
    evictionFloorRatio = 0.75,
    countTokens: (text: string) => number = Conversation.countToolResultTokens,
    /** What replaces an evicted result's output — the pointer to its kept whole (ToolResultOverflow); the dead placeholder without one. */
    setAside?: (part: { toolCallId?: string; toolName?: string; input?: unknown }, text: string) => string
  ): ModelMessage[] {
    if (!(budget > 0)) {
      return messages;
    }
    type ToolOutput = { type?: string; value?: unknown };
    type ToolResultLike = { type?: string; output?: ToolOutput };
    // Text/json outputs only — 'content' outputs (images) are the image pruner's territory.
    const outputText = (part: ToolResultLike): string | undefined => {
      if (part.type !== 'tool-result' || !part.output) {
        return undefined;
      }
      const { type, value } = part.output;
      if (type === 'text' || type === 'error-text') {
        return typeof value === 'string' ? value : String(value ?? '');
      }
      if (type === 'json' || type === 'error-json') {
        try {
          return JSON.stringify(value) ?? '';
        } catch {
          return String(value);
        }
      }
      return undefined;
    };
    const tokensFor = (part: object, text: string): number => {
      const cached = Conversation.toolResultTokenCounts.get(part);
      if (cached !== undefined) {
        return cached;
      }
      const count = countTokens(text);
      Conversation.toolResultTokenCounts.set(part, count);
      return count;
    };

    // The trailing (final-step) region: tool messages after the last assistant message.
    let lastAssistantIndex = -1;
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === 'assistant') {
        lastAssistantIndex = i;
        break;
      }
    }

    // Pass 1: replay the eviction epochs over the results in chronological order.
    const floor = Math.floor(budget * evictionFloorRatio);
    const evicted = new Map<object, string>();
    const evictable: Array<{ part: object; tokens: number; text: string }> = [];
    let evictCursor = 0; // oldest not-yet-evicted evictable result
    let liveTokens = 0;
    for (let i = 0; i < messages.length; i++) {
      const msg = messages[i];
      if (msg.role !== 'tool' || !Array.isArray(msg.content)) {
        continue;
      }
      for (const part of msg.content) {
        const text = outputText(part as ToolResultLike);
        if (text === undefined) {
          continue;
        }
        const tokens = tokensFor(part as object, text);
        liveTokens += tokens;
        if (i <= lastAssistantIndex) {
          evictable.push({ part: part as object, tokens, text });
        }
        if (liveTokens > budget) {
          while (liveTokens > floor && evictCursor < evictable.length) {
            const oldest = evictable[evictCursor++];
            evicted.set(oldest.part, oldest.text);
            liveTokens -= oldest.tokens;
          }
        }
      }
    }
    if (evicted.size === 0) {
      return messages;
    }

    // Pass 2: replace the evicted results' output with the placeholder.
    return messages.map((msg) => {
      if (msg.role !== 'tool' || !Array.isArray(msg.content)) {
        return msg;
      }
      let changed = false;
      const content = msg.content.map((part) => {
        if (evicted.has(part as object)) {
          changed = true;
          return {
            ...(part as object),
            output: {
              type: 'text',
              value: setAside
                ? setAside(part as { toolCallId?: string; toolName?: string }, evicted.get(part as object) ?? '')
                : Conversation.TOOL_RESULT_PRUNED_PLACEHOLDER,
            },
          };
        }
        return part;
      });
      return changed ? ({ ...msg, content } as ModelMessage) : msg;
    });
  }

  /**
   * The same messages with no thinking part in any assistant message. Both kinds go: the SDK carries a
   * model's thinking and its redacted thinking alike as `reasoning` parts. An assistant message that held
   * nothing else is left out whole (a message with no content is refused by the API). A stateless
   * projection like the shortenings: nothing is mutated, and a list that holds no such part comes back
   * as it is.
   */
  private static withoutThinkingParts(messages: ModelMessage[]): ModelMessage[] {
    let left = false;
    const kept: ModelMessage[] = [];
    for (const msg of messages) {
      if (msg.role !== 'assistant' || !Array.isArray(msg.content)) {
        kept.push(msg);
        continue;
      }
      const content = msg.content.filter((part) => part.type !== 'reasoning');
      if (content.length === msg.content.length) {
        kept.push(msg);
        continue;
      }
      left = true;
      if (content.length > 0) {
        kept.push({ ...msg, content } as ModelMessage);
      }
    }
    return left ? kept : messages;
  }

  /**
   * Anthropic prompt caching: mark cache breakpoints on the outgoing messages
   * so each request reuses the previous one's prefix instead of re-reading the
   * whole conversation at full input price (agentic loops resend the entire
   * prefix every step — uncached, that dominates turn cost).
   *
   * Breakpoints on the messages (3 of Anthropic's max 4; the fourth is the tools tier's —
   * `applyAnthropicToolsTierCaching`):
   *  - the HEAD — the last STABLE system block (the skills' instructions, laid out first by
   *    `buildAiSdkMessages`), so the volatile system blocks behind it (a document, an index, a
   *    tree, a caller's summaries) can change without the head being written again; when the
   *    layout has no stable block, the last system message, as before;
   *  - the last TWO non-system messages — a rolling pair: the next request's
   *    penultimate breakpoint is this request's last one, so the longest
   *    cached prefix is re-read every step even as the transcript grows.
   *
   * Marks from earlier steps persist on message objects, so unmarked messages
   * are STRIPPED of stale breakpoints — past 4 total Anthropic rejects the
   * request. Stateless per-step projection like `pruneStaleToolImages`:
   * persisted and in-memory history are never mutated.
   */
  /**
   * Prompt-cache diagnosis affordance: when PROMPT_DUMP_DIR is set, write each outgoing per-step
   * request (final projected messages + tool inventory) there as numbered JSON. Diffing two
   * consecutive dumps shows exactly which prefix bytes changed between requests — cache misses are
   * byte diffs, not theories. Server-only: fs is required lazily so client bundles never pull it in.
   */
  private static dumpOutgoingRequest(messages: ModelMessage[], tools: ToolSet, modelString: string): void {
    const dir = typeof process !== 'undefined' ? process.env?.PROMPT_DUMP_DIR : undefined;
    if (!dir) {
      return;
    }
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const fs = require('fs') as typeof import('fs');
    const seq = ++Conversation.promptDumpSeq;
    const toolInventory = Object.fromEntries(
      Object.entries(tools).map(([name, t]) => {
        const anyTool = t as { description?: string; inputSchema?: unknown; parameters?: unknown };
        return [name, { description: anyTool.description, schema: anyTool.inputSchema ?? anyTool.parameters }];
      })
    );
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(
      `${dir}/req-${String(seq).padStart(4, '0')}.json`,
      JSON.stringify({ modelString, tools: toolInventory, messages }, null, 2)
    );
  }

  private static promptDumpSeq = 0;

  private static applyAnthropicPromptCaching(messages: ModelMessage[], stableSystemBlocks: number): ModelMessage[] {
    type WithProviderOptions = { providerOptions?: Record<string, Record<string, unknown>> };
    const cacheControl = { type: 'ephemeral' as const };

    const markIndexes = new Set<number>();
    let headIndex = -1;
    let lastSystemIndex = -1;
    let systemSeen = 0;
    for (let i = 0; i < messages.length; i++) {
      if (messages[i].role !== 'system') {
        continue;
      }
      lastSystemIndex = i;
      systemSeen++;
      if (systemSeen === stableSystemBlocks) {
        headIndex = i;
      }
    }
    const systemMark = headIndex >= 0 ? headIndex : lastSystemIndex;
    if (systemMark >= 0) {
      markIndexes.add(systemMark);
    }
    let rollingMarks = 0;
    for (let i = messages.length - 1; i >= 0 && rollingMarks < 2; i--) {
      if (messages[i].role === 'system') {
        continue;
      }
      markIndexes.add(i);
      rollingMarks++;
    }

    return messages.map((msg, i) => {
      const prev = (msg as WithProviderOptions).providerOptions;
      if (markIndexes.has(i)) {
        return {
          ...msg,
          providerOptions: { ...prev, anthropic: { ...(prev?.anthropic ?? {}), cacheControl } },
        } as ModelMessage;
      }
      if (!prev?.anthropic || !('cacheControl' in prev.anthropic)) {
        return msg;
      }
      const { cacheControl: _stale, ...restAnthropic } = prev.anthropic;
      const nextOptions: Record<string, Record<string, unknown>> = { ...prev };
      if (Object.keys(restAnthropic).length > 0) {
        nextOptions.anthropic = restAnthropic;
      } else {
        delete nextOptions.anthropic;
      }
      return {
        ...msg,
        providerOptions: Object.keys(nextOptions).length > 0 ? nextOptions : undefined,
      } as ModelMessage;
    });
  }

  /**
   * Anthropic prompt caching, the tools tier: a cache breakpoint on the LAST function tool, so the
   * roster — the first bytes of every request's prefix — is its own cache entry. A request whose
   * head changed (a skill's instructions, a pinned skill joining) over the same roster then reads
   * the tools tier instead of writing it again; a roster change, as before, writes everything
   * from the roster on. A provider-defined tool (a server-side search) carries no breakpoint in
   * this SDK and rides after the function tools, in the head's entry. The fourth of Anthropic's
   * four breakpoints beside `applyAnthropicPromptCaching`'s three; other providers' tool sets
   * pass through untouched.
   */
  private static applyAnthropicToolsTierCaching(provider: string, tools: ToolSet): ToolSet {
    if (provider !== 'anthropic') {
      return tools;
    }
    const entries = Object.entries(tools);
    let last = -1;
    for (let i = entries.length - 1; i >= 0; i--) {
      const type = (entries[i][1] as { type?: string }).type;
      if (type === undefined || type === 'function' || type === 'dynamic') {
        last = i;
        break;
      }
    }
    if (last < 0) {
      return tools;
    }
    const [name, tool] = entries[last];
    const prev = (tool as { providerOptions?: Record<string, Record<string, unknown>> }).providerOptions;
    entries[last] = [
      name,
      {
        ...tool,
        providerOptions: { ...prev, anthropic: { ...(prev?.anthropic ?? {}), cacheControl: { type: 'ephemeral' } } },
      } as ToolSet[string],
    ];
    return Object.fromEntries(entries) as ToolSet;
  }

  /**
   * Normalize tool parameter schemas to ensure they are valid JSON Schema
   * with `type: "object"`. Handles missing, null, or invalid schemas
   * (e.g. `type: "None"` which some functions produce).
   */
  /** The catalog's model id out of a model string — after any `provider:` prefix (`anthropic:claude-sonnet-5-5`). */
  private static bareModelId(modelString: string): string {
    const colonIdx = modelString.indexOf(':');
    return colonIdx > 0 ? modelString.slice(colonIdx + 1) : modelString;
  }

  private normalizeToolParameters(parameters: any): Record<string, any> {
    const emptySchema = { type: 'object', properties: {} };

    if (!parameters || typeof parameters !== 'object') {
      return emptySchema;
    }

    // If type is missing, not a string, or not a valid JSON Schema type, default to object
    const validTypes = ['object', 'array', 'string', 'number', 'integer', 'boolean', 'null'];
    if (
      !parameters.type ||
      typeof parameters.type !== 'string' ||
      !validTypes.includes(parameters.type.toLowerCase())
    ) {
      return { ...emptySchema, ...parameters, type: 'object' };
    }

    return parameters;
  }

  // ────────────────────────────────────────────────────────────
  // Provider options
  // ────────────────────────────────────────────────────────────

  private buildProviderOptions(
    provider: string,
    params: {
      reasoningEffort?: ReasoningEffort;
      webSearch?: boolean;
      serviceTier?: OpenAiServiceTier;
      /** The JSON schema of an object request's response (the generateObject road only) — the mode is said from it. */
      responseSchema?: unknown;
    },
    modelString?: string
  ): Record<string, any> {
    const options: Record<string, any> = {};
    const effort = params.reasoningEffort;

    if (provider === 'openai') {
      const openaiOpts: Record<string, any> = {};
      // The caller's level as asked (OpenAiModelRules); 'auto' omits it — the model's default. A
      // level the model lacks is OpenAI's to refuse (RequestedEffort hears it and says it).
      const openaiEffort = OpenAiModelRules.reasoningEffort(modelString ?? '', effort);
      if (openaiEffort) {
        openaiOpts.reasoningEffort = openaiEffort;
      }
      // Always request reasoning summary text. The Responses API (used by
      // resolveModel for OpenAI) only emits `reasoning-delta` stream chunks
      // when `reasoningSummary` is set; default is no summary. Honored on
      // reasoning models; harmlessly ignored on non-reasoning models.
      openaiOpts.reasoningSummary = 'auto';
      // Whether the model reasons is this library's verdict (the generation rule), stated to the
      // SDK on every call: its own prefix list trails each release and would otherwise DROP the
      // effort and the summary from a request to a model it does not know (gpt-6-*, 2026-09-22).
      openaiOpts.forceReasoning = OpenAiModelRules.reasons(modelString ?? '');
      if (params.serviceTier) {
        openaiOpts.serviceTier = params.serviceTier;
      }
      // Every request is stateless — `store: false`, the encrypted reasoning asked for on a
      // reasoning model (OpenAiResponseRetention, the one owner of the rule). The SDK then replays
      // each step's reasoning items, `encrypted_content` aboard, in the next step's input instead
      // of referring to a stored response by id.
      Object.assign(openaiOpts, OpenAiResponseRetention.stateless(modelString ?? ''));
      options.openai = openaiOpts;
    }

    if (provider === 'anthropic') {
      const anthropicOpts: Record<string, any> = {};
      if (effort && effort !== 'none') {
        // THE FAMILY DECIDES THE SHAPE (AnthropicModelRules.thinkingOn — one owner for every branch):
        // adaptive thinking with the reasoning text shown (display 'summarized'; the API's default,
        // 'omitted', streams none) and the level as `effort` (low | medium | high | xhigh | max;
        // 'auto' names none — the model decides) on Opus, Sonnet, Fable and Haiku from the fifth
        // generation on; budget thinking on Haiku through 4.x, which has no adaptive. Before this
        // a `/haiku/` test here sent EVERY Haiku a budget, which Haiku 5.5 refuses (the adapter
        // swaps it for bare adaptive with a warning, the display dropped).
        Object.assign(anthropicOpts, AnthropicModelRules.thinkingOn(modelString ?? '', effort));
      } else if (effort === 'none') {
        // 'none' is the EXPLICIT off, in the API's one plain setting for it, on EVERY Claude model.
        // A request with no thinking block is NOT off from the fifth generation on — those models
        // run adaptive thinking by default, and do think (Sonnet 5 reasoned on 19 of 50 short
        // questions sent "at none" with nothing in the block, 80–427 reasoning tokens a row,
        // measured 2026-11-04) — so off is always said. WHICH MODELS TAKE THE SETTING IS NOT THIS
        // LIBRARY'S TO KNOW: no rule by family or generation is asked and nothing is refused by
        // name here (such a rule stood here and was wrong for the next version the vendor
        // released). A model that has no such setting answers with its own refusal (HTTP 400, in
        // the provider's words), or the installed provider package swaps the setting with a
        // warning; a caller that keeps a list of what each model accepts asks once and reads what
        // the request really carried (`RequestedEffort.carried` answers 'none' only for a body
        // that held this setting).
        anthropicOpts.thinking = { type: 'disabled' };
      }
      if (params.responseSchema !== undefined) {
        // THE STRUCTURED OUTPUT MODE IS THE HOUSE'S DECISION, said from the API's documented limits
        // (AnthropicStructuredOutputRules — one owner): 'outputFormat' (the grammar path) when the response
        // schema is representable within them, 'jsonTool' when it is not, and nothing — the adapter's own
        // road — for a model the adapter's table marks as lacking native structured output. Never 'auto':
        // under it the adapter demotes every schema past its OWN 10 optional properties to its json tool,
        // silently — the house's 11–24-optional schemas (budgeted against the documented 24) all left the
        // grammar path the day the floor rose to ^3.0.138, and a consumer's request-shape pin went red.
        const mode = AnthropicStructuredOutputRules.mode(modelString ?? '', params.responseSchema);
        if (mode) {
          anthropicOpts.structuredOutputMode = mode;
        }
      }
      options.anthropic = anthropicOpts;
    }

    if (provider === 'google') {
      const googleOpts: Record<string, any> = {};
      // includeThoughts is required for Gemini to stream `thought_summary`
      // events back; without it the model computes reasoning internally but
      // doesn't surface any text. Equivalent to Anthropic's
      // `display: 'summarized'` and OpenAI's `reasoningSummary: 'auto'`.
      // Always on. Gemini 3 and later have NO off switch (Google's thinking page lists no Off
      // for any of them): a request without thinkingConfig is the model's own dynamic default —
      // the opposite of 'none' — so 'none' here is a caller's error and is refused by name. The
      // least a caller can ask for is the model's lowest listed level, and the owner of that
      // answer is the caller's catalog (chat-common ModelCatalogEntryValidity.leastThinking —
      // 'low' on every Gemini row). Before this the branch read 'none' as "the one off switch"
      // and sent nothing: the acknowledgment on Gemini 4 Argon ran at the model's default
      // (DECISIONS 1019, row 3082).
      if (effort === 'none') {
        throw new Error(
          `'none' is not a thinking level Google offers${modelString ? ` on ${modelString}` : ''}: Gemini 3 and later have no off switch — ask for the model's lowest listed level ('low'), never 'none'`
        );
      }
      if (effort === undefined || effort === 'auto') {
        // Auto, or no level named at all (a caller whose catalog row lists no auto thinking
        // level — the provider's default stands, never a level of ours): summaries on, no level
        // sent. Gemini thinks at its own default and surfaces its thought summaries; without this
        // the whole thinkingConfig went with the level and the timeline showed nothing.
        googleOpts.thinkingConfig = { includeThoughts: true };
      } else {
        // The caller's level as asked — never a level of this library's choosing (DECISIONS 157
        // call 4). Which words a model takes is Google's per model (gemini-4-hydrogen adds xhigh,
        // 2026-11-12), and which words a request can carry is the installed @ai-sdk/google's list;
        // a word either refuses is RequestedEffort's to hear and say. Before this, xhigh and max
        // left as 'high' and any other word as 'medium': a row at xhigh ran at high, unsaid.
        googleOpts.thinkingConfig = {
          includeThoughts: true,
          thinkingLevel: effort,
        };
      }
      options.google = googleOpts;
    }

    if (provider === 'xai') {
      const xaiOpts: Record<string, any> = {};
      // xAI's `reasoning_effort` is model-dependent from {none, low, medium, high, xhigh} — the
      // models API states each model's set (grok-4.5/4.6/4.7: low…xhigh, default high; grok-4.3:
      // none…xhigh, default low; read 2026-09-29, one live call per level on grok-4.5 accepted).
      // The effort is sent as asked for EVERY xAI model: the `/fast/` gate that stood here (a
      // 2026-07 reading of grok-4 refusing the parameter) held grok-4.5's levels back from the
      // wire. `auto` omits it (the model's default); every other level is sent as asked, `max`
      // included (a new Grok's models API may state it) — a value the installed @ai-sdk/xai cannot
      // carry, or the model in hand refuses, is RequestedEffort's to hear and say. Before this,
      // `max` left as `xhigh`, unsaid.
      if (effort && effort !== 'auto') {
        xaiOpts.reasoningEffort = effort;
      }
      // Live Search is enabled via the `webSearch` tool factory on the
      // Responses endpoint (handled in getWebSearchTools). The old
      // Chat Completions `searchParameters` API was deprecated by xAI
      // — it now returns 410 with "switch to the Agent Tools API".
      options.xai = xaiOpts;
    }

    return options;
  }

  /**
   * Returns provider-specific web search tools.
   *
   * Each provider SDK exposes a web search tool factory that creates a
   * provider-executed tool (the model calls it server-side; we just pass
   * the tool definition into `streamText`).
   *
   * THE CONSUMER'S VETO comes first: a conversation built with `webSearch: 'off'`
   * attaches nothing for any provider — and `getWebSearchToolChoice`, which reads
   * this set, then names nothing.
   */
  private getWebSearchTools(provider: string, modelString: string, webSearchRequested?: boolean): ToolSet {
    if (this.params.webSearch === 'off') {
      return {};
    }
    try {
      // Models that don't support programmatic tool calling can't use web search tools.
      // Haiku (the family, AnthropicModelRules — one owner) and nano-class models are excluded.
      if (/nano/i.test(modelString) || AnthropicModelRules.tier(modelString) === 'haiku') {
        return {};
      }

      switch (provider) {
        // Tool-use search: always included (short of the veto above) so the model can decide when to search
        case 'openai': {
          const { openai } = require('@ai-sdk/openai');
          return { web_search: openai.tools.webSearch() };
        }
        case 'anthropic': {
          const { anthropic } = require('@ai-sdk/anthropic');
          // Deliberately the 2025 web search, not the agentic `webSearch_20260209`.
          // `@ai-sdk/anthropic`'s replay converter (`convertToAnthropicMessagesPrompt`)
          // only knows `webSearch_20250305OutputSchema` — it was never taught to
          // round-trip 2026 server-tool results. With `webSearch_20260209` the model
          // also gets a server-side `code_execution` tool; on step 2+ of a multi-step
          // turn the converter drops those result blocks, orphaning the `server_tool_use`
          // and 400-ing the turn. The 2025 tool keeps send/parse/replay on the one
          // version the SDK fully supports. Revisit once the SDK round-trips 20260209.
          return { web_search: anthropic.tools.webSearch_20250305() };
        }
        case 'google': {
          // Google's search is *grounding-based*, not a model-called tool:
          // attaching `google_search` forces grounding on every response in
          // the turn. So we only attach it when the user explicitly toggled
          // search on. For Gemini 3.0+ this composes cleanly with custom
          // function tools (`@ai-sdk/google` builds a combined toolConfig
          // with `functionCallingConfig: VALIDATED`); earlier Geminis would
          // drop function tools, but we only ship Gemini 3.x.
          if (!webSearchRequested) {
            return {};
          }
          const { google } = require('@ai-sdk/google');
          // The `{}` is required — `googleSearch`'s factory destructures
          // its arg, so passing `undefined` throws. Empty object = default
          // grounding behavior with no extra filters (no time range, etc.).
          return { google_search: google.tools.googleSearch({}) };
        }
        case 'xai': {
          // All xAI models now route through Responses (see resolveModel),
          // so the `webSearch` tool factory works uniformly. Always attach
          // it so the model can search when the prompt warrants — same
          // pattern as OpenAI/Anthropic. The webSearch toggle is a no-op
          // for xAI just like it is for those providers.
          const { xai } = require('@ai-sdk/xai');
          return { web_search: xai.tools.webSearch() };
        }
        default:
          return {};
      }
    } catch (error) {
      this.logger.error({ message: `Web search tool not available for provider: ${provider}`, error });
      return {};
    }
  }

  /**
   * Collects provider-defined tools contributed by skills via the optional
   * `ConversationSkill.getProviderDefinedTools` hook.
   *
   * Unlike skill `Function`s — which are converted by `buildAiSdkTools` — these
   * are already AI SDK provider tools (e.g. Anthropic's native `text_editor` /
   * `bash`) and are merged straight into the tool set passed to `streamText`.
   * A skill returns only the tools the active `provider` natively supports.
   */
  private getSkillProviderDefinedTools(provider: string, modelString: string): ToolSet {
    const skills = this.params.skills;
    if (!skills || skills.length === 0) {
      return {};
    }

    // The hook is told the MODEL the call rides beside the provider: a provider's built-in tool types
    // are accepted per model (ConversationSkill.getProviderDefinedTools), so the skill that names a
    // tool version decides by the model — and the library never sends a tool the provider will refuse
    // on every call of the turn.
    const modelId = Conversation.bareModelId(modelString);
    const result: ToolSet = {};
    for (const skill of skills) {
      if (typeof skill.getProviderDefinedTools !== 'function') {
        continue;
      }
      try {
        Object.assign(result, skill.getProviderDefinedTools(provider, modelId));
      } catch (error) {
        this.logger.error({
          message: `Error collecting provider-defined tools from skill: ${skill.getName()}`,
          error,
        });
      }
    }
    // A skill may hand in ordinary FUNCTION tools here too (a portable stand-in for a provider's
    // native tool). They skip `buildAiSdkTools`, so this is where they say what every other
    // function tool says about strict mode (see ToolStrictness).
    return ToolStrictness.statedOn(provider, result);
  }

  /**
   * Returns the `toolChoice` value to use when the user has toggled web
   * search on. The toggle's contract: "guarantee a search this turn." We
   * deliver that by forcing the search tool as the first step's tool call,
   * after which the model returns to default (auto) tool selection.
   *
   * Provider notes:
   * - OpenAI / Anthropic / xAI: search is a model-called tool. Set
   *   `toolChoice: { type: 'tool', toolName: 'web_search' }` to force.
   * - Google: search is grounding-based — attaching `googleSearch` already
   *   forces it on every response (no model choice involved). So
   *   toolChoice is irrelevant; we omit it.
   * - Toggle off, or tool unavailable (e.g. Haiku/nano excluded models, or the
   *   conversation's veto — `webSearch: 'off'` attached nothing): return
   *   `undefined` so the SDK falls back to its default (auto).
   * - A model whose provider REFUSES forcing (Claude Fable 5.1, Claude Opus 5.5, Claude Sonnet 5.5:
   *   the API 400s `tool_choice: type "tool" and "any" are not supported for this model`) is not
   *   this helper's to know — the forcing is asked for here like any other model's, and
   *   `ForcedToolChoice` (under the transport layer) softens it to auto with the WHOLE roster: before
   *   the request leaves when the vendor's own table marks the id, or on the provider's refusal for
   *   an id the table does not know yet (heard once, remembered). The tools stay attached — the cache
   *   prefix with them — and the toggle softens to "search strongly available". No list of ids to keep.
   */
  private getWebSearchToolChoice(
    provider: string,
    webSearchTools: ToolSet,
    webSearchRequested?: boolean
  ): { type: 'tool'; toolName: string } | undefined {
    if (!webSearchRequested) {
      return undefined;
    }
    if (provider === 'google') {
      // googleSearch is auto-invoked by the API once attached; toolChoice is
      // a no-op for it.
      return undefined;
    }
    const toolName = Object.keys(webSearchTools)[0];
    if (!toolName) {
      // Model class doesn't have a search tool wired (e.g. nano/haiku).
      return undefined;
    }
    return { type: 'tool', toolName };
  }

  // ────────────────────────────────────────────────────────────
  // Model resolution
  // ────────────────────────────────────────────────────────────

  private resolveModelInstance(
    model?: LanguageModel | string,
    onRetryActivity?: (activity: LlmTransportRetryActivity) => void
  ): LanguageModel {
    const m = model ?? this.params.defaultModel ?? DEFAULT_MODEL;
    // The single transport choke point: streamText, generateObject, and every per-step tool-loop
    // request run through the wrapped model, so transient provider failures retry invisibly here.
    // `onRetryActivity` (when the caller passed one) observes those retries without owning them.
    // Under the retry layer, the request follows the provider's verdict for the model: a forced
    // tool choice it refuses is softened with the whole roster — before it leaves when the vendor's
    // own table marks the id, else on the refusal heard once (ForcedToolChoice); a reasoning effort
    // it (or the installed package) refuses is re-issued with the effort omitted (RequestedEffort)
    // — each remembered for the process, no house list of ids.
    // Innermost, on the provider's own stream: the metadata of an empty text delta (a streamed
    // thought signature) rides to the block's end before the core discards the delta (EmptyDeltaMetadata).
    return this.transportRetry.wrap(
      RequestedEffort.follow(ForcedToolChoice.follow(EmptyDeltaMetadata.follow(resolveModel(m) as never))),
      { onRetryActivity }
    );
  }

  private getModelString(model?: LanguageModel | string): string {
    if (!model) {
      const def = this.params.defaultModel;
      if (!def) {
        return DEFAULT_MODEL;
      }
      if (typeof def === 'string') {
        return def;
      }
      return (def as any).modelId ?? DEFAULT_MODEL;
    }
    if (typeof model === 'string') {
      return model;
    }
    return (model as any).modelId ?? 'unknown';
  }

  /**
   * The rung a re-run dispatches to (see `GenerateStreamParams.refusalLadder`): the ladder's
   * model resolved through the same transport choke point as the requested one (the transport
   * retry layer wraps it; the caller's retry observer rides along), with the provider options
   * this call would have built for it.
   */
  private dispatchRung(model: LanguageModel | string, params: GenerateStreamParams): DispatchRung {
    const modelString = this.getModelString(model);
    const provider = routedProvider(model);
    return {
      model: this.resolveModelInstance(model, params.onTransportRetry),
      modelString,
      provider,
      providerOptions: this.buildProviderOptions(provider, params, modelString),
    };
  }

  /**
   * What the refusal ladder is handed for a refused step: the raw SDK `finish-step` part's
   * normalized and provider finish reasons, and the stop details when the provider gave any
   * (Anthropic's `stop_details` ride the step's provider metadata).
   */
  private refusedStep(finishPart: any, rung: DispatchRung, declined: readonly string[]): RefusedStep {
    const rawFinishReason = finishPart?.rawFinishReason ?? finishPart?.finishReason?.raw;
    const stopDetails = finishPart?.providerMetadata?.anthropic?.stopDetails;
    return {
      modelId: rung.modelString,
      declined: [...declined],
      provider: rung.provider,
      finishReason: String(finishPart?.finishReason?.unified ?? finishPart?.finishReason ?? 'content-filter'),
      ...(typeof rawFinishReason === 'string' ? { rawFinishReason } : {}),
      ...(typeof stopDetails?.category === 'string' ? { category: stopDetails.category } : {}),
      ...(typeof stopDetails?.explanation === 'string' ? { explanation: stopDetails.explanation } : {}),
    };
  }

  // ────────────────────────────────────────────────────────────
  // Hard input-cap guard
  // ────────────────────────────────────────────────────────────

  /**
   * HARD per-request input-token caps, keyed by model id prefix. Only models whose
   * window sits BELOW the 1M default belong here — 1M-window models (claude-fable-5,
   * claude-opus-4-8, claude-sonnet-4-6) are deliberately absent: 1M is their default
   * window at standard pricing (no premium long-context tier since 2026-03-13), so
   * overflowing one is a content problem, not a routing problem.
   */
  private static readonly HARD_INPUT_TOKEN_CAPS: Record<string, number> = {
    // Anthropic 400s ("prompt is too long") past 200K.
    'claude-haiku-4-5': 200_000,
  };

  /**
   * Fail LOUDLY before dispatch when the assembled input would blow a hard-capped
   * model's window. Runs at every dispatch seam (generateStream, generateObject, and
   * the object tool loop) with the final outgoing messages. Capped models (haiku) are
   * never user-selected — only internal flow implementations route to them — so
   * exceeding the cap is always a routing bug; the provider's own failure is an opaque
   * 400 ("prompt is too long") that hides which call overflowed. No rerouting here:
   * the caller owns model choice and must fix the route.
   *
   * The estimate reuses the shared o200k encoder (`countToolResultTokens`) over the
   * messages' textual content — string content, text parts, tool inputs/outputs as
   * JSON; image/file bytes are provider-priced and skipped. The 5% headroom under the
   * cap absorbs estimator drift against the provider's tokenizer.
   */
  private assertInputWithinModelCap(messages: ModelMessage[], modelString: string): void {
    // Match on the model id — after any `provider:` prefix, tolerating dated suffixes
    // (`claude-haiku-4-5-20251001`).
    const modelId = Conversation.bareModelId(modelString);
    const capEntry = Object.entries(Conversation.HARD_INPUT_TOKEN_CAPS).find(([prefix]) => modelId.startsWith(prefix));
    if (!capEntry) {
      return;
    }

    const cap = capEntry[1];
    const threshold = Math.floor(cap * 0.95);
    let estimated = 0;
    for (const msg of messages) {
      if (typeof msg.content === 'string') {
        estimated += Conversation.countToolResultTokens(msg.content);
        continue;
      }
      if (!Array.isArray(msg.content)) {
        continue;
      }
      for (const part of msg.content as Array<Record<string, unknown>>) {
        if (part.type === 'text' && typeof part.text === 'string') {
          estimated += Conversation.countToolResultTokens(part.text);
        } else if (part.type === 'tool-call' || part.type === 'tool-result') {
          const payload = part.type === 'tool-call' ? part.input : part.output;
          try {
            estimated += Conversation.countToolResultTokens(JSON.stringify(payload) ?? '');
          } catch {
            // Non-serializable payloads contribute nothing to the estimate.
          }
        }
      }
    }
    if (estimated <= threshold) {
      return;
    }

    throw new Error(
      `Input too large for hard-capped model ${modelString}: ~${estimated} estimated tokens > ${threshold} ` +
        `(95% of its ${cap}-token input cap) [conversation: ${this.params.name}]. This model is only routed to ` +
        `internally, so this is a routing bug — route this call to a 1M-context model.`
    );
  }

  // ────────────────────────────────────────────────────────────
  // Usage processing
  // ────────────────────────────────────────────────────────────

  private async buildToolInvocationsPromise(
    result: {
      steps: PromiseLike<
        Array<{
          toolCalls?: Array<{ toolCallId?: string; toolName?: string; args?: unknown }>;
          toolResults?: Array<{ toolCallId?: string; result?: unknown }>;
        }>
      >;
    },
    capturedInvocations?: ToolInvocationResult[]
  ): Promise<ToolInvocationResult[]> {
    const steps = await result.steps;
    const invocations: ToolInvocationResult[] = [];

    for (const step of steps ?? []) {
      for (const toolCall of step.toolCalls ?? []) {
        // Prefer the execute wrapper's captured outcome — it carries the real ok/error/timing.
        // Fabricate a row only for calls that never ran our wrapper (provider-executed tools).
        const captured = capturedInvocations?.find((r) => r.id === toolCall.toolCallId);
        if (captured) {
          invocations.push(captured);
          continue;
        }
        invocations.push({
          id: toolCall.toolCallId ?? '',
          name: toolCall.toolName ?? '',
          startedAt: new Date(),
          finishedAt: new Date(),
          input: toolCall.args,
          ok: true,
          data: (step.toolResults ?? []).find((r) => r.toolCallId === toolCall.toolCallId)?.result,
        });
      }
    }

    return invocations;
  }

  /**
   * Map AI SDK's `LanguageModelUsage` to our `UsageData`.
   *
   * The AI SDK v6 normalizes the cached/reasoning/cache-write token breakdowns
   * across providers into `LanguageModelUsage.inputTokenDetails` and
   * `outputTokenDetails`, so we read them directly from there.
   */
  private mapSdkUsage(
    sdkUsage: LanguageModelUsage,
    modelString: string,
    steps?: UsageStep[],
    /**
     * The execute wrapper's captured outcomes (`recordInvocation`) — read for each call's `ok`
     * only. A capture's `data` is the tool's whole return BEFORE the per-result ceiling; the
     * sizes come from the step itself (see `stepToolUsage`).
     */
    capturedInvocations?: ToolInvocationResult[],
    /**
     * The same use told apart by the model each call ran on, with the model of each step in
     * `steps` (see `FinishedSteps.byModel`). Where a model other than `modelString` ran (a step
     * one model refused and another ran again), each model's steps are priced at that model's
     * price. Absent, or with `modelString` alone, everything is priced at `modelString`'s price.
     * The usage names `modelString` either way.
     */
    byModel?: { sums: Array<{ model: string; usage: LanguageModelUsage }>; stepModels: string[] }
  ): UsageData {
    const tokenUsage = Conversation.tokenUsageOf(sdkUsage);

    // Count steps as individual requests to the assistant
    const stepCount = steps?.length ?? 1;
    const acc = new UsageDataAccumulator({ model: modelString as TiktokenModel, modelData: this.params.modelData });
    acc.addTokenUsage(tokenUsage);
    // EACH MODEL'S STEPS AT THAT MODEL'S PRICE: the price of the whole is the sum, model by model,
    // of that model's use at that model's price. One model is the computation above, untouched.
    const priceByModel = byModel?.sums.some((sum) => sum.model !== modelString)
      ? byModel.sums
          .map((sum) =>
            calculateUsageCostUsd(sum.model, Conversation.tokenUsageOf(sum.usage), {
              modelData: this.params.modelData,
            })
          )
          .reduce((total, cost) => ({
            inputUsd: total.inputUsd + cost.inputUsd,
            cachedInputUsd: total.cachedInputUsd + cost.cachedInputUsd,
            reasoningUsd: total.reasoningUsd + cost.reasoningUsd,
            outputUsd: total.outputUsd + cost.outputUsd,
            totalUsd: total.totalUsd + cost.totalUsd,
          }))
      : undefined;

    // Populate tool call stats from steps
    const callsPerTool: Record<string, number> = {};
    let totalToolCalls = 0;
    for (const step of steps ?? []) {
      for (const toolCall of step.toolCalls ?? []) {
        const name = toolCall.toolName ?? 'unknown';
        callsPerTool[name] = (callsPerTool[name] ?? 0) + 1;
        totalToolCalls++;
      }
    }

    // Per-step usage (see `UsageData.steps`): the SDK stamps each step's own usage on the step;
    // keep the list so the first request stays distinguishable from the later re-reads. Only
    // steps that CARRY usage are listed — the partial-usage path fabricates step placeholders
    // with none, and a fabricated zero row would read as a real request.
    const stepUsages: StepUsage[] = [];
    let index = -1;
    for (const step of steps ?? []) {
      index++;
      const su = step.usage;
      if (!su) {
        continue;
      }
      const stepInput = su.inputTokens ?? 0;
      const stepOutput = su.outputTokens ?? 0;
      const stepTokens: TokenUsage = {
        inputTokens: stepInput,
        cachedInputTokens: su.inputTokenDetails?.cacheReadTokens ?? 0,
        cacheWriteTokens: su.inputTokenDetails?.cacheWriteTokens ?? 0,
        reasoningTokens: su.outputTokenDetails?.reasoningTokens ?? 0,
        outputTokens: stepOutput,
        totalTokens: su.totalTokens ?? stepInput + stepOutput,
      };
      stepUsages.push({
        ...stepTokens,
        toolCalls: step.toolCalls?.length ?? 0,
        tools: Conversation.stepToolUsage(step, capturedInvocations),
        // The step's OWN usage, priced as the accumulator prices the sum — never the summed usage
        // (every step would then carry the whole call's price) — at the price of the model the
        // step ran on.
        costUsd: calculateUsageCostUsd(byModel?.stepModels[index] ?? modelString, stepTokens, {
          modelData: this.params.modelData,
        }).totalUsd,
      });
    }

    return {
      ...acc.usageData,
      ...(priceByModel ? { initialRequestCostUsd: priceByModel, totalCostUsd: priceByModel } : {}),
      totalRequestsToAssistant: stepCount,
      callsPerTool,
      totalToolCalls,
      ...(stepUsages.length > 0 ? { steps: stepUsages } : {}),
    };
  }

  /** A use as the client library states it, as the counts a `UsageData` carries (an unstated count is zero). */
  private static tokenUsageOf(sdkUsage: LanguageModelUsage | undefined): TokenUsage {
    const inputTokens = sdkUsage?.inputTokens ?? 0;
    const outputTokens = sdkUsage?.outputTokens ?? 0;
    return {
      inputTokens,
      // AI SDK v6 provides structured token details. cacheReadTokens (cheap) and
      // cacheWriteTokens (premium, e.g. Anthropic cache_creation) are both carved
      // out of inputTokens and priced differently in calculateUsageCostUsd.
      cachedInputTokens: sdkUsage?.inputTokenDetails?.cacheReadTokens ?? 0,
      cacheWriteTokens: sdkUsage?.inputTokenDetails?.cacheWriteTokens ?? 0,
      reasoningTokens: sdkUsage?.outputTokenDetails?.reasoningTokens ?? 0,
      outputTokens,
      totalTokens: sdkUsage?.totalTokens ?? inputTokens + outputTokens,
    };
  }

  /**
   * Process usage from a generateObject result (single-step, no tool calls).
   */
  private processAiSdkUsage(result: { usage: LanguageModelUsage }, modelString: string): UsageData {
    return this.mapSdkUsage(result.usage, modelString);
  }

  /**
   * One step's tool calls as `StepUsage.tools`: in call order, each call's result joined by its
   * `toolCallId` — never by position (the SDK lists a step's results in completion order). The
   * sizes are the shared encoder over what the call put into the conversation: the arguments'
   * JSON, and the result AS THE MODEL RECEIVED IT — the step's own `toolResults[].output`, which
   * for a result over the per-result ceiling is the bounded output (its head + pointer), or the
   * error text of a call that failed (the SDK renders a `tool-error` part as `error-text`). A
   * captured invocation's `data` is the tool's whole return before the ceiling: it is never
   * measured here; only the capture's `ok` is read, and a call with no capture (one the loop did
   * not execute itself) is `ok`.
   */
  private static stepToolUsage(step: UsageStep, capturedInvocations?: ToolInvocationResult[]): StepToolUsage[] {
    return (step.toolCalls ?? []).map((toolCall) => {
      const toolCallId = toolCall.toolCallId ?? '';
      const captured = capturedInvocations?.find((r) => r.id === toolCallId);
      const result = (step.toolResults ?? []).find((r) => r.toolCallId === toolCallId);
      let resultText: string | undefined;
      if (result) {
        resultText = ToolResultOverflow.textOf(result.output);
      } else {
        const failure = (step.content ?? []).find(
          (part) => part.type === 'tool-error' && part.toolCallId === toolCallId
        );
        if (failure) {
          resultText = Conversation.toolErrorText(failure.error);
        }
      }
      return {
        toolCallId,
        name: toolCall.toolName ?? 'unknown',
        ok: captured ? captured.ok : true,
        argTokens: Conversation.jsonTokens(toolCall.input),
        resultTokens: resultText === undefined ? 0 : Conversation.countToolResultTokens(resultText),
      };
    });
  }

  /** The shared encoder over a value's JSON — 0 for a value with no JSON form. */
  private static jsonTokens(value: unknown): number {
    try {
      return Conversation.countToolResultTokens(JSON.stringify(value) ?? '');
    } catch {
      return 0;
    }
  }

  /**
   * A failed call's error as the SDK renders it for the model (the `error-text` output): an
   * Error's message, a string verbatim, anything else as its JSON, "unknown error" for none.
   */
  private static toolErrorText(error: unknown): string {
    if (error === undefined || error === null) {
      return 'unknown error';
    }
    if (typeof error === 'string') {
      return error;
    }
    if (error instanceof Error) {
      return error.message;
    }
    try {
      return JSON.stringify(error) ?? String(error);
    } catch {
      return String(error);
    }
  }

  // ────────────────────────────────────────────────────────────
  // Full stream mapping
  // ────────────────────────────────────────────────────────────

  /**
   * Maps the AI SDK's `fullStream` (which emits all event types) into our
   * `StreamPart` union. This is the primary way to consume streaming output
   * in real-time, since it yields text, reasoning, and source events in the
   * order the model produces them.
   */
  /**
   * Resolve the curated one-line timeline detail for a tool call — prefer the tool's own
   * `getTimelineDetail` (it can name an entity), fall back to a generic detail from the input.
   * Used by `buildAiSdkTools` so flow tool-progress events carry the same detail `mapFullStream`
   * surfaces on the non-flow streaming path. Best-effort: never throws.
   */
  private async resolveToolTimelineDetail(
    toolName: string,
    input: unknown
  ): Promise<string | ToolTimelineDetail | undefined> {
    try {
      const fn = this.functions.find((f) => f.definition.name === toolName);
      if (fn?.getTimelineDetail) {
        const detail = await fn.getTimelineDetail(input);
        if (detail) {
          return detail;
        }
      }
    } catch {
      // detail is best-effort — never let it break a tool call
    }
    return deriveToolCallDetail(input);
  }

  // ────────────────────────────────────────────────────────────
  // Full-stream mapping
  // ────────────────────────────────────────────────────────────

  /**
   * Stream liveness guard (2026-07-10 hang, root-caused live): a stream's connection can die
   * SILENTLY — no error, no stream end, zero open sockets — and the iterator then waits forever;
   * transport retries never see it (nothing errors) and no other layer times out. Each `next()`
   * races an idle timer that resets on every part; on timeout the linked controller aborts the
   * SDK call and the iterator throws an HONEST error, handing the failure to the existing
   * retry / blocker-ask machinery. Long thinking pauses are legitimate (adaptive Opus) — the
   * default window is generous and env-tunable via CONVERSATION_STREAM_IDLE_TIMEOUT_MS.
   *
   * A long silent think is NOT silence on the wire (2026-09-22, root-caused live on a pro model:
   * no mapped part for 300 s, the first `keepalive` at 31 s): the round requests the provider's
   * raw chunks (`includeRawChunks`) so its heartbeats reset the idle timer, then drops them here.
   *
   * Liveness means MODEL-stream liveness only (2026-09-01, root-caused live on the R5 estate):
   * the fullStream also goes quiet while the SDK awaits a LOCALLY-EXECUTED tool's execute() —
   * there is no model connection to guard in that window, and a legitimate long tool run
   * (editThoughts queued behind a live editor lease, a dev tool running a build) used to be
   * aborted at exactly the idle window as a fake "silent connection loss". The guard now
   * suspends the idle race while a local tool call is outstanding (tool-call seen, final
   * tool-result/tool-error not yet) and re-arms the moment it settles.
   */
  /**
   * The provider's clause for a failure, whatever shape it arrived in: an Error's message; a plain
   * object's `message` (an HTTP error body); the message nested under `error` (a Responses stream's
   * `error` event — `{ type: 'error', sequence_number, error: { type, code, message } }` — which the
   * SDK enqueues as-is and the transport surfaces when its type is not one it retries); else the
   * structure itself, compact and bounded. Never "[object Object]": every THROW that words a failure
   * reads through here (`streamFailure`), so the person's card and the caller carry what the
   * provider said (2026-09-22, live: one turn in six on a pro-class model died on a clause nobody
   * could read). A LOG LINE never reads through here: it carries the error itself, marked
   * (ProviderFailureLine), and prints as its status, the vendor's code and a sentence of the
   * library's — the provider's words, and the request they may quote, stay off the line.
   */
  static providerErrorClause(error: unknown): string {
    if (error instanceof Error) {
      return error.message;
    }
    if (typeof error === 'string') {
      return error;
    }
    if (typeof error !== 'object' || error === null) {
      return String(error);
    }
    const { message, error: nested } = error as { message?: unknown; error?: unknown };
    if (typeof message === 'string' && message) {
      return message;
    }
    if (nested !== undefined && nested !== null) {
      const inner = Conversation.providerErrorClause(nested);
      if (inner && !inner.startsWith('{')) {
        return inner;
      }
    }
    try {
      return JSON.stringify(error).slice(0, 600);
    } catch {
      return String(error);
    }
  }

  /**
   * What the client library raises when the answer was not the object (`NoObjectGeneratedError`
   * — the answer's text, its finish reason and the usage ride it) becomes the library's own typed
   * error, by finish reason (ObjectGenerationError.fromSdk): cut off at an output cap
   * (ObjectTruncatedError — WHOSE cap, the caller's `maxTokens` or the model's own ceiling, and
   * whether the model ran away to its ceiling with no reasoning), declined (ObjectRefusedError), or
   * finished and still not parseable (ObjectParseError). Nothing is re-issued and nothing is
   * repaired through the model here: every kind is deterministic on the same request (a generation
   * that ran to the cap once is the same spend the second time), and the transport owns the
   * retries that heal. Every other failure passes through as it is.
   */
  private typeObjectFailure<T>(
    error: unknown,
    call: { params: GenerateObjectParams<T>; modelString: string; provider: string }
  ): unknown {
    if (!NoObjectGeneratedError.isInstance(error)) {
      return error;
    }
    return ObjectGenerationError.fromSdk(error, {
      modelId: call.modelString,
      provider: call.provider,
      requestedMaxTokens: call.params.maxTokens,
      modelMaxTokens: Conversation.defaultMaxOutputTokens(call.provider, call.modelString),
      schema: call.params.schema,
    });
  }

  /** `AbortSignal.any` exists at runtime (node ≥ 20.3) but not in this TS lib target. */
  /**
   * The output ceiling to request when the caller didn't set one — ALWAYS the model's real
   * maximum, never an artificial cap: extended THINKING shares `max_tokens`, so a ceiling under
   * the maximum leaves a long adaptive think almost nothing for the answer (2026-07-29: a 1m+
   * think truncated a 4.8k-char answer at a 4096 default; the truncation then persisted as an
   * empty body). Requesting the max costs nothing — billing is for generated tokens, the limit is
   * just a ceiling — while requesting ABOVE a model's max is a hard API error. So the number is
   * THE VENDOR'S: the per-model maximum `@ai-sdk/anthropic` keeps in its own table
   * (`getModelCapabilities` — the table the adapter defaults `max_tokens` to at ^3.0.138, and the
   * one `ForcedToolChoice` reads), never a house map of ids: the map this replaced (2026-11-04)
   * held Haiku 5.5 at 64k, half its maximum, and asked the third generation for 64k it never
   * had. The same number is the cap `ObjectGenerationError` names on a length failure. OpenAI
   * and Google default to the model max when unset, so they stay unset.
   */
  private static defaultMaxOutputTokens(provider: string, modelString?: string): number | undefined {
    if (provider !== 'anthropic') {
      return undefined;
    }
    return getModelCapabilities(Conversation.bareModelId((modelString ?? '').toLowerCase())).maxOutputTokens;
  }

  /**
   * What a failure becomes when it is THROWN — a stream's `error` part, the error the buffered
   * read ended on: the Error it already is, or an Error worded from the raw payload a provider
   * sent (`providerErrorClause` — the person's card and the caller read the provider's words).
   * Marked for log lines either way (ProviderFailureLine), so a line about it never carries the
   * provider's payload: the two owners meet here and nowhere else.
   */
  private static streamFailure(cause: unknown, call: { modelId?: string; provider?: string }): Error {
    if (cause instanceof Error) {
      return ProviderFailureLine.mark(cause, call);
    }
    if (cause === undefined || cause === null) {
      return new Error('LLM stream error');
    }
    return ProviderFailureLine.mark(new Error(Conversation.providerErrorClause(cause) || 'LLM stream error'), {
      ...call,
      wordedFrom: cause,
    });
  }

  private static anySignal(signals: AbortSignal[]): AbortSignal {
    return (AbortSignal as unknown as { any(signals: AbortSignal[]): AbortSignal }).any(signals);
  }

  /**
   * The mid-text cut's grace past N (plans/FREE_AGENT.md §M.3 part 2b): past N the round is cut
   * at the next paragraph break; at N + this — the deadline — the boundary window opens (§M.16).
   */
  static readonly TEXT_CUT_GRACE_MS = 2_000;

  /**
   * The boundary window past the deadline (plans/FREE_AGENT.md §M.16): inside it the round is cut
   * at the next boundary of any kind — a paragraph break, a sentence end, a line end, a code
   * fence's close — and past it at the next word boundary; never mid-word, never inside a fence.
   * At ~200 chars/s a paragraph is 2–4 s of streaming.
   */
  static readonly CUT_BOUNDARY_WAIT_MS = 6_000;

  /**
   * The boundary kinds a cut may land on once a note has waited `waitedMs` (§M.16): none before N,
   * a paragraph break through the grace, any boundary through the window, a word boundary past it.
   */
  private static cutKinds(waitedMs: number, softBudgetMs: number): ReadonlySet<CutBoundaryKind> {
    if (waitedMs < softBudgetMs) {
      return CutBoundary.NONE;
    }
    if (waitedMs < softBudgetMs + Conversation.TEXT_CUT_GRACE_MS) {
      return CutBoundary.PARAGRAPH;
    }
    if (waitedMs < softBudgetMs + Conversation.TEXT_CUT_GRACE_MS + Conversation.CUT_BOUNDARY_WAIT_MS) {
      return CutBoundary.ANY_BOUNDARY;
    }
    return CutBoundary.ANY_WORD;
  }

  /** The next moment the allowed kinds widen — N, the deadline, the window's end — after `now`; undefined past all three. */
  private static nextCutEdge(noteSeenAt: number, softBudgetMs: number, now: number): number | undefined {
    const grace = softBudgetMs + Conversation.TEXT_CUT_GRACE_MS;
    return [softBudgetMs, grace, grace + Conversation.CUT_BOUNDARY_WAIT_MS]
      .map((ms) => noteSeenAt + ms)
      .find((edge) => edge > now);
  }

  /** How long a wake-driven restart waits for an already-buffered part before aborting the round. */
  static readonly RESTART_GRACE_MS = 50;

  /** A timer promise that never holds the process open. */
  private static sleep(ms: number): Promise<void> {
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, Math.max(0, ms));
      timer.unref?.();
    });
  }

  /** Drain the caller's inbox into trimmed, non-empty texts (the drain is destructive — once). */
  private static drainTexts(drain: () => Array<string | DrainedInput>): DrainedInput[] {
    return (drain() ?? [])
      .map(
        (item): DrainedInput =>
          typeof item === 'string' || item == null
            ? { text: String(item ?? '').trim() }
            : { ...item, text: String(item.text ?? '').trim() }
      )
      .filter((item) => item.text.length > 0);
  }

  /** The messages a set of drained inputs becomes in the next request: the inputs as user messages. */
  private static inputMessages(inputs: DrainedInput[]): ModelMessage[] {
    return inputs.map((input) => ({ role: 'user', content: input.text }) as ModelMessage);
  }

  /**
   * The side utterance's call (plans/FREE_AGENT.md §M.3 part 5; {@link Utterance}): one
   * least-thinking call (the effort the caller named — {@link GenerateStreamParams.utteranceEffort})
   * over `transcript` + the input + its own ask. Returns the line, or nothing when the call
   * produced no line — no text, a failure, or the provider's output limit reached before the
   * line's end (logged — nothing is said, the round runs on).
   *
   * THE REQUEST'S ENVELOPE IS THE STEP'S. The call rides the same tool roster as the round it is
   * said beside, over the same projected transcript (the same system prefix, the same cache
   * breakpoints — `projectOutgoingStepMessages`): a provider's prompt cache is keyed on the
   * request's prefix bytes in order — the roster first, then the system prefix, then the
   * messages — so only a request with the step's roster reads the entry the step wrote. Sent
   * without it, the call would write the whole system region to the cache again at the write
   * price. The words the model reads are unchanged: the roster is the step's own; the ask is for
   * the line. No tool is runnable on this call (`execute` stripped —
   * {@link Conversation.unexecutableTools}): a tool-call answer is a missing line, logged, never
   * a run — and never a call of the turn's: its finished steps join the turn's record of finished
   * steps for their usage alone (no `callsPerTool` count, no step tool row, no invocation for a
   * call that never ran). The request does not say `toolChoice: 'none'` (it should — the choice is no part
   * of the cache key): through @ai-sdk/anthropic 3.0.128 the adapter answered `none` by dropping
   * the roster from the request (`prepareTools`), the very cache miss this envelope exists to
   * prevent; from 3.0.129 it sends `tool_choice: none` WITH the roster, and the floor here
   * (^3.0.138) admits it — the line may say it now, as a change of its own with the cache-prefix
   * suite re-pinned, and does not yet.
   */
  private async utter(args: {
    model: LanguageModel;
    transcript: ModelMessage[];
    inputs: DrainedInput[];
    /** The step's tool roster — carried on the request so the cache entry it writes is the step's. */
    tools: ToolSet;
    provider: string;
    modelString: string;
    abortSignal: AbortSignal;
    /** The effort the line is asked at ({@link GenerateStreamParams.utteranceEffort}); absent = no level named. */
    utteranceEffort?: ReasoningEffort;
    /** The turn's record of finished steps: this call's steps join it, with no tool call on them. */
    finished: FinishedSteps<UsageStep>;
  }): Promise<string | undefined> {
    const request = Utterance.request(args.transcript, args.inputs);
    const tools = Conversation.unexecutableTools(args.tools);
    const startedAt = Date.now();
    // The LINE is the first paragraph of what the model writes, WHOLE or nothing (the ruling
    // 2026-09-13: the length is guidance in the ask — "one short sentence" — never a cut). No
    // output cap rides the request; the line is held until it is complete — the model's own
    // paragraph break, or the model's own stop. At the paragraph break the line is DONE: it is
    // returned at once and the rest of the call (a caveat the model wrote past the ask) drains in
    // the background — never shown, never waited for, still read to its end so its usage rides the
    // turn's. A call that reaches the provider's output limit before the line ended ('length' — a
    // failure, never a normal stop) or fails mid-stream has NO line: nothing is said, not even the
    // whole sentences before the cut. Retries stay off (maxRetries 0): the degradation is free —
    // the round runs on. The call asks for the LEAST thinking the model in hand offers, as the
    // caller's catalog names it (`utteranceEffort`: `none` only where that is a real off switch — a
    // listed level, or on a Claude model the API's explicit `thinking: disabled` where the caller's
    // list says the model takes it (a request with no thinking block THINKS from the fifth
    // generation on) — else the model's lowest listed level; Gemini has no off switch, so `low`).
    // No default of this library's rides in its place: with no effort named, no level is sent and
    // the provider's default shape stands, as on a step with no level. A model whose provider
    // refuses the value asked (GPT-6 Astra lists no `none`) is not this call's to know —
    // `RequestedEffort` (under the transport layer) hears the refusal once, re-issues with the
    // effort omitted and remembers it; a value this library itself refuses (`none` on Google) fails
    // the call before it is made, and a Claude model that refuses `thinking: disabled` fails it at
    // the provider — no line either way.
    let text = '';
    let lineEnded = false;
    let failure: unknown;
    // Whether the model answered the ask with a tool call: nothing runs (no tool here can), and
    // the call has no line.
    let toolCallAnswer = false;
    // The call has a controller of its own, joined to the turn's signal: the idle check its
    // stream is read under stops THIS call when its connection goes silent, never the turn.
    const ownController = new AbortController();
    try {
      const result = streamText({
        model: args.model,
        messages: request,
        tools,
        onError: this.streamErrorLine({ modelId: args.modelString, provider: args.provider }),
        maxRetries: 0,
        abortSignal: Conversation.anySignal([args.abortSignal, ownController.signal]),
        // The provider's own heartbeats ride the stream as raw chunks, as on a round's call: they
        // reset the idle check's timer and nothing else reads them. The request is unchanged.
        includeRawChunks: true,
        providerOptions: this.buildProviderOptions(
          args.provider,
          { reasoningEffort: args.utteranceEffort },
          args.modelString
        ),
        // The call's finished steps join the turn's record for their usage ALONE: nothing runs
        // here, so a tool call the model drew anyway is no call of the turn's.
        onStepFinish: (step) => call?.add({ usage: step.usage }),
      });
      const call = args.finished.begin(args.modelString);
      // The call's stream has ended when the client library's own read of it to the end returns,
      // which it does at a close, a stop and a failure alike.
      call.endsWith(result.consumeStream());
      Promise.resolve(result.response).catch(() => {});
      Promise.resolve(result.finishReason).catch(() => {});
      // A manual iterator: leaving the loop at the paragraph break must NOT close the stream (a
      // `for await` break would), so the tail can drain behind the step that follows. The whole
      // call is read under the idle check, its tail too.
      const iterator = this.guardStreamLiveness(
        result.fullStream as AsyncIterable<any>,
        ownController,
        args.modelString
      )[Symbol.asyncIterator]();
      for (let next = await iterator.next(); !next.done; next = await iterator.next()) {
        const part = next.value;
        if (part.type === 'text-delta') {
          const delta = String(part.delta ?? part.text ?? part.textDelta ?? '');
          if (!delta) {
            continue;
          }
          text += delta;
          const end = Utterance.lineEnd(text);
          if (end >= 0) {
            text = text.slice(0, end);
            lineEnded = true;
            Conversation.drainInBackground(iterator);
            break;
          }
        } else if (part.type === 'tool-call') {
          toolCallAnswer = true;
        } else if (part.type === 'finish-step' || part.type === 'finish') {
          const reason = String(part.finishReason?.unified ?? part.finishReason ?? '');
          if (reason === 'length') {
            failure = "the provider's output limit was reached before the line ended";
          }
        } else if (part.type === 'error') {
          throw Conversation.streamFailure((part as { error?: unknown }).error, {
            modelId: args.modelString,
            provider: args.provider,
          });
        }
      }
    } catch (error) {
      if (args.abortSignal.aborted) {
        return undefined;
      }
      // The error itself, marked: the line below carries its status, code and a house sentence.
      failure = ProviderFailureLine.mark(error, { modelId: args.modelString, provider: args.provider });
    }
    if (!failure && toolCallAnswer && !text.trim()) {
      failure = 'the model answered the ask with a tool call instead of a line (nothing ran)';
    }
    if (failure) {
      this.logger.warn({
        message: 'The side utterance has no line — nothing is said, the round runs on',
        obj: { failure, partialChars: text.length, inputCount: args.inputs.length },
      });
      return undefined;
    }
    const line = text.trim();
    if (!line) {
      return undefined;
    }
    this.logger.info({
      message: 'Side utterance',
      obj: {
        ms: Date.now() - startedAt,
        chars: line.length,
        inputCount: args.inputs.length,
        endedBy: lineEnded ? 'paragraph-break' : 'stop',
      },
    });
    return line;
  }

  /**
   * The step's tool roster with nothing runnable in it: every tool as the provider sees it (its
   * name, description and schema — the bytes the cache key begins with), its `execute` dropped so
   * a call the model draws on an utterance ask is handed back as a part and never run. Undefined
   * for an empty roster (a request carries no `tools` field then, as the step's would not).
   */
  private static unexecutableTools(tools: ToolSet): ToolSet | undefined {
    const entries = Object.entries(tools);
    if (entries.length === 0) {
      return undefined;
    }
    return Object.fromEntries(
      entries.map(([name, tool]) => {
        const { execute: _execute, ...rest } = tool as { execute?: unknown };
        return [name, rest];
      })
    ) as ToolSet;
  }

  /** Read a provider stream to its end without holding anyone: the tail of a side utterance call past
   *  the line's paragraph break — never shown, read so the call's usage resolves and rides the
   *  turn's; the turn's abort ends it (the call carries that signal). */
  private static drainInBackground(iterator: AsyncIterator<any>): void {
    void (async () => {
      try {
        for (let next = await iterator.next(); !next.done; next = await iterator.next()) {
          // discarded
        }
      } catch {
        // the turn's abort, or a provider error on the tail — the line already stands
      }
    })();
  }

  /**
   * What `streamText` is handed as `onError` — the ONE line about a round that ended on an error,
   * at every stream the library starts (the writer loop, the object tool loop, the side
   * utterance). The client library's DEFAULT prints the error with `console.error` — whole, past
   * the logger, request body and all; this door keeps it off the console: one line through the
   * logger, the error marked first (ProviderFailureLine). The failure still reaches the caller as
   * the stream's `error` part; a round that must also keep it (the buffered read throws the
   * error the round ended on) hands in `onFailure`.
   *
   * THE MESSAGE NAMES THE CAUSE (n3xa row 3119, 2026-11-03): Error Reporting groups entries by
   * the message's text, and "The round ended on an error" alone filed a Sonnet 400, a Gemini 400
   * and a dev reproduction under one record with one stale triage. The line carries the cause the
   * marked error already knows — `ProviderFailureLine.causeWords`: the provider family, the model,
   * the HTTP status, the vendor's code — so each cause is its own group. Identifiers only; the
   * provider's clause never rides the message.
   */
  private streamErrorLine(
    call: { modelId?: string; provider?: string },
    onFailure?: (error: unknown) => void
  ): (event: { error: unknown }) => void {
    return ({ error }) => {
      onFailure?.(error);
      const cause = ProviderFailureLine.causeWords(error, call);
      this.logger.error({
        message: `The round ended on an error${cause ? `: ${cause}` : ''}`,
        obj: { model: call.modelId, error: ProviderFailureLine.mark(error, call) },
      });
    };
  }

  private async *guardStreamLiveness(
    aiSdkFullStream: AsyncIterable<any>,
    livenessController: AbortController,
    modelString: string,
    locallyExecutedToolNames?: ReadonlySet<string>
  ): AsyncIterable<any> {
    const idleTimeoutMs = Number(process.env.CONVERSATION_STREAM_IDLE_TIMEOUT_MS || 300_000);
    const iterator = aiSdkFullStream[Symbol.asyncIterator]();
    // Tool calls the SDK is executing LOCALLY right now (a `tool-call` part arrived; its
    // `tool-result`/`tool-error` hasn't). While any are outstanding, the quiet window is OUR
    // OWN execute() running — an editThoughts queued behind a live editor lease
    // (AgentLockFence queue ceiling: 10 min), a dev tool running a build — not model silence,
    // so the idle race is SUSPENDED (2026-09-01, root-caused live on the R5 estate: every
    // tool execution that outlived the window was aborted at exactly 300s as a fake "silent
    // connection loss", killing the whole leg). Tool-execution time is bounded by the tool's
    // own machinery, never by this guard. Provider server-executed tools (e.g. Anthropic
    // web_search) never enter the set: their results stream over the live connection, which
    // stays guarded. If the connection dies while a local tool runs, the guard re-arms on the
    // first await after the tool settles — detected late, never missed.
    const executingLocalTools = new Map<string, { toolName: string; sinceMs: number }>();
    while (true) {
      let step: IteratorResult<any>;
      if (executingLocalTools.size > 0) {
        step = await iterator.next();
      } else {
        let idleTimer: ReturnType<typeof setTimeout> | undefined;
        const idle = new Promise<never>((_, reject) => {
          idleTimer = setTimeout(() => {
            livenessController.abort();
            reject(
              new Error(
                `Model stream stalled: no parts from ${modelString} for ${Math.round(idleTimeoutMs / 1000)}s (silent connection loss); aborted for retry.`
              )
            );
          }, idleTimeoutMs);
          idleTimer.unref?.();
        });
        try {
          step = await Promise.race([iterator.next(), idle]);
        } finally {
          clearTimeout(idleTimer);
        }
      }
      if (step.done) {
        return;
      }
      const part = step.value as { type?: string; toolCallId?: unknown; toolName?: string; preliminary?: boolean };
      // A raw chunk is the provider's own heartbeat through a silent think (OpenAI `keepalive`,
      // Anthropic `ping`) — it has just reset the idle timer above, which is all it is for; the
      // consumers downstream see only mapped parts.
      if (part?.type === 'raw') {
        continue;
      }
      if (part?.type === 'tool-call' && part.toolName && locallyExecutedToolNames?.has(part.toolName)) {
        executingLocalTools.set(String(part.toolCallId), { toolName: part.toolName, sinceMs: Date.now() });
      } else if (
        (part?.type === 'tool-result' || part?.type === 'tool-error') &&
        // v6 streaming tools emit preliminary tool-result parts mid-execution — only the
        // final (non-preliminary) part settles the call.
        !part.preliminary &&
        executingLocalTools.has(String(part.toolCallId))
      ) {
        const entry = executingLocalTools.get(String(part.toolCallId))!;
        executingLocalTools.delete(String(part.toolCallId));
        const heldMs = Date.now() - entry.sinceMs;
        if (heldMs > idleTimeoutMs) {
          this.logger.info({
            message: 'Local tool execution outlived the stream idle window (liveness guard suspended for it)',
            obj: { toolName: entry.toolName, heldMs },
          });
        }
      }
      yield step.value;
    }
  }

  private mapFullStream(
    aiSdkFullStream: AsyncIterable<any>,
    provider: string,
    modelString: string,
    convertedCalls?: ReadonlyMap<string, { jobId: string; title: string; deduped?: boolean }>
  ): AsyncIterable<StreamPart> {
    const logger = this.logger;
    const functions = this.functions;
    // OpenAI's Responses text embeds PUA-delimited citation-marker runs when web search
    // runs; one stateful instance per stream strips them across chunk boundaries — see
    // OpenAiCitationMarkers. Other providers' text passes through untouched.
    const citationMarkers = provider === 'openai' ? new OpenAiCitationMarkers() : undefined;
    return {
      async *[Symbol.asyncIterator]() {
        const partCounts: Record<string, number> = {};
        // The provider whose body a step's request is — the conversation's, until the refusal ladder moves a step
        // to another model (`model-rerun`), whose provider then speaks for every step after it.
        let stepProvider = provider;
        try {
          for await (const part of aiSdkFullStream) {
            const partType = part.type ?? 'unknown';
            partCounts[partType] = (partCounts[partType] ?? 0) + 1;

            if (part.type === 'text-delta') {
              // AI SDK v6 emits text-delta with `delta` or `text` property (not `textDelta`)
              const textContent = part.textDelta ?? part.delta ?? part.text;
              const emitText = citationMarkers && textContent ? citationMarkers.push(textContent) : textContent;
              if (emitText) {
                yield { type: 'text-delta' as const, textDelta: emitText };
              }
            } else if (part.type === 'reasoning-start') {
              yield { type: 'reasoning-start' as const };
            } else if (part.type === 'reasoning-delta') {
              // AI SDK v6 emits reasoning-delta with `delta` or `text` property
              const reasoningText = part.delta ?? part.text ?? part.textDelta;
              if (reasoningText) {
                yield { type: 'reasoning-delta' as const, textDelta: reasoningText };
              }
            } else if (part.type === 'reasoning-end') {
              yield { type: 'reasoning-end' as const };
            } else if (part.type === 'start-step') {
              // The step's request left: the SDK's warnings for it ride out as data (a dropped
              // feature, a middleware's substitution — RequestedEffort's omitted effort), so a
              // consumer reads what the transport changed instead of inferring it from the answer.
              const warnings = Array.isArray(part.warnings) ? part.warnings : [];
              // And the level word the request carried — the provider package's own report of the body it
              // sent (the step's `request.body`), read at that provider's one place; only the word leaves.
              const carriedEffort = RequestedEffort.carried(stepProvider, part.request?.body);
              yield {
                type: 'step-start' as const,
                warnings: warnings.map((warning: Record<string, unknown>): StreamWarning => {
                  // Who refused a level, as RequestedEffort's fields — the fact a consumer reads, never the sentence.
                  const refusal = RequestedEffort.refusalOf(warning);
                  return {
                    type: String(warning?.type ?? 'other'),
                    ...(typeof warning?.feature === 'string' ? { feature: warning.feature } : {}),
                    ...(typeof warning?.details === 'string' ? { details: warning.details } : {}),
                    ...(typeof warning?.message === 'string' ? { message: warning.message } : {}),
                    ...(refusal ? { refusal } : {}),
                  };
                }),
                ...(carriedEffort !== undefined ? { carriedEffort } : {}),
              };
            } else if (part.type === 'finish-step') {
              // The step delimiter (SDK-normalized finishReason: 'tool-calls' = more work
              // follows, 'stop' = this step's text was the final response). AI SDK v6 shapes
              // it as { finishReason: { unified, raw } } in some paths and a bare string in
              // others — normalize to the unified string.
              const finishReason = part.finishReason?.unified ?? part.finishReason ?? 'unknown';
              yield {
                type: 'step-finish' as const,
                finishReason: String(finishReason),
                ...(Array.isArray(part.declined) && part.declined.length > 0 ? { declined: [...part.declined] } : {}),
              };
            } else if (part.type === 'model-rerun') {
              // The refusal ladder moved a refused step one rung down (see
              // GenerateStreamParams.refusalLadder) — passes through for the surfaces that show it.
              stepProvider = String(part.provider);
              yield {
                type: 'model-rerun' as const,
                reason: 'refusal' as const,
                from: String(part.from ?? ''),
                to: String(part.to ?? ''),
                declined: Array.isArray(part.declined) ? part.declined.map(String) : [],
              };
            } else if (part.type === 'side-utterance') {
              // The side utterance (plans/FREE_AGENT.md §M.3 part 5): one line said mid-round at
              // the host's ask — passes through as its own part, never a step.
              yield { type: 'side-utterance' as const, text: String(part.text ?? '') };
            } else if (part.type === 'tool-call') {
              const toolName = part.toolName ?? 'unknown';
              // A custom function tool resolves to one of our `functions`; a
              // provider-defined tool (Anthropic `text_editor` / `bash`) does not.
              // This is the robust custom-vs-provider signal (independent of the
              // exact provider tool name, which may be e.g. `str_replace_based_edit_tool`).
              const fn = functions.find((f) => f.definition.name === toolName);
              // Prefer the tool's own detail resolver (it can name an entity by
              // id); fall back to a generic detail derived from the input.
              let detail: string | ToolTimelineDetail | undefined;
              try {
                if (fn?.getTimelineDetail) {
                  detail = (await fn.getTimelineDetail(part.input)) || undefined;
                }
              } catch {
                // detail is best-effort — never let it break the stream
              }
              // The provider text-editor multiplexes operations behind one tool (`command` verb +
              // `path`); suffix non-view operations so the display layer can label views (a file OR
              // a directory) apart from edits. `bash` carries `command` alone, so it's untouched.
              const input = (part.input ?? {}) as Record<string, unknown>;
              const editorOp =
                !fn && typeof input.command === 'string' && typeof (input.path ?? input.file_path) === 'string'
                  ? input.command
                  : undefined;
              // The provider computer tool likewise multiplexes every action behind one
              // name; suffix by action category (+ a human detail like coordinates or
              // typed text) so a long browser session reads as distinct steps in the
              // timeline instead of an opaque run of `computer` calls.
              const computerAction =
                !fn && toolName === 'computer' ? Conversation.describeComputerAction(input) : undefined;
              yield {
                type: 'tool-call' as const,
                toolName: computerAction
                  ? `${toolName}:${computerAction.suffix}`
                  : editorOp && editorOp !== 'view'
                    ? `${toolName}:edit`
                    : toolName,
                id: String(part.toolCallId ?? ''),
                detail: detail ?? computerAction?.detail ?? deriveToolCallDetail(part.input),
                // Full argument fidelity for the audit trail — `detail` above is a one-line
                // SUMMARY (whitespace collapsed), so the exact executed input rides beside it.
                // Guarded to plain objects: a malformed call's part can carry unparsed input.
                ...(typeof input === 'object' && !Array.isArray(input) && Object.keys(input).length > 0
                  ? { input }
                  : {}),
                providerDefined: !fn,
              };
            } else if (part.type === 'tool-result') {
              // The tool has RUN now (v6 tool-result parts carry toolName/input/output). Two
              // consumers of that fact, in order:
              //   1. the call SETTLES — every result part yields a `tool-settled` so the
              //      call-time timeline node stops rendering as in-progress. A tool whose
              //      `getTimelineOutcome` declares the result a failure (`ok: false` — the
              //      error-string convention, where the SDK sees success) settles errored;
              //   2. the result can RELABEL the node (e.g. an editThoughts refused by the
              //      freshness/lock fence renders as deferred, not done) — only for tools
              //      implementing the hook and returning a name/detail.
              const fn = functions.find((f) => f.definition.name === part.toolName);
              // A call the host converted settled here as its HAND-OFF: this part's output is the
              // harness's sentence, so the tool's outcome is not read from it — it rides the
              // conversion (`ToolBudgetConversion.outcome`, the hook bound to the call's arguments)
              // for the host to settle the job's node with when the tool's own result arrives.
              const converted = convertedCalls?.get(String(part.toolCallId ?? ''));
              let outcome: { name?: string; detail?: string | ToolTimelineDetail; ok?: boolean } | undefined;
              if (fn?.getTimelineOutcome && !converted) {
                try {
                  outcome = (await fn.getTimelineOutcome(part.input, part.output)) || undefined;
                } catch {
                  // outcome is best-effort — never let it break the stream
                }
              }
              yield {
                type: 'tool-settled' as const,
                id: String(part.toolCallId ?? ''),
                toolName: part.toolName,
                ok: outcome?.ok !== false,
                ...(converted ? { converted } : {}),
              };
              // An EMPTY detail rides as given: it says "no subject" to the timeline (a dispatcher
              // settling a call under its target's name clears its own call-time line with it) —
              // only an undefined detail is left off, which keeps the call-time one.
              if (outcome && (outcome.name || outcome.detail !== undefined)) {
                yield {
                  type: 'tool-outcome' as const,
                  toolName: part.toolName,
                  ...(outcome.name ? { name: outcome.name } : {}),
                  ...(outcome.detail !== undefined ? { detail: outcome.detail } : {}),
                };
              }
              // 3. an OpenAI web search that settled brings the pages it returned: they are the
              //    turn's sources from THIS moment, in the order the search returned them (the
              //    adapter hands them over only inside the provider-executed tool's result — see
              //    OpenAiCitationMarkers), exactly as Anthropic's adapter mints one per result.
              if (citationMarkers && !fn) {
                for (const page of OpenAiCitationMarkers.searchResultSources(part.output)) {
                  const admitted = citationMarkers.admitSource(page);
                  if (admitted) {
                    yield { type: 'source' as const, source: admitted };
                  }
                }
              }
            } else if (part.type === 'tool-error') {
              // The tool THREW (or the call was invalid): the SDK hands the error to the model
              // as the tool result and the loop continues — settle the node errored so the
              // failure is visible in the timeline instead of silently rendering as done.
              yield {
                type: 'tool-settled' as const,
                id: String(part.toolCallId ?? ''),
                toolName: String(part.toolName ?? 'unknown'),
                ok: false,
              };
            } else if (part.type === 'source') {
              const url = part.sourceType === 'url' ? part.url : undefined;
              // The OpenAI adapter mints one source part per url_citation annotation, so a
              // url cited at several claims arrives several times, and a cited page is often one
              // a search already returned; the per-stream admission collapses the repeats so
              // per-message source lists downstream stay unique by url (a citation that names a
              // page a search returned bare rides once more, with the title, under the same url).
              // Non-OpenAI providers pass through untouched — their citation semantics are not
              // this owner's.
              if (citationMarkers && typeof url === 'string' && url.length > 0) {
                const title = part.title;
                const admitted = citationMarkers.admitSource({
                  url,
                  ...(typeof title === 'string' && title.length > 0 ? { title } : {}),
                });
                if (admitted) {
                  yield { type: 'source' as const, source: admitted };
                }
                continue;
              }
              yield {
                type: 'source' as const,
                source: {
                  url,
                  title: part.sourceType === 'url' ? part.title : undefined,
                },
              };
            } else if (part.type === 'error') {
              // The AI SDK never throws from streamText — failures arrive as `error` parts. Before this,
              // a transport failure surviving the retry layer SILENTLY truncated the stream: consumers saw
              // an empty message + zero usage and treated it as a (bogus) successful result. Surfacing it
              // lets the visible layers own it — FlowRunner's task retry, then the blocker-ask.
              throw Conversation.streamFailure((part as { error?: unknown }).error, { modelId: modelString, provider });
            }
          }
        } finally {
          logger.info({ message: 'mapFullStream completed', obj: { partCounts } });
        }
      },
    };
  }

  private extractReasoningFromResult(result: any): string {
    try {
      // Try to get reasoning from provider metadata or response
      const reasoning = result?.reasoning;
      if (typeof reasoning === 'string') {
        return reasoning;
      }
      if (Array.isArray(reasoning)) {
        return reasoning
          .filter((r: any) => r.type === 'reasoning')
          .map((r: any) => r.text)
          .join('');
      }
    } catch {
      // ignore
    }
    return '';
  }

  // ────────────────────────────────────────────────────────────
  // Schema utilities
  // ────────────────────────────────────────────────────────────

  private isZodSchema(schema: unknown): boolean {
    if (!schema || (typeof schema !== 'object' && typeof schema !== 'function')) {
      return false;
    }
    return (
      typeof (schema as any).safeParse === 'function' ||
      (!!(schema as any)._def && typeof (schema as any)._def.typeName === 'string')
    );
  }

  /**
   * Strictifies a JSON Schema for OpenAI Structured Outputs (strict mode). OpenAI-ONLY: strict
   * mode demands every property listed in `required`. Applying that rewrite to other providers
   * changes model behavior — Anthropic models handed an all-required schema stringify nested
   * objects instead of nesting them (empty-plan defect, 2026-07-22) — so callers gate this on
   * `provider === 'openai'`.
   */
  private strictifyJsonSchema(schema: any): any {
    const root = JSON.parse(JSON.stringify(schema ?? {}));

    const visit = (node: any) => {
      if (!node || typeof node !== 'object') {
        return;
      }

      if (!node.type) {
        if (node.properties || node.additionalProperties || node.patternProperties) {
          node.type = 'object';
        } else if (node.items || node.prefixItems) {
          node.type = 'array';
        }
      }

      const types = Array.isArray(node.type) ? node.type : node.type ? [node.type] : [];

      if (types.includes('object')) {
        if (node.additionalProperties !== false) {
          node.additionalProperties = false;
        }
        if (node.properties && typeof node.properties === 'object') {
          const propKeys = Object.keys(node.properties);
          const currentReq: string[] = Array.isArray(node.required) ? node.required.slice() : [];
          node.required = Array.from(new Set([...currentReq, ...propKeys]));
          for (const k of propKeys) {
            visit(node.properties[k]);
          }
        }
        if (node.patternProperties && typeof node.patternProperties === 'object') {
          for (const k of Object.keys(node.patternProperties)) {
            visit(node.patternProperties[k]);
          }
        }
        for (const defsKey of ['$defs', 'definitions']) {
          if (node[defsKey] && typeof node[defsKey] === 'object') {
            for (const key of Object.keys(node[defsKey])) {
              visit(node[defsKey][key]);
            }
          }
        }
      }

      if (types.includes('array')) {
        if (node.items) {
          if (Array.isArray(node.items)) {
            node.items.forEach(visit);
          } else {
            visit(node.items);
          }
        }
        if (Array.isArray(node.prefixItems)) {
          node.prefixItems.forEach(visit);
        }
      }

      for (const k of ['oneOf', 'anyOf', 'allOf']) {
        if (Array.isArray(node[k])) {
          node[k].forEach(visit);
        }
      }
      if (node.not) {
        visit(node.not);
      }
    };

    visit(root);
    return root;
  }
}

/**
 * Best-effort extraction of a short, human-meaningful subject from a tool
 * call's input — used to personalize the call's node in the thinking timeline
 * (e.g. "Searched the web · 'best SaaS billing practices'").
 *
 * Kept generic (matches common input field names rather than specific tool
 * names) so the framework stays app-agnostic. Tools whose subject is only an
 * id, not a name, resolve their detail elsewhere; this just returns undefined.
 */
function deriveToolCallDetail(input: unknown): string | undefined {
  if (!input || typeof input !== 'object') {
    return undefined;
  }
  const obj = input as Record<string, unknown>;
  // Collapse to a single trimmed line (commands/patterns can be multi-line); the display layer
  // truncates. The audience is developers, so the raw argument (pattern / command / path) is the
  // reliable, useful signal — we only surface fields we recognize, never raw JSON.
  const oneLine = (v: unknown): string | undefined => {
    if (typeof v !== 'string') {
      return undefined;
    }
    const s = v.replace(/\s+/g, ' ').trim();
    return s || undefined;
  };

  // Common dev-tool arguments, most-salient first.
  const command = oneLine(obj.command); // bash shell line / text-editor operation verb
  const filePath = oneLine(obj.file_path) ?? oneLine(obj.filePath) ?? oneLine(obj.path); // read / write / edit
  // `text_editor` carries BOTH: `command` is the operation verb (view/str_replace/insert/create) and
  // `path` is the file — the file is the meaningful subject, so it wins. `bash` carries `command`
  // alone (the actual shell line, no path), so it falls through to the command.
  if (command && filePath) {
    return filePath;
  }
  if (command) {
    return command;
  }
  const pattern = oneLine(obj.pattern) ?? oneLine(obj.glob); // grep / glob
  if (pattern) {
    const path = oneLine(obj.path);
    return path ? `${pattern} — ${path}` : pattern;
  }
  const query = oneLine(obj.query); // search-style query
  if (query) {
    return query;
  }
  if (filePath) {
    return filePath;
  }
  const url = oneLine(obj.url); // fetch
  if (url) {
    return url;
  }
  const title = oneLine(obj.title); // created entity
  if (title) {
    return title;
  }
  // A markdown document — use its first heading as the title.
  if (typeof obj.markdown === 'string') {
    const heading = /^#{1,6}\s+(.+)$/m.exec(obj.markdown);
    if (heading?.[1]?.trim()) {
      return heading[1].trim();
    }
  }
  return undefined;
}

/**
 * An ordered hand-off of stream parts produced OUTSIDE the combined stream's generator (the
 * side utterance said mid-round) — the generator yields them at its next turn of the race,
 * waking on `wait()` so a line reaches the consumer the moment it lands.
 */
class StreamPartQueue {
  private parts: any[] = [];
  private wake: (() => void) | undefined;
  private waiting: Promise<void> | undefined;

  push(part: any): void {
    this.parts.push(part);
    const wake = this.wake;
    this.wake = undefined;
    this.waiting = undefined;
    wake?.();
  }

  /** Everything queued, in order (the queue is empty afterwards). */
  take(): any[] {
    return this.parts.splice(0, this.parts.length);
  }

  /** Resolves when a part is queued (at once when parts already wait). */
  wait(): Promise<void> {
    if (this.parts.length > 0) {
      return Promise.resolve();
    }
    this.waiting ??= new Promise<void>((resolve) => {
      this.wake = resolve;
    });
    return this.waiting;
  }
}
