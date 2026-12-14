import { MockLanguageModelV3, convertArrayToReadableStream } from 'ai/test';
import { encoding_for_model } from 'tiktoken';
import { Conversation } from '../../src/Conversation';
import { ConversationSkill } from '../../src/ConversationSkill';
import { Function } from '../../src/Function';
import { MessageModerator } from '../../src/history/MessageModerator';
import type { ModelDataResolver } from '../../src/ModelData';
import type { ToolInvocationResult } from '../../src/OpenAi';
import {
  calculateUsageCostUsd,
  type ModelApiCost,
  type StepToolUsage,
  type TokenUsage,
  type UsageCostUsd,
  type UsageData,
} from '../../src/UsageData';
import { fixtureModelData, modelDataFromRows } from './fixtureModelData';

/**
 * Per-step TOOL usage (`StepUsage.tools` + `StepUsage.costUsd`): a loop step's usage names the
 * tools it called, in call order, with what each call put into the conversation on each side —
 * its arguments and its result, counted with the package's shared encoder — whether the call's
 * execution succeeded, and the step's own price. Two laws carry the weight: the sizes are joined
 * to the SDK's step by `toolCallId` (never by position), and `resultTokens` is the result AS THE
 * MODEL RECEIVED IT — after the per-result ceiling, a set-aside result counts its head + pointer,
 * never the kept whole the execute wrapper captured. Pure units reach the private mapper through
 * a typed cast on an instance (the house idiom); the ceiling and the two consumer roads run a
 * scripted model through the real loop. No network.
 */

const TIMEOUT = 30_000;

type SdkStep = {
  toolCalls?: Array<{ toolCallId?: string; toolName?: string; input?: unknown }>;
  toolResults?: Array<{ toolCallId?: string; output?: unknown }>;
  content?: Array<{ type: string; toolCallId?: string; error?: unknown }>;
  usage?: unknown;
};

type ConversationInternals = {
  mapSdkUsage(
    sdkUsage: unknown,
    modelString: string,
    steps?: SdkStep[],
    capturedInvocations?: ToolInvocationResult[],
    requestsToPrice?: Array<{ model: string; usage?: unknown }>
  ): UsageData;
};

const MODEL = 'model-a';

const internals = (modelData = fixtureModelData) =>
  new Conversation({ modelData, name: 'step-tool-usage' }) as unknown as ConversationInternals;

/**
 * A row with one size step, for every model id: under 200,000 input tokens a request is priced at
 * the row's own rates, and from 200,000 on the whole request at the step's, which are twice them.
 */
const SIZE_STEP_ROW: ModelApiCost = {
  inputUsdPer1M: 2.0,
  cachedInputUsdPer1M: 0.5,
  outputUsdPer1M: 6.0,
  promptSizeSteps: [{ fromInputTokens: 200_000, inputUsdPer1M: 4.0, cachedInputUsdPer1M: 1.0, outputUsdPer1M: 12.0 }],
};
const sizeStepModelData: ModelDataResolver = { pricing: () => SIZE_STEP_ROW };

const COST_PARTS: Array<keyof UsageCostUsd> = ['inputUsd', 'cachedInputUsd', 'reasoningUsd', 'outputUsd', 'totalUsd'];

/**
 * ON A ROW WITH NO SIZE STEP NO DOLLAR MOVES: what a usage says its requests cost is what its
 * summed tokens cost as one request at the fixture's flat rates, each of the five parts, to within
 * a billionth of a dollar a request (the requests' own prices are added, so the last digits may differ).
 */
const expectTheFlatPriceOfItsTokens = (handed: UsageData, said: string) => {
  const flat = calculateUsageCostUsd(handed.model, handed.totalTokenUsage, { modelData: fixtureModelData });
  for (const part of COST_PARTS) {
    const apart = Math.abs(handed.totalCostUsd[part] - flat[part]);
    expect({ said, part, apart, within: apart <= 1e-9 * handed.totalRequestsToAssistant }).toEqual({
      said,
      part,
      apart,
      within: true,
    });
  }
};

const encoder = encoding_for_model('gpt-4o');
/** The package's own counter: the shared o200k encoder over the text. */
const countTokens = (text: string) => encoder.encode_ordinary(text).length;

const sdkUsage = (over: {
  inputTokens: number;
  outputTokens: number;
  cacheRead?: number;
  cacheWrite?: number;
  reasoning?: number;
}) => ({
  inputTokens: over.inputTokens,
  outputTokens: over.outputTokens,
  totalTokens: over.inputTokens + over.outputTokens,
  inputTokenDetails: { cacheReadTokens: over.cacheRead ?? 0, cacheWriteTokens: over.cacheWrite ?? 0 },
  outputTokenDetails: { reasoningTokens: over.reasoning ?? 0 },
});

const tokenUsageOf = (u: ReturnType<typeof sdkUsage>): TokenUsage => ({
  inputTokens: u.inputTokens,
  cachedInputTokens: u.inputTokenDetails.cacheReadTokens,
  cacheWriteTokens: u.inputTokenDetails.cacheWriteTokens,
  reasoningTokens: u.outputTokenDetails.reasoningTokens,
  outputTokens: u.outputTokens,
  totalTokens: u.totalTokens,
});

const invocation = (over: Partial<ToolInvocationResult> & { id: string; name: string }): ToolInvocationResult => ({
  startedAt: new Date(0),
  finishedAt: new Date(0),
  input: {},
  ok: true,
  ...over,
});

// ── A two-step fixture: the first step called two tools; its results arrive REVERSED ──
const SEARCH_INPUT = { query: 'alpha' };
const SEARCH_OUTPUT = 'alpha: three hits — a.txt, b.txt, c.txt';
const OPEN_INPUT = { id: 7 };
const OPEN_OUTPUT = { title: 'Seven', body: 'A longer body than the search result carries, by some margin.' };
const STEP_1 = sdkUsage({
  inputTokens: 40_000,
  outputTokens: 300,
  cacheRead: 9_000,
  cacheWrite: 31_000,
  reasoning: 120,
});
const STEP_2 = sdkUsage({
  inputTokens: 41_000,
  outputTokens: 900,
  cacheRead: 40_000,
  cacheWrite: 1_000,
  reasoning: 200,
});
const SUMMED = sdkUsage({
  inputTokens: 81_000,
  outputTokens: 1_200,
  cacheRead: 49_000,
  cacheWrite: 32_000,
  reasoning: 320,
});

const twoSteps = (): SdkStep[] => [
  {
    toolCalls: [
      { toolCallId: 'call-a', toolName: 'search', input: SEARCH_INPUT },
      { toolCallId: 'call-b', toolName: 'open', input: OPEN_INPUT },
    ],
    // Reversed on purpose: a join by position would hand each call the other's result.
    toolResults: [
      { toolCallId: 'call-b', output: OPEN_OUTPUT },
      { toolCallId: 'call-a', output: SEARCH_OUTPUT },
    ],
    usage: STEP_1,
  },
  { toolCalls: [], toolResults: [], usage: STEP_2 },
];

describe('StepUsage.tools — a step names its tool calls with their sizes', () => {
  test('L1: one entry per call in call order — the SDK names and ids, the counted argument JSON and result text; the counts and callsPerTool unchanged', () => {
    const usage = internals().mapSdkUsage(SUMMED, MODEL, twoSteps());

    const expected: StepToolUsage[] = [
      {
        toolCallId: 'call-a',
        name: 'search',
        ok: true,
        argTokens: countTokens(JSON.stringify(SEARCH_INPUT)),
        resultTokens: countTokens(SEARCH_OUTPUT),
      },
      {
        toolCallId: 'call-b',
        name: 'open',
        ok: true,
        argTokens: countTokens(JSON.stringify(OPEN_INPUT)),
        resultTokens: countTokens(JSON.stringify(OPEN_OUTPUT)),
      },
    ];
    expect(usage.steps?.[0].tools).toEqual(expected);
    expect(usage.steps?.[1].tools).toEqual([]);
    // The two results differ in size — the join is by id, and the fixture's reversal would show.
    expect(expected[0].resultTokens).not.toBe(expected[1].resultTokens);

    // Everything the mapper produced before is untouched.
    expect(usage.steps?.map((step) => step.toolCalls)).toEqual([2, 0]);
    expect(usage.callsPerTool).toEqual({ search: 1, open: 1 });
    expect(usage.totalToolCalls).toBe(2);
    expect(usage.totalRequestsToAssistant).toBe(2);
    expect(usage.totalTokenUsage).toEqual(tokenUsageOf(SUMMED));
    expect(usage.initialRequestTokenUsage).toEqual(tokenUsageOf(SUMMED));
    expect(usage.steps?.[0]).toMatchObject(tokenUsageOf(STEP_1));
    expect(usage.steps?.[1]).toMatchObject(tokenUsageOf(STEP_2));
    expect(Object.keys(usage).sort()).toEqual(
      [
        'model',
        'initialRequestTokenUsage',
        'initialRequestCostUsd',
        'totalTokenUsage',
        'totalCostUsd',
        'totalRequestsToAssistant',
        'callsPerTool',
        'totalToolCalls',
        'steps',
      ].sort()
    );
  });

  test(
    'L3: costUsd per step prices the step’s OWN usage; on a row with no size step a turn’s price is the flat price of its summed tokens, part by part, in what a streamed turn hands over at its end and in every running sum, when it ends normally, is stopped by its caller, has a later request refused or breaks off; 0 per step for an unpriced model',
    async () => {
      const priced = internals().mapSdkUsage(SUMMED, MODEL, twoSteps());
      const perStep = [STEP_1, STEP_2].map(
        (step) => calculateUsageCostUsd(MODEL, tokenUsageOf(step), { modelData: fixtureModelData }).totalUsd
      );
      expect(perStep[0]).toBeGreaterThan(0);
      expect(perStep[0]).not.toBeCloseTo(perStep[1], 12);
      expect(priced.steps?.map((step) => step.costUsd)).toEqual(perStep);
      const summed = priced.steps!.reduce((sum, step) => sum + step.costUsd, 0);
      expect(Math.abs(summed - priced.totalCostUsd.totalUsd)).toBeLessThanOrEqual(1e-9 * priced.steps!.length);

      // Through the loop: the tokens a streamed turn hands its caller are the sum of the steps it
      // lists, by kind; and what it says they cost, at its end and in each running sum on the
      // way, is the flat price of those summed tokens, however the turn ends.
      for (const [end, requests] of Object.entries(TURN_THAT)) {
        const running: UsageData[] = [];
        const [handedUsage] = await handedOverBy(modelThatPlays(requests), { running });
        const steps = handedUsage.steps ?? [];
        expect({ end, total: handedUsage.totalTokenUsage }).toEqual({ end, total: sumOf(steps.map(tokensOf)) });
        expect(handedUsage.totalCostUsd.totalUsd).toBeGreaterThan(0);
        expectTheFlatPriceOfItsTokens(handedUsage, `a turn that ${end}, at its end`);
        expect(running.length).toBeGreaterThanOrEqual(2);
        running.forEach((sum, at) => expectTheFlatPriceOfItsTokens(sum, `a turn that ${end}, running sum ${at + 1}`));
      }

      const unpriced = internals(modelDataFromRows({})).mapSdkUsage(SUMMED, MODEL, twoSteps());
      expect(unpriced.steps?.map((step) => step.costUsd)).toEqual([0, 0]);
      expect(unpriced.totalCostUsd.totalUsd).toBe(0);
    },
    TIMEOUT
  );

  test('L4: empty places (the running sum’s placeholders) are counted and never listed — so no step and no tools — while their calls still count; the requests to price are priced, each by itself', () => {
    // Two requests of 40,000 and 41,000 input tokens on a row whose step begins at 50,000: each is
    // under the step, and their sum of 81,000 is over it.
    const row: ModelApiCost = {
      inputUsdPer1M: 2.0,
      outputUsdPer1M: 6.0,
      promptSizeSteps: [{ fromInputTokens: 50_000, inputUsdPer1M: 4.0, outputUsdPer1M: 12.0 }],
    };
    const modelData: ModelDataResolver = { pricing: () => row };
    const usage = internals(modelData).mapSdkUsage(
      SUMMED,
      MODEL,
      [{ toolCalls: [{ toolCallId: 'call-a', toolName: 'search', input: SEARCH_INPUT }] }, {}],
      undefined,
      [
        { model: MODEL, usage: STEP_1 },
        { model: MODEL, usage: STEP_2 },
      ]
    );
    expect(usage.totalRequestsToAssistant).toBe(2);
    expect(usage.callsPerTool).toEqual({ search: 1 });
    expect('steps' in usage).toBe(false);
    expect(usage.totalTokenUsage).toEqual(tokenUsageOf(SUMMED));
    // 81,000 input tokens at 2.0 and 1,200 output tokens at 6.0: two requests at the row's own
    // rates, never one request of 81,000 at the step's.
    expect(usage.totalCostUsd.inputUsd).toBeCloseTo(0.162, 9);
    expect(usage.totalCostUsd.outputUsd).toBeCloseTo(0.0072, 9);
    expect(usage.totalCostUsd.totalUsd).toBeCloseTo(0.1692, 9);
    expect(usage.initialRequestCostUsd).toEqual(usage.totalCostUsd);
  });

  test('L6: ok is false for a call whose captured execution failed (its error text is what the model read); true for a call with no capture', () => {
    const failure = new Error('the index is locked');
    const captured = [
      invocation({ id: 'call-a', name: 'search', ok: false, error: { message: failure.message } }),
      invocation({ id: 'call-b', name: 'open', ok: true, data: OPEN_OUTPUT }),
    ];
    const usage = internals().mapSdkUsage(
      SUMMED,
      MODEL,
      [
        {
          toolCalls: [
            { toolCallId: 'call-a', toolName: 'search', input: SEARCH_INPUT },
            { toolCallId: 'call-b', toolName: 'open', input: OPEN_INPUT },
            { toolCallId: 'call-c', toolName: 'web_search', input: { query: 'beta' } },
          ],
          // The failed call has no result part — the SDK records its error, and the model receives the error text.
          toolResults: [
            { toolCallId: 'call-b', output: OPEN_OUTPUT },
            { toolCallId: 'call-c', output: { results: ['one', 'two'] } },
          ],
          content: [{ type: 'tool-error', toolCallId: 'call-a', error: failure }],
          usage: STEP_1,
        },
      ],
      captured
    );
    const tools = usage.steps?.[0].tools ?? [];
    expect(tools.map((t) => [t.toolCallId, t.ok])).toEqual([
      ['call-a', false],
      ['call-b', true],
      ['call-c', true],
    ]);
    expect(tools[0].resultTokens).toBe(countTokens(failure.message));
    expect(tools[1].resultTokens).toBe(countTokens(JSON.stringify(OPEN_OUTPUT)));
    expect(tools[2].resultTokens).toBe(countTokens(JSON.stringify({ results: ['one', 'two'] })));
  });
});

// ── The real loop: a scripted model, the ceiling, both consumer roads ──

const usage = {
  inputTokens: { total: 500, noCache: 500, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 100, text: 100, reasoning: 0 },
};

type Step = { type: 'tool'; toolName: string; input: string } | { type: 'text'; text: string };

/** A step's stream: it states `stated` as its use at its end (the suite's one use, unless a case names the step's own). */
const stepStream = (step: Step, id: string, stated = usage) =>
  step.type === 'tool'
    ? convertArrayToReadableStream([
        { type: 'stream-start' as const, warnings: [] },
        { type: 'tool-call' as const, toolCallId: id, toolName: step.toolName, input: step.input },
        { type: 'finish' as const, finishReason: { unified: 'tool-calls' as const, raw: 'tool_use' }, usage: stated },
      ])
    : convertArrayToReadableStream([
        { type: 'stream-start' as const, warnings: [] },
        { type: 'text-start' as const, id: 't1' },
        { type: 'text-delta' as const, id: 't1', delta: step.text },
        { type: 'text-end' as const, id: 't1' },
        { type: 'finish' as const, finishReason: { unified: 'stop' as const, raw: 'stop' }, usage: stated },
      ]);

/** A model that plays the scripted steps and records every request's prompt as the provider saw it. */
function scriptedModel(steps: Step[]): { model: MockLanguageModelV3; prompts: () => unknown[][] } {
  const prompts: unknown[][] = [];
  let call = 0;
  const model = new MockLanguageModelV3({
    doStream: async ({ prompt }) => {
      prompts.push(prompt as unknown[]);
      const step = steps[Math.min(call, steps.length - 1)];
      call++;
      return { stream: stepStream(step, `tc-${call}`) };
    },
  });
  return { model, prompts: () => prompts };
}

/** The text of every tool-result part in a provider prompt, in order. */
function toolResultTexts(prompt: unknown[]): string[] {
  const texts: string[] = [];
  for (const message of prompt as Array<{ role: string; content: unknown }>) {
    if (message.role !== 'tool' || !Array.isArray(message.content)) {
      continue;
    }
    for (const part of message.content as Array<{ type: string; output?: { type: string; value: unknown } }>) {
      if (part.type !== 'tool-result' || !part.output) {
        continue;
      }
      const { type, value } = part.output;
      texts.push(type === 'json' ? JSON.stringify(value) : String(value));
    }
  }
  return texts;
}

const LISTING_LINES = 3_000;
/** A listing far larger than any ceiling the suite sets. */
const LISTING = Array.from({ length: LISTING_LINES }, (_, i) => `docs/area-${i % 17}/page-${i}.md`).join('\n');
const SMALL = 'src/a.ts\nsrc/b.ts';

const globTool: Function = {
  definition: {
    name: 'Glob',
    description: 'Find files.',
    parameters: { type: 'object', properties: { pattern: { type: 'string' } }, required: ['pattern'] },
  },
  call: async ({ pattern }: { pattern: string }) => (pattern === '**/docs/**' ? LISTING : SMALL),
};

function buildConversation(functions: Function[], modelData: ModelDataResolver = fixtureModelData): Conversation {
  const skill: ConversationSkill = {
    getId: () => 'step-tool-usage-test-skill',
    getName: () => 'StepToolUsageTestSkill',
    getSystemMessages: () => [],
    getFunctions: () => functions,
    getMessageModerators: () => [] as MessageModerator[],
  };
  return new Conversation({
    modelData,
    name: 'step-tool-usage-loop',
    logLevel: 'error',
    limits: { enforceLimits: false },
    skills: [skill],
  });
}

const SCRIPT: Step[] = [
  { type: 'tool', toolName: 'Glob', input: '{"pattern":"src/*.ts"}' },
  { type: 'tool', toolName: 'Glob', input: '{"pattern":"**/docs/**"}' },
  { type: 'text', text: 'done' },
];

describe('StepUsage.tools — through the loop', () => {
  test(
    'L2: over the per-result ceiling, resultTokens counts the head + pointer the model received — never the kept whole',
    async () => {
      const wholeTokens = countTokens(LISTING);
      const ceiling = Math.floor(wholeTokens / 10);
      expect(wholeTokens).toBeGreaterThanOrEqual(10 * ceiling);

      const { model, prompts } = scriptedModel(SCRIPT);
      const result = await buildConversation([globTool]).generateResponse({
        messages: ['list the docs'],
        model: model as never,
        toolResultCeiling: { tokensPerResult: ceiling },
      });
      expect(result.text).toBe('done');

      // What the model received on the next request: the small result whole, the listing as head + pointer.
      const carried = toolResultTexts(prompts()[2]);
      expect(carried[0]).toBe(SMALL);
      expect(carried[1]).toContain('Tool result set aside:');
      expect(countTokens(carried[1])).toBeLessThanOrEqual(ceiling);

      const steps = result.usage.steps!;
      expect(steps).toHaveLength(3);
      expect(steps[0].tools).toEqual([
        {
          toolCallId: 'tc-1',
          name: 'Glob',
          ok: true,
          argTokens: countTokens('{"pattern":"src/*.ts"}'),
          resultTokens: countTokens(SMALL),
        },
      ]);
      expect(steps[1].tools).toEqual([
        {
          toolCallId: 'tc-2',
          name: 'Glob',
          ok: true,
          argTokens: countTokens('{"pattern":"**/docs/**"}'),
          resultTokens: countTokens(carried[1]),
        },
      ]);
      expect(steps[1].tools[0].resultTokens).toBeLessThan(wholeTokens / 5);
      expect(steps[2].tools).toEqual([]);

      // The execute wrapper's capture still holds the WHOLE (its job) — the measure did not read it.
      const capturedWhole = result.toolInvocations.find((r) => r.id === 'tc-2');
      expect(capturedWhole?.data).toBe(LISTING);
      expect(countTokens(LISTING)).toBe(wholeTokens);
    },
    TIMEOUT
  );

  test(
    'L5: the streaming road and the buffered road produce the same tools lists for the same steps',
    async () => {
      const streamed = await buildConversation([globTool]).generateStream({
        messages: ['list the docs'],
        model: scriptedModel(SCRIPT).model as never,
      });
      for await (const part of streamed.fullStream) {
        void part;
      }
      const streamedUsage = await streamed.usage;

      const buffered = await buildConversation([globTool]).generateResponse({
        messages: ['list the docs'],
        model: scriptedModel(SCRIPT).model as never,
      });

      const streamedTools = streamedUsage.steps!.map((step) => step.tools);
      const bufferedTools = buffered.usage.steps!.map((step) => step.tools);
      expect(streamedTools).toHaveLength(3);
      expect(streamedTools[0]).toHaveLength(1);
      expect(streamedTools[1][0].resultTokens).toBe(countTokens(LISTING));
      expect(streamedTools).toEqual(bufferedTools);
      expect(streamedUsage.steps!.map((step) => step.costUsd)).toEqual(
        buffered.usage.steps!.map((step) => step.costUsd)
      );
      expect(streamedUsage.steps![0].costUsd).toBeGreaterThan(0);
    },
    TIMEOUT
  );
});

// ── What a streamed turn hands its caller at its end: its total against the steps it lists ──

/** A step's use as a provider's stream states it at the step's end, every kind of token told apart. */
const statedUse = (over: {
  fresh: number;
  cacheRead: number;
  cacheWrite: number;
  text: number;
  reasoning: number;
}) => ({
  inputTokens: {
    total: over.fresh + over.cacheRead + over.cacheWrite,
    noCache: over.fresh,
    cacheRead: over.cacheRead,
    cacheWrite: over.cacheWrite,
  },
  outputTokens: { total: over.text + over.reasoning, text: over.text, reasoning: over.reasoning },
});
type StatedUse = ReturnType<typeof statedUse>;

/** The same use as a caller is handed it. */
const handedUse = (stated: StatedUse): TokenUsage => ({
  inputTokens: stated.inputTokens.total,
  cachedInputTokens: stated.inputTokens.cacheRead,
  cacheWriteTokens: stated.inputTokens.cacheWrite,
  reasoningTokens: stated.outputTokens.reasoning,
  outputTokens: stated.outputTokens.total,
  totalTokens: stated.inputTokens.total + stated.outputTokens.total,
});

const tokensOf = (use: TokenUsage): TokenUsage => ({
  inputTokens: use.inputTokens,
  cachedInputTokens: use.cachedInputTokens,
  cacheWriteTokens: use.cacheWriteTokens,
  reasoningTokens: use.reasoningTokens,
  outputTokens: use.outputTokens,
  totalTokens: use.totalTokens,
});

const sumOf = (uses: TokenUsage[]): TokenUsage =>
  uses.reduce(
    (sum, use) => ({
      inputTokens: sum.inputTokens + use.inputTokens,
      cachedInputTokens: sum.cachedInputTokens + use.cachedInputTokens,
      cacheWriteTokens: sum.cacheWriteTokens + use.cacheWriteTokens,
      reasoningTokens: sum.reasoningTokens + use.reasoningTokens,
      outputTokens: sum.outputTokens + use.outputTokens,
      totalTokens: sum.totalTokens + use.totalTokens,
    }),
    { inputTokens: 0, cachedInputTokens: 0, cacheWriteTokens: 0, reasoningTokens: 0, outputTokens: 0, totalTokens: 0 }
  );

const FIRST_STEP = statedUse({ fresh: 1_000, cacheRead: 9_000, cacheWrite: 30_000, text: 180, reasoning: 120 });
const SECOND_STEP = statedUse({ fresh: 500, cacheRead: 40_000, cacheWrite: 500, text: 700, reasoning: 200 });
const THIRD_STEP = statedUse({ fresh: 400, cacheRead: 41_000, cacheWrite: 600, text: 60, reasoning: 40 });

const ANSWER_TEXT = 'The sources are listed.';
/** What a step that never finishes has written by the time its turn is stopped. */
const UNFINISHED_TEXT = 'The sources a';
/** What a step whose stream breaks off has written before the break. */
const BROKEN_OFF_TEXT = 'The sources ar';

/**
 * One request of a scripted turn: a step that finishes and states its use, a request that is
 * refused, a step that never finishes, or a step whose stream breaks off in the middle of a read.
 */
type ScriptedRequest = { step: Step; use: StatedUse } | 'is refused' | 'never finishes' | 'breaks off';

const callsATool = (use: StatedUse): ScriptedRequest => ({
  step: { type: 'tool', toolName: 'Glob', input: '{"pattern":"src/*.ts"}' },
  use,
});
const answers = (use: StatedUse): ScriptedRequest => ({ step: { type: 'text', text: ANSWER_TEXT }, use });

/** The scripted turns of one round: each finishes two tool steps, and they differ in how the third request ends. */
type EndOfTurn =
  | 'ends normally'
  | 'is stopped by its caller during its third step'
  | 'has its third request refused'
  | 'has its third step break off in the middle of a read';
const TURN_THAT: Record<EndOfTurn, ScriptedRequest[]> = {
  'ends normally': [callsATool(FIRST_STEP), callsATool(SECOND_STEP), answers(THIRD_STEP)],
  'is stopped by its caller during its third step': [callsATool(FIRST_STEP), callsATool(SECOND_STEP), 'never finishes'],
  'has its third request refused': [callsATool(FIRST_STEP), callsATool(SECOND_STEP), 'is refused'],
  'has its third step break off in the middle of a read': [
    callsATool(FIRST_STEP),
    callsATool(SECOND_STEP),
    'breaks off',
  ],
};

/**
 * A step that begins to write and never finishes. Given its call's signal, it ends when the call
 * is stopped, as a provider's stream does (the read fails with an AbortError). Given none, its
 * next read fails, as a lost connection does.
 */
const unfinishedStep = (stoppedBy?: AbortSignal): ReadableStream<any> =>
  new ReadableStream({
    start(controller) {
      controller.enqueue({ type: 'stream-start', warnings: [] });
      controller.enqueue({ type: 'text-start', id: 't1' });
      controller.enqueue({ type: 'text-delta', id: 't1', delta: stoppedBy ? UNFINISHED_TEXT : BROKEN_OFF_TEXT });
      stoppedBy?.addEventListener(
        'abort',
        () => controller.error(Object.assign(new Error('aborted'), { name: 'AbortError' })),
        { once: true }
      );
    },
    pull(controller) {
      if (!stoppedBy) {
        controller.error(new Error('socket hang up'));
      }
    },
  });

/** A model that plays the scripted requests in order. */
function modelThatPlays(requests: ScriptedRequest[]): MockLanguageModelV3 {
  let sent = 0;
  return new MockLanguageModelV3({
    doStream: async ({ abortSignal }) => {
      const request = requests[sent++];
      if (request === 'is refused') {
        throw new Error('The request was refused.');
      }
      if (request === 'never finishes' || request === 'breaks off') {
        return { stream: unfinishedStep(request === 'never finishes' ? abortSignal : undefined) };
      }
      return { stream: stepStream(request.step, `tc-${sent}`, request.use) };
    },
  });
}

/**
 * Reads a scripted turn as a stream and returns every usage its caller was handed. The caller
 * stops the turn once a step that never finishes has begun to write (a step that breaks off is
 * left to fail by itself). Given `noteArrivesAt`, a note arrives while the caller reads that
 * text, so the turn goes on in a second round. Given `running`, every running sum the caller is
 * handed as the turn runs is added to it. Given `modelData`, the turn is priced from it.
 */
async function handedOverBy(
  model: MockLanguageModelV3,
  opts: { noteArrivesAt?: string; running?: UsageData[]; modelData?: ModelDataResolver } = {}
): Promise<UsageData[]> {
  const stop = new AbortController();
  const notes: string[] = [];
  const handed: UsageData[] = [];
  const turn = await buildConversation([globTool], opts.modelData).generateStream({
    messages: ['list the sources'],
    model: model as never,
    abortSignal: stop.signal,
    onUsageData: async (usageData) => {
      handed.push(usageData);
    },
    ...(opts.running
      ? {
          onPartialUsageData: async (runningSum: UsageData) => {
            opts.running!.push(runningSum);
          },
        }
      : {}),
    ...(opts.noteArrivesAt === undefined
      ? {}
      : { absorbExitNotes: true, drainInjectedContext: () => notes.splice(0, notes.length) }),
  });
  try {
    for await (const part of turn.fullStream) {
      if (part.type !== 'text-delta') {
        continue;
      }
      if (part.textDelta === UNFINISHED_TEXT) {
        stop.abort();
      } else if (part.textDelta === opts.noteArrivesAt) {
        notes.push('List the tests too.');
      }
    }
  } catch {
    // A turn that fails says so to its reader; what it handed over is read below.
  }
  await turn.usage;
  return handed;
}

describe('what a streamed turn hands its caller at its end', () => {
  const endsEarly: EndOfTurn[] = [
    'is stopped by its caller during its third step',
    'has its third request refused',
    'has its third step break off in the middle of a read',
  ];
  test.each(endsEarly)(
    'a turn that %s hands over the use of its two finished steps: tokens by kind, priced as the library prices it',
    async (end) => {
      const handed = await handedOverBy(modelThatPlays(TURN_THAT[end]));

      expect(handed).toHaveLength(1);
      const [handedUsage] = handed;
      const finished = [handedUse(FIRST_STEP), handedUse(SECOND_STEP)];
      expect(handedUsage.totalTokenUsage).toEqual(sumOf(finished));
      expectTheFlatPriceOfItsTokens(handedUsage, `a turn that ${end}`);
      expect(handedUsage.totalCostUsd.totalUsd).toBeGreaterThan(0);
      // The steps it lists are the two that finished, each with its own use.
      expect(handedUsage.steps?.map(tokensOf)).toEqual(finished);
      expect(handedUsage.totalRequestsToAssistant).toBe(2);
    },
    TIMEOUT
  );

  test(
    'a turn that ends normally hands over the numbers it always did, to the token',
    async () => {
      const handed = await handedOverBy(modelThatPlays(TURN_THAT['ends normally']));

      expect(handed).toHaveLength(1);
      const [handedUsage] = handed;
      // Written out by hand: the three steps' stated use added up by kind, and its price at the fixture's rates.
      const total: TokenUsage = {
        inputTokens: 123_000,
        cachedInputTokens: 90_000,
        cacheWriteTokens: 31_100,
        reasoningTokens: 360,
        outputTokens: 1_300,
        totalTokens: 124_300,
      };
      expect(handedUsage.totalTokenUsage).toEqual(total);
      expectTheFlatPriceOfItsTokens(handedUsage, 'a turn that ends normally');
      expect(handedUsage.totalCostUsd.totalUsd).toBeCloseTo(0.281375, 12);
      expect(handedUsage.steps?.map(tokensOf)).toEqual([
        handedUse(FIRST_STEP),
        handedUse(SECOND_STEP),
        handedUse(THIRD_STEP),
      ]);
      expect(handedUsage.totalRequestsToAssistant).toBe(3);
    },
    TIMEOUT
  );

  test(
    'a turn of two rounds stopped in its second round hands over the first round’s own total and the second round’s finished step',
    async () => {
      // The first round finishes a tool step and answers. A note arrives while the caller reads
      // that answer, so the turn goes on in a second round, which finishes one tool step and is
      // stopped while its next step is still writing.
      const model = modelThatPlays([
        callsATool(FIRST_STEP),
        answers(SECOND_STEP),
        callsATool(THIRD_STEP),
        'never finishes',
      ]);
      const handed = await handedOverBy(model, { noteArrivesAt: ANSWER_TEXT });
      expect(model.doStreamCalls).toHaveLength(4);

      expect(handed).toHaveLength(1);
      const [handedUsage] = handed;
      const counted = [handedUse(FIRST_STEP), handedUse(SECOND_STEP), handedUse(THIRD_STEP)];
      expect(handedUsage.totalTokenUsage).toEqual(sumOf(counted));
      expect(handedUsage.steps?.map(tokensOf)).toEqual(counted);
      expect(handedUsage.totalRequestsToAssistant).toBe(3);
    },
    TIMEOUT
  );

  test(
    'after each finished step the running sum is the sum of the steps finished so far, and the last one is the final sum: the same tokens and the same dollars exactly',
    async () => {
      const running: UsageData[] = [];
      const [finalSum] = await handedOverBy(modelThatPlays(TURN_THAT['ends normally']), { running });

      const steps = [handedUse(FIRST_STEP), handedUse(SECOND_STEP), handedUse(THIRD_STEP)];
      expect(running.map((sum) => sum.totalTokenUsage)).toEqual([
        sumOf(steps.slice(0, 1)),
        sumOf(steps.slice(0, 2)),
        sumOf(steps),
      ]);
      expect(running.map((sum) => sum.totalRequestsToAssistant)).toEqual([1, 2, 3]);
      expect(running[2].totalTokenUsage).toEqual(finalSum.totalTokenUsage);
      // EXACTLY, and not nearly: a caller that keeps the larger of two writes must find the last
      // running sum and the final sum the same number, each part of it.
      for (const part of COST_PARTS) {
        expect(running[2].totalCostUsd[part]).toBe(finalSum.totalCostUsd[part]);
      }
      expect(finalSum.totalCostUsd.totalUsd).toBeGreaterThan(0);
    },
    TIMEOUT
  );

  test(
    'on a row with a size step, ten requests that are each under the step cost ten of the row’s own prices though their sum is over it: at the turn’s end and in every running sum',
    async () => {
      // Ten requests of 30,000 input tokens and 100 output tokens: nine call a tool and the tenth
      // answers. Their sum is 300,000 input tokens, over the step at 200,000.
      const request = statedUse({ fresh: 30_000, cacheRead: 0, cacheWrite: 0, text: 100, reasoning: 0 });
      const requests: ScriptedRequest[] = [
        ...Array.from(
          { length: 9 },
          (_, at): ScriptedRequest => ({
            step: { type: 'tool', toolName: 'Glob', input: JSON.stringify({ pattern: `src/part-${at}/*.ts` }) },
            use: request,
          })
        ),
        answers(request),
      ];
      const running: UsageData[] = [];
      const [finalSum] = await handedOverBy(modelThatPlays(requests), { running, modelData: sizeStepModelData });

      expect(finalSum.totalRequestsToAssistant).toBe(10);
      expect(finalSum.totalTokenUsage.inputTokens).toBe(300_000);
      // One request at the row's own rates: 30,000 at 2.0 and 100 at 6.0. Ten of them, never one
      // request of 300,000 at the step's rates (1.2 in and 0.012 out).
      expect(finalSum.steps?.map((step) => Number(step.costUsd.toFixed(9)))).toEqual(Array(10).fill(0.0606));
      expect(finalSum.totalCostUsd.inputUsd).toBeCloseTo(0.6, 9);
      expect(finalSum.totalCostUsd.outputUsd).toBeCloseTo(0.006, 9);
      expect(finalSum.totalCostUsd.totalUsd).toBeCloseTo(0.606, 9);
      expect(running.map((sum) => Number(sum.totalCostUsd.totalUsd.toFixed(9)))).toEqual(
        Array.from({ length: 10 }, (_, at) => Number(((at + 1) * 0.0606).toFixed(9)))
      );
      expect(running.every((sum) => !('steps' in sum))).toBe(true);
      expect(running[9].totalCostUsd.totalUsd).toBe(finalSum.totalCostUsd.totalUsd);
    },
    TIMEOUT
  );

  test(
    'the final sum is handed over after a running sum that is still in flight, never beside it',
    async () => {
      const stop = new AbortController();
      const order: string[] = [];
      const turn = await buildConversation([globTool]).generateStream({
        messages: ['list the sources'],
        model: modelThatPlays(TURN_THAT['is stopped by its caller during its third step']) as never,
        abortSignal: stop.signal,
        // The caller takes a while over each running sum.
        onPartialUsageData: async (runningSum) => {
          order.push(`running sum of ${runningSum.totalRequestsToAssistant} begins`);
          await new Promise((resolve) => setTimeout(resolve, 50));
          order.push(`running sum of ${runningSum.totalRequestsToAssistant} ends`);
        },
        onUsageData: async () => {
          order.push('final sum');
        },
      });
      // The caller stops the turn and leaves at the second step's end, while that step's running
      // sum is still being handed over.
      let stepEnds = 0;
      for await (const part of turn.fullStream) {
        if (part.type === 'step-finish' && ++stepEnds === 2) {
          stop.abort();
          break;
        }
      }
      await turn.usage;

      expect(order).toEqual([
        'running sum of 1 begins',
        'running sum of 1 ends',
        'running sum of 2 begins',
        'running sum of 2 ends',
        'final sum',
      ]);
    },
    TIMEOUT
  );

  test('a buffered read whose third step breaks off in the middle of a read throws that failure, after the use of its two finished steps was handed over', async () => {
    const handed: UsageData[] = [];
    let handedWhenItThrew: number | undefined;
    const failure = await buildConversation([globTool])
      .generateResponse({
        messages: ['list the sources'],
        model: modelThatPlays(TURN_THAT['has its third step break off in the middle of a read']) as never,
        onUsageData: async (usageData) => {
          handed.push(usageData);
        },
      })
      .then(
        () => undefined,
        (error: Error) => {
          handedWhenItThrew = handed.length;
          return error;
        }
      );

    // The failure is the one the read of the stream met, and the hand-over came before it.
    expect(failure?.message).toBe('socket hang up');
    expect(handed).toHaveLength(1);
    expect(handedWhenItThrew).toBe(1);
    const finished = [handedUse(FIRST_STEP), handedUse(SECOND_STEP)];
    expect(handed[0].totalTokenUsage).toEqual(sumOf(finished));
    expect(handed[0].steps?.map(tokensOf)).toEqual(finished);
  }, 10_000);

  test(
    'a usage callback that throws at a turn’s end is said in the library’s log, and the turn’s usage then reads as zeros',
    async () => {
      const said: string[] = [];
      const errors = jest.spyOn(console, 'error').mockImplementation((...parts: unknown[]) => {
        said.push(parts.map(String).join(' '));
      });
      try {
        const turn = await buildConversation([globTool]).generateStream({
          messages: ['list the sources'],
          model: modelThatPlays(TURN_THAT['ends normally']) as never,
          onUsageData: async () => {
            throw new Error('the caller could not keep it');
          },
        });
        for await (const part of turn.fullStream) {
          void part;
        }
        const usage = await turn.usage;

        expect(usage.totalTokenUsage.totalTokens).toBe(0);
        expect(said.join('\n')).toContain('The usage of a turn could not be handed over');
      } finally {
        errors.mockRestore();
      }
    },
    TIMEOUT
  );
});
