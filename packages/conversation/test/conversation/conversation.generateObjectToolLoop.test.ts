import { MockLanguageModelV3, convertArrayToReadableStream } from 'ai/test';
import { Conversation } from '../../src/Conversation';
import { Function } from '../../src/Function';
import type { ModelApiCost, UsageData } from '../../src/UsageData';
import { fixtureModelData } from './fixtureModelData';

/**
 * The generateObject tool loop (`generateObjectViaToolLoop`) — request-shape pins.
 *
 * Two production regressions live here, both measured on a dev-skill implement leg
 * (2026-08-26, $45.57 / 105 min):
 *
 * 1. CACHING — the loop dispatched steps with NO per-step projection, so Anthropic
 *    requests carried zero cache breakpoints: every step re-sent the entire
 *    accumulated context at full input price (review gates measured 0% cache reads —
 *    57% of the leg's cost). The loop must apply the SAME `prepareStep` projection as
 *    the streaming writer loop (`projectOutgoingStepMessages`), so every step's
 *    outgoing request carries `providerOptions.anthropic.cacheControl` marks.
 *
 * 2. CALL SHAPE — the loop used non-streaming `generateText`: a large step held the
 *    whole response server-side for minutes before the first byte and died on undici's
 *    Headers Timeout (observed: 5-min stall → retry budget burned). The loop must
 *    dispatch via the STREAMING model path (`doStream`), never `doGenerate`.
 *
 * No network: a MockLanguageModelV3 scripts an investigate-then-submit loop and
 * captures each step's outgoing prompt at the model seam. The mock answers BOTH
 * `doGenerate` and `doStream`, so these tests pin behavior (marks present, streaming
 * used) rather than merely which SDK entrypoint got mocked.
 */

const TIMEOUT = 30_000;

const usage = {
  inputTokens: { total: 500, noCache: 500, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 100, text: 100, reasoning: 0 },
};

type CapturedPrompt = Array<{
  role: string;
  content: unknown;
  providerOptions?: Record<string, Record<string, unknown>>;
}>;

const cacheControlOf = (msg: CapturedPrompt[number]) =>
  (msg.providerOptions?.anthropic as { cacheControl?: { type: string } } | undefined)?.cacheControl;
const markedCount = (prompt: CapturedPrompt) => prompt.filter((m) => cacheControlOf(m)).length;

const investigateTool: Function = {
  definition: {
    name: 'investigate',
    description: 'Reads one thing.',
    parameters: { type: 'object', properties: {} },
  },
  call: async () => ({ finding: 'the answer is 42' }),
};

const answerSchema = {
  type: 'object',
  properties: { answer: { type: 'string' } },
  required: ['answer'],
};

/** Stream step: one investigate tool call. It states `stated` as its use (the suite's one use, unless a case names the step's own). */
const streamToolCallStep = (id: string, stated = usage) =>
  convertArrayToReadableStream([
    { type: 'stream-start' as const, warnings: [] },
    { type: 'tool-call' as const, toolCallId: id, toolName: 'investigate', input: '{}' },
    { type: 'finish' as const, finishReason: { unified: 'tool-calls' as const, raw: 'tool_use' }, usage: stated },
  ]);

/** Stream step: the closing submit_result call. */
const streamSubmitStep = (id: string, stated = usage) =>
  convertArrayToReadableStream([
    { type: 'stream-start' as const, warnings: [] },
    { type: 'tool-call' as const, toolCallId: id, toolName: 'submit_result', input: '{"answer":"42"}' },
    { type: 'finish' as const, finishReason: { unified: 'tool-calls' as const, raw: 'tool_use' }, usage: stated },
  ]);

/**
 * A scripted model (investigate on step 1, submit_result on step 2) that answers both
 * call shapes and records, per shape, the prompts it was dispatched with.
 */
function buildScriptedModel(modelId: string) {
  const streamPrompts: CapturedPrompt[] = [];
  const generatePrompts: CapturedPrompt[] = [];
  let streamCalls = 0;
  let generateCalls = 0;
  const model = new MockLanguageModelV3({
    modelId,
    doStream: async ({ prompt }) => {
      streamPrompts.push(prompt as unknown as CapturedPrompt);
      streamCalls++;
      return { stream: streamCalls === 1 ? streamToolCallStep('tc-1') : streamSubmitStep('tc-2') };
    },
    doGenerate: async ({ prompt }) => {
      generatePrompts.push(prompt as unknown as CapturedPrompt);
      generateCalls++;
      return {
        content: [
          generateCalls === 1
            ? { type: 'tool-call' as const, toolCallId: 'tc-1', toolName: 'investigate', input: '{}' }
            : { type: 'tool-call' as const, toolCallId: 'tc-2', toolName: 'submit_result', input: '{"answer":"42"}' },
        ],
        finishReason: { unified: 'tool-calls' as const, raw: 'tool_use' },
        usage,
        warnings: [],
      };
    },
  });
  return {
    model,
    streamPrompts,
    generatePrompts,
    calls: () => ({ stream: streamCalls, generate: generateCalls }),
  };
}

function runLoop(model: MockLanguageModelV3) {
  const conversation = new Conversation({
    modelData: fixtureModelData,
    name: 'generate-object-tool-loop-test',
    logLevel: 'error',
    limits: { enforceLimits: false },
  });
  return conversation.generateObject<{ answer: string }>({
    messages: ['Investigate, then answer.'],
    model: model as never,
    schema: answerSchema,
    maxToolCalls: 5,
    tools: [investigateTool],
  });
}

/**
 * THE OUTPUT CEILING IS THE VENDOR'S. When the caller sets no `maxTokens`, each step of the loop asks for the
 * model's real maximum — the per-model number `@ai-sdk/anthropic` keeps in its own table (`getModelCapabilities`),
 * never a house map of ids: the map this replaced (2026-11-04) held Haiku 5.5 at 64k, half its maximum, and asked
 * the third generation for 64k it never had (an over-ask is a hard 400). The same number names the cap on a
 * length failure (`ObjectGenerationError`).
 */
describe("Conversation.generateObject tool loop — the output ceiling is the vendor's per-model maximum", () => {
  test.each([
    ['claude-haiku-5-5', 128_000],
    ['claude-sonnet-5-5', 128_000],
    ['claude-opus-4-5', 64_000],
    ['claude-haiku-4-5-20251001', 64_000],
    ['claude-3-haiku-20240307', 4_096],
  ] as Array<[string, number]>)(
    '%s: every step asks for %s output tokens',
    async (modelId, ceiling) => {
      const { model } = buildScriptedModel(modelId);
      const result = await runLoop(model);

      expect(result.object).toEqual({ answer: '42' });
      expect(model.doStreamCalls).toHaveLength(2);
      expect(model.doStreamCalls.map((call) => call.maxOutputTokens)).toEqual([ceiling, ceiling]);
    },
    TIMEOUT
  );
});

describe('Conversation.generateObject tool loop — request shape', () => {
  test(
    'dispatches every step through the streaming path, never doGenerate',
    async () => {
      const { model, calls } = buildScriptedModel('claude-fable-5');
      const result = await runLoop(model);

      expect(result.object).toEqual({ answer: '42' });
      expect(calls().stream).toBe(2);
      expect(calls().generate).toBe(0);
    },
    TIMEOUT
  );

  // The object's result reports the level word the request that produced it carried — on this road the submitting
  // step's, read from the body the provider package reports it sent (here step 1 left at high, step 2 at low).
  test(
    'the result reports the level its submitting step’s body carried — the last step’s',
    async () => {
      const { model } = buildScriptedModel('claude-opus-5-5');
      const scripted = model.doStream;
      const carried = [{ output_config: { effort: 'high' } }, { output_config: { effort: 'low' } }];
      model.doStream = async (options) => ({ ...(await scripted(options)), request: { body: carried.shift() } });
      const result = await runLoop(model);

      expect(result.object).toEqual({ answer: '42' });
      expect(result.carriedEffort).toBe('low');
    },
    TIMEOUT
  );

  test(
    'every Anthropic step carries cache breakpoints: last system + last two non-system messages',
    async () => {
      const { model, streamPrompts, generatePrompts } = buildScriptedModel('claude-fable-5');
      const result = await runLoop(model);
      expect(result.object).toEqual({ answer: '42' });

      // Both call shapes captured — assert on whichever the loop actually used, so this
      // test fails on missing MARKS (the caching bug), not on the call-shape change.
      const prompts = streamPrompts.length > 0 ? streamPrompts : generatePrompts;
      expect(prompts.length).toBe(2);

      for (const prompt of prompts) {
        // Exactly the writer-loop policy: last system message + rolling last two
        // non-system messages (Anthropic caps breakpoints at 4 total; shorter
        // prompts mark what exists).
        const nonSystemCount = prompt.filter((m) => m.role !== 'system').length;
        expect(markedCount(prompt)).toBe(1 + Math.min(2, nonSystemCount));
        const lastSystemIndex = prompt.map((m) => m.role).lastIndexOf('system');
        expect(cacheControlOf(prompt[lastSystemIndex])).toEqual({ type: 'ephemeral' });
        const nonSystemIndexes = prompt
          .map((m, i) => (m.role === 'system' ? -1 : i))
          .filter((i) => i >= 0)
          .slice(-2);
        for (const i of nonSystemIndexes) {
          expect(cacheControlOf(prompt[i])).toEqual({ type: 'ephemeral' });
        }
      }

      // Step 2 (post tool-result) must carry the full rolling set — the breakpoints are
      // what convert each step's re-sent context into cache reads.
      const step2 = prompts[1];
      expect(step2.length).toBeGreaterThan(prompts[0].length);
      expect(markedCount(step2)).toBe(3);
    },
    TIMEOUT
  );

  test(
    'non-Anthropic steps carry no Anthropic cache marks',
    async () => {
      const { model, streamPrompts, generatePrompts } = buildScriptedModel('gpt-5');
      const result = await runLoop(model);
      expect(result.object).toEqual({ answer: '42' });

      const prompts = streamPrompts.length > 0 ? streamPrompts : generatePrompts;
      expect(prompts.length).toBe(2);
      for (const prompt of prompts) {
        expect(markedCount(prompt)).toBe(0);
      }
    },
    TIMEOUT
  );
});

/**
 * THE LOOP'S USE IS HANDED OVER HOWEVER THE LOOP ENDS. Each step of the loop is a request the
 * provider answered; a loop that ends early (its caller stops it, a later request is refused, a
 * later step's stream breaks off) hands over the use of the steps it finished, once, before it
 * throws. A loop that ends with its answer hands over what it always did.
 */
describe('Conversation.generateObject tool loop — its use is handed over however it ends', () => {
  type EarlyEnd =
    | 'is stopped by its caller during its third step'
    | 'has its third request refused'
    | 'has its third step break off in the middle of a read';

  /** Two finished investigate steps, then a third request whose step never finishes. */
  const loopThat = (end: EarlyEnd, stop: AbortController) => {
    let requests = 0;
    return new MockLanguageModelV3({
      doStream: async ({ abortSignal }) => {
        requests++;
        if (requests <= 2) {
          return { stream: streamToolCallStep(`tc-${requests}`) };
        }
        if (end === 'has its third request refused') {
          throw new Error('The request was refused.');
        }
        const stopped = end === 'is stopped by its caller during its third step';
        if (stopped) {
          setTimeout(() => stop.abort(), 20);
        }
        return {
          stream: new ReadableStream<any>({
            start(controller) {
              controller.enqueue({ type: 'stream-start', warnings: [] });
              controller.enqueue({ type: 'text-start', id: 't1' });
              controller.enqueue({ type: 'text-delta', id: 't1', delta: 'Looking at the' });
              if (stopped) {
                // As a provider's stream does when its call is stopped: the read fails with an AbortError.
                abortSignal?.addEventListener(
                  'abort',
                  () => controller.error(Object.assign(new Error('aborted'), { name: 'AbortError' })),
                  { once: true }
                );
              }
            },
            pull(controller) {
              if (!stopped) {
                // As a lost connection does: the next read fails.
                controller.error(new Error('socket hang up'));
              }
            },
          }),
        };
      },
    });
  };

  const ends: EarlyEnd[] = [
    'is stopped by its caller during its third step',
    'has its third request refused',
    'has its third step break off in the middle of a read',
  ];
  test.each(ends)(
    'a loop that %s hands over the use of its two finished steps, once, before it throws',
    async (end) => {
      const stop = new AbortController();
      const handed: UsageData[] = [];
      const conversation = new Conversation({
        modelData: fixtureModelData,
        name: 'generate-object-tool-loop-early-end',
        logLevel: 'error',
        limits: { enforceLimits: false },
      });

      let handedWhenItThrew: number | undefined;
      await conversation
        .generateObject<{ answer: string }>({
          messages: ['Investigate, then answer.'],
          model: loopThat(end, stop) as never,
          schema: answerSchema,
          maxToolCalls: 5,
          tools: [investigateTool],
          abortSignal: stop.signal,
          onUsageData: async (usageData) => {
            handed.push(usageData);
          },
        })
        .then(
          () => undefined,
          () => {
            handedWhenItThrew = handed.length;
          }
        );

      // It threw, and its use had been handed over by then: two steps of 500 tokens in and 100 out.
      expect(handedWhenItThrew).toBe(1);
      expect(handed).toHaveLength(1);
      expect(handed[0].totalTokenUsage).toMatchObject({ inputTokens: 1_000, outputTokens: 200, totalTokens: 1_200 });
      expect(handed[0].totalCostUsd.totalUsd).toBeGreaterThan(0);
    },
    TIMEOUT
  );

  test(
    'a usage callback that throws at an early end does not hide the loop’s own failure',
    async () => {
      const conversation = new Conversation({
        modelData: fixtureModelData,
        name: 'generate-object-tool-loop-early-end',
        logLevel: 'error',
        limits: { enforceLimits: false },
      });
      const failure = await conversation
        .generateObject<{ answer: string }>({
          messages: ['Investigate, then answer.'],
          model: loopThat('has its third request refused', new AbortController()) as never,
          schema: answerSchema,
          maxToolCalls: 5,
          tools: [investigateTool],
          onUsageData: async () => {
            throw new Error('the caller could not keep it');
          },
        })
        .then(
          () => undefined,
          (error: Error) => error
        );

      expect(failure?.message).toBe('The request was refused.');
    },
    TIMEOUT
  );

  test(
    'a loop that ends with its answer hands over the numbers it always did',
    async () => {
      const handed: UsageData[] = [];
      const { model } = buildScriptedModel('claude-opus-4-8');
      const conversation = new Conversation({
        modelData: fixtureModelData,
        name: 'generate-object-tool-loop-clean-end',
        logLevel: 'error',
        limits: { enforceLimits: false },
      });
      const result = await conversation.generateObject<{ answer: string }>({
        messages: ['Investigate, then answer.'],
        model: model as never,
        schema: answerSchema,
        maxToolCalls: 5,
        tools: [investigateTool],
        onUsageData: async (usageData) => {
          handed.push(usageData);
        },
      });

      expect(result.object).toEqual({ answer: '42' });
      // Two steps of 500 tokens in and 100 out: handed over once, as one sum with no list of steps.
      expect(handed).toEqual([result.usage]);
      expect(result.usage.totalTokenUsage).toEqual({
        inputTokens: 1_000,
        cachedInputTokens: 0,
        cacheWriteTokens: 0,
        reasoningTokens: 0,
        outputTokens: 200,
        totalTokens: 1_200,
      });
      expect(result.usage.totalRequestsToAssistant).toBe(1);
      expect('steps' in result.usage).toBe(false);
    },
    TIMEOUT
  );

  test(
    'a loop’s price is the sum of its requests’ own prices, each at the rates of its own prompt’s size; it still lists no step and says one request',
    async () => {
      // A row with one size step: from 200,000 input tokens a whole request costs twice the row's own rates.
      const sizeStepRow: ModelApiCost = {
        inputUsdPer1M: 2.0,
        outputUsdPer1M: 6.0,
        promptSizeSteps: [{ fromInputTokens: 200_000, inputUsdPer1M: 4.0, outputUsdPer1M: 12.0 }],
      };
      // The first request is under the step (150,000 in) and the second is over it (250,000 in); each writes 100 out.
      const stated = (inputTokens: number) => ({
        inputTokens: { total: inputTokens, noCache: inputTokens, cacheRead: 0, cacheWrite: 0 },
        outputTokens: { total: 100, text: 100, reasoning: 0 },
      });
      let requests = 0;
      const model = new MockLanguageModelV3({
        doStream: async () => {
          requests++;
          return {
            stream:
              requests === 1 ? streamToolCallStep('tc-1', stated(150_000)) : streamSubmitStep('tc-2', stated(250_000)),
          };
        },
      });
      const conversation = new Conversation({
        modelData: { pricing: () => sizeStepRow },
        name: 'generate-object-tool-loop-size-step',
        logLevel: 'error',
        limits: { enforceLimits: false },
      });
      const result = await conversation.generateObject<{ answer: string }>({
        messages: ['Investigate, then answer.'],
        model: model as never,
        schema: answerSchema,
        maxToolCalls: 5,
        tools: [investigateTool],
      });

      expect(result.object).toEqual({ answer: '42' });
      expect(result.usage.totalTokenUsage).toMatchObject({ inputTokens: 400_000, outputTokens: 200 });
      // 150,000 at 2.0 and 100 at 6.0, then 250,000 at 4.0 and 100 at 12.0. Never the 400,000 of the
      // two as one request at the step's rates (1.6 in), nor all of it at the row's own (0.8 in).
      expect(result.usage.totalCostUsd.inputUsd).toBeCloseTo(0.3 + 1.0, 9);
      expect(result.usage.totalCostUsd.outputUsd).toBeCloseTo(0.0006 + 0.0012, 9);
      expect(result.usage.totalCostUsd.totalUsd).toBeCloseTo(1.3018, 9);
      expect(result.usage.totalRequestsToAssistant).toBe(1);
      expect('steps' in result.usage).toBe(false);
    },
    TIMEOUT
  );
});
