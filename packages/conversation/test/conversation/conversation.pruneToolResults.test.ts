import { MockLanguageModelV3, convertArrayToReadableStream } from 'ai/test';
import { encoding_for_model } from 'tiktoken';
import { Conversation, GenerateStreamParams, OutgoingRequest } from '../../src/Conversation';
import { ConversationSkill } from '../../src/ConversationSkill';
import { Function } from '../../src/Function';
import { MessageModerator } from '../../src/history/MessageModerator';
import { fixtureModelData } from './fixtureModelData';

type AnyMessage = { role: string; content: unknown };
type ConversationStatics = {
  pruneToolResultsOverBudget(
    messages: AnyMessage[],
    budget: number,
    evictionFloorRatio?: number,
    countTokens?: (text: string) => number
  ): AnyMessage[];
  TOOL_RESULT_PRUNED_PLACEHOLDER: string;
};
const statics = Conversation as unknown as ConversationStatics;
// Deterministic counter: 1 token per character.
const charCount = (text: string) => text.length;
const prune = (messages: AnyMessage[], budget: number, countTokens: (text: string) => number = charCount) =>
  statics.pruneToolResultsOverBudget(messages, budget, 0.75, countTokens);

const PLACEHOLDER = '[tool result pruned to fit the context budget — re-run the tool if you still need it]';

const textToolMessage = (id: string, tokens: number) => ({
  role: 'tool',
  content: [
    {
      type: 'tool-result',
      toolCallId: id,
      toolName: 'getThoughtContent',
      output: { type: 'text', value: 'x'.repeat(tokens) },
    },
  ],
});

const jsonToolMessage = (id: string, value: unknown) => ({
  role: 'tool',
  content: [{ type: 'tool-result', toolCallId: id, toolName: 'getTopics', output: { type: 'json', value } }],
});

const imageToolMessage = (id: string) => ({
  role: 'tool',
  content: [
    {
      type: 'tool-result',
      toolCallId: id,
      toolName: 'computer',
      output: { type: 'content', value: [{ type: 'media', data: `png-${id}`, mediaType: 'image/png' }] },
    },
  ],
});

const assistant = () => ({ role: 'assistant', content: 'calling a tool…' });

/**
 * A realistic accumulated tool loop: assistant/tool pairs, ending with the
 * trailing tool message the model has not yet responded to.
 */
const loop = (...toolMessages: AnyMessage[]): AnyMessage[] => {
  const out: AnyMessage[] = [{ role: 'user', content: 'go' }];
  for (const msg of toolMessages) {
    out.push(assistant(), msg);
  }
  return out;
};

const outputOf = (msg: AnyMessage, part = 0) => (msg.content as any[])[part].output;
// Tool messages sit at odd offsets after the user message: 2, 4, 6, …
const toolMsg = (messages: AnyMessage[], n: number) => messages[2 + n * 2];

describe('Conversation.pruneToolResultsOverBudget', () => {
  it('evicts the oldest results past the budget, down to the hysteresis floor', () => {
    // 4 × 100 tokens, budget 300 (floor 225). The 4th result crosses the budget →
    // evict r0 (live 300 > 225) and r1 (live 200 ≤ 225); r2 + trailing r3 stay.
    const messages = loop(
      textToolMessage('r0', 100),
      textToolMessage('r1', 100),
      textToolMessage('r2', 100),
      textToolMessage('r3', 100)
    );
    const result = prune(messages, 300);
    expect(outputOf(toolMsg(result, 0))).toEqual({ type: 'text', value: PLACEHOLDER });
    expect(outputOf(toolMsg(result, 1))).toEqual({ type: 'text', value: PLACEHOLDER });
    expect(outputOf(toolMsg(result, 2)).value).toBe('x'.repeat(100));
    expect(outputOf(toolMsg(result, 3)).value).toBe('x'.repeat(100));
  });

  it('uses the exact placeholder text', () => {
    expect(statics.TOOL_RESULT_PRUNED_PLACEHOLDER).toBe(PLACEHOLDER);
  });

  it('returns the input untouched while under budget', () => {
    const messages = loop(textToolMessage('r0', 100), textToolMessage('r1', 100));
    expect(prune(messages, 300)).toBe(messages);
  });

  it('hysteresis: holds byte-stable between epochs, then evicts a batch at the next crossing', () => {
    const results = [
      textToolMessage('r0', 100),
      textToolMessage('r1', 100),
      textToolMessage('r2', 100),
      textToolMessage('r3', 100),
    ];
    // Epoch 1 (as in the first test): r0 + r1 evicted, live 200.
    const stepN = prune(loop(...results), 300);

    // Next step appends r4 (live 300, ≤ budget): NO new eviction — the projection
    // of the shared prefix is identical to the previous step's (cache-stable).
    const stepN1 = prune(loop(...results, textToolMessage('r4', 100)), 300);
    for (let i = 0; i < 4; i++) {
      expect(outputOf(toolMsg(stepN1, i))).toEqual(outputOf(toolMsg(stepN, i)));
    }
    expect(outputOf(toolMsg(stepN1, 4)).value).toBe('x'.repeat(100));

    // r5 crosses again (live 400 > 300): evict r2 and r3 in one batch (live 200).
    const stepN2 = prune(loop(...results, textToolMessage('r4', 100), textToolMessage('r5', 100)), 300);
    expect(outputOf(toolMsg(stepN2, 2))).toEqual({ type: 'text', value: PLACEHOLDER });
    expect(outputOf(toolMsg(stepN2, 3))).toEqual({ type: 'text', value: PLACEHOLDER });
    expect(outputOf(toolMsg(stepN2, 4)).value).toBe('x'.repeat(100));
    expect(outputOf(toolMsg(stepN2, 5)).value).toBe('x'.repeat(100));
  });

  it('never evicts the trailing results the model has not responded to yet', () => {
    // A single huge trailing result far over budget: counted, but protected.
    const messages = loop(textToolMessage('huge', 1000));
    expect(prune(messages, 300)).toBe(messages);

    // With prior results present, only the prior ones are evicted.
    const withHistory = loop(textToolMessage('r0', 100), textToolMessage('huge', 1000));
    const result = prune(withHistory, 300);
    expect(outputOf(toolMsg(result, 0))).toEqual({ type: 'text', value: PLACEHOLDER });
    expect(outputOf(toolMsg(result, 1)).value).toBe('x'.repeat(1000));
  });

  it('counts json outputs and evicts them like text', () => {
    const bigJson = jsonToolMessage('r0', { rows: 'y'.repeat(200) });
    const messages = loop(bigJson, textToolMessage('r1', 100), textToolMessage('r2', 100));
    // JSON.stringify length ≈ 200 + wrapper; budget 250 → crossing at r1 evicts r0.
    const result = prune(messages, 250);
    expect(outputOf(toolMsg(result, 0))).toEqual({ type: 'text', value: PLACEHOLDER });
    expect(outputOf(toolMsg(result, 1)).value).toBe('x'.repeat(100));
  });

  it('ignores image (content-type) outputs and non-tool messages', () => {
    const image = imageToolMessage('shot');
    const user = { role: 'user', content: 'x'.repeat(5000) };
    const messages = [
      user,
      assistant(),
      image,
      assistant(),
      textToolMessage('r0', 100),
      assistant(),
      textToolMessage('r1', 100),
    ];
    // Image bytes and user bytes don't count toward the budget; text results are under it.
    expect(prune(messages, 300)).toBe(messages);
  });

  it('does not mutate the original messages when pruning', () => {
    const original = textToolMessage('r0', 100);
    const messages = loop(original, textToolMessage('r1', 300));
    const result = prune(messages, 300);
    expect(outputOf(original).value).toBe('x'.repeat(100));
    expect(outputOf(toolMsg(result, 0))).toEqual({ type: 'text', value: PLACEHOLDER });
  });

  it('zero or negative budget is a no-op', () => {
    const messages = loop(textToolMessage('r0', 100), textToolMessage('r1', 100));
    expect(prune(messages, 0)).toBe(messages);
    expect(prune(messages, -1)).toBe(messages);
  });

  it('memoizes token counts per part object (each result encoded once across steps)', () => {
    const counter = jest.fn(charCount);
    const results = [textToolMessage('r0', 100), textToolMessage('r1', 100), textToolMessage('r2', 100)];
    prune(loop(...results), 1000, counter);
    expect(counter).toHaveBeenCalledTimes(3);
    // Next step re-projects the same part objects plus one new result: only the
    // new result is encoded.
    prune(loop(...results, textToolMessage('r3', 100)), 1000, counter);
    expect(counter).toHaveBeenCalledTimes(4);
  });
});

/**
 * A SHORTENED REQUEST TO A CLAUDE MODEL SENDS BACK NO THINKING. Anthropic's newer models bind each thinking
 * block to the conversation that produced it, and refuse a request that sends a block back after an earlier
 * result changed. All of a conversation's thinking may be left out, so once a shortening replaced anything in a
 * request, that request holds no thinking part. No network: a scripted model runs the real loop, thinks at every
 * step, and the test reads what each request held as the provider saw it.
 */
describe('a request that shortened something sends a Claude model no thinking back', () => {
  const TIMEOUT = 30_000;
  const usage = {
    inputTokens: { total: 500, noCache: 500, cacheRead: 0, cacheWrite: 0 },
    outputTokens: { total: 100, text: 100, reasoning: 50 },
  };
  const encoder = encoding_for_model('gpt-4o');
  /** A tool result large enough to count: a few hundred tokens by the library's own counter. */
  const BIG = Array.from({ length: 100 }, (_, i) => `row ${i}: alpha beta gamma delta`).join('\n');
  const BIG_TOKENS = encoder.encode_ordinary(BIG).length;
  /** Two such results fit, the third crosses, and the floor (three quarters) then sets the oldest two aside. */
  const BUDGET = Math.floor(BIG_TOKENS * 2.5);
  const PIXEL =
    'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';

  /** One step of the scripted model: its thinking (signed, or the redacted kind), then tool calls or the answer. */
  type Step = { thinking: 'signed' | 'redacted'; calls?: string[]; text?: string };
  const stepStream = (step: Step, index: number) => {
    const id = `think-${index}`;
    const providerMetadata =
      step.thinking === 'signed'
        ? { anthropic: { signature: `signature-${index}` } }
        : { anthropic: { redactedData: `redacted-${index}` } };
    return convertArrayToReadableStream([
      { type: 'stream-start' as const, warnings: [] },
      { type: 'reasoning-start' as const, id, providerMetadata },
      ...(step.thinking === 'signed' ? [{ type: 'reasoning-delta' as const, id, delta: 'Working it out.' }] : []),
      { type: 'reasoning-end' as const, id, providerMetadata },
      ...(step.calls ?? []).map((toolName, call) => ({
        type: 'tool-call' as const,
        toolCallId: `call-${index}-${call}`,
        toolName,
        input: '{}',
      })),
      ...(step.text !== undefined
        ? [
            { type: 'text-start' as const, id: 'answer' },
            { type: 'text-delta' as const, id: 'answer', delta: step.text },
            { type: 'text-end' as const, id: 'answer' },
          ]
        : []),
      {
        type: 'finish' as const,
        finishReason: step.calls?.length
          ? { unified: 'tool-calls' as const, raw: 'tool_use' }
          : { unified: 'stop' as const, raw: 'end_turn' },
        usage,
      },
    ]);
  };

  /**
   * The reply: a scripted model of `provider` plays the steps; every request's prompt is kept as the provider saw it.
   * `limits` are the conversation's own; `call` is what the one call is given beside its messages and its model.
   */
  const reply = async (
    provider: string,
    modelId: string,
    steps: Step[],
    limits: { toolResultTokenBudget?: number; toolImageRetention?: number },
    call: Pick<GenerateStreamParams, 'toolResultTokenBudget'> = {}
  ): Promise<unknown[][]> => {
    const prompts: unknown[][] = [];
    const model = new MockLanguageModelV3({
      provider,
      modelId,
      doStream: async ({ prompt }) => {
        prompts.push(prompt as unknown[]);
        return { stream: stepStream(steps[prompts.length - 1], prompts.length) };
      },
    });
    const tool = (name: string, call: () => unknown): Function => ({
      definition: { name, description: `${name}.`, parameters: { type: 'object', properties: {} } },
      call: async () => call(),
    });
    const skill: ConversationSkill = {
      getId: () => 'shortened-requests-test-skill',
      getName: () => 'ShortenedRequestsTestSkill',
      getSystemMessages: () => [],
      getFunctions: () => [
        tool('read', () => BIG),
        tool('note', () => 'ok'),
        tool('look', () => [{ type: 'image_url', image_url: { url: PIXEL } }]),
      ],
      getMessageModerators: () => [] as MessageModerator[],
    };
    const conversation = new Conversation({
      modelData: fixtureModelData,
      name: 'shortened-requests-test',
      logLevel: 'error',
      limits: { enforceLimits: false },
      skills: [skill],
      ...limits,
    });
    const result = await conversation.generateResponse({ messages: ['go'], model: model as never, ...call });
    expect(result.text).toBe('done');
    expect(prompts).toHaveLength(steps.length);
    return prompts;
  };

  type PromptMessage = { role: string; content: unknown };
  type ResultPart = { type: string; output?: { type: string; value: unknown } };
  /** How many thinking parts a request held, over every assistant message of it. */
  const thinkingParts = (prompt: unknown[]): number =>
    (prompt as PromptMessage[])
      .filter((message) => message.role === 'assistant' && Array.isArray(message.content))
      .flatMap((message) => message.content as Array<{ type: string }>)
      .filter((part) => part.type === 'reasoning').length;
  /** Each tool result of a request, in order: whole, or replaced by a shortening. */
  const results = (prompt: unknown[]): Array<'whole' | 'replaced'> =>
    (prompt as PromptMessage[])
      .filter((message) => message.role === 'tool' && Array.isArray(message.content))
      .flatMap((message) => message.content as ResultPart[])
      .filter((part) => part.type === 'tool-result')
      .map((part) =>
        part.output?.type === 'text' && /pruned to fit|stale screenshot removed/.test(String(part.output.value))
          ? 'replaced'
          : 'whole'
      );
  /** What each request of a reply held: its thinking parts and its tool results. */
  const held = (prompts: unknown[][]) =>
    prompts.map((prompt) => ({ thinking: thinkingParts(prompt), results: results(prompt) }));

  /** Four reads one after another (the third crosses the budget), then the answer; the third step's thinking is the redacted kind. */
  const ONE_A_STEP: Step[] = [
    { thinking: 'signed', calls: ['read'] },
    { thinking: 'signed', calls: ['read'] },
    { thinking: 'redacted', calls: ['read'] },
    { thinking: 'signed', calls: ['note'] },
    { thinking: 'signed', text: 'done' },
  ];

  test(
    'once a tool result has been set aside in a reply, that request holds no thinking part and neither does the one after it; until then every thinking part goes back',
    async () => {
      const requests = held(
        await reply('anthropic.messages', 'claude-sonnet-5-6', ONE_A_STEP, { toolResultTokenBudget: BUDGET })
      );
      expect(requests).toEqual([
        { thinking: 0, results: [] },
        { thinking: 1, results: ['whole'] },
        { thinking: 2, results: ['whole', 'whole'] },
        // The third result crossed the budget: the oldest two are set aside, and no thinking goes back, of either kind.
        { thinking: 0, results: ['replaced', 'replaced', 'whole'] },
        // The replay sets the same two aside, so the thinking made since stays out as well.
        { thinking: 0, results: ['replaced', 'replaced', 'whole', 'whole'] },
      ]);
    },
    TIMEOUT
  );

  test(
    'three results that arrive in one step are set aside one request late, and the answer made while they were whole sends no thinking back either',
    async () => {
      const requests = held(
        await reply(
          'anthropic.messages',
          'claude-opus-5-6',
          [
            { thinking: 'signed', calls: ['read', 'read', 'read'] },
            { thinking: 'signed', calls: ['note'] },
            { thinking: 'signed', text: 'done' },
          ],
          { toolResultTokenBudget: BUDGET }
        )
      );
      expect(requests).toEqual([
        { thinking: 0, results: [] },
        // The three arrived together: none can be set aside before the model has read it, so nothing changed yet.
        { thinking: 1, results: ['whole', 'whole', 'whole'] },
        { thinking: 0, results: ['replaced', 'replaced', 'whole', 'whole'] },
      ]);
    },
    TIMEOUT
  );

  /**
   * A CALL MAY CARRY ITS OWN TOOL-RESULT BUDGET. One conversation can serve models whose windows differ several
   * times over, so a call may be given the number for its own requests: a number, or a function of the call's
   * first outgoing request. In every row the same three results arrive in one step, as in the case above.
   */
  const THREE_IN_ONE_STEP: Step[] = [
    { thinking: 'signed', calls: ['read', 'read', 'read'] },
    { thinking: 'signed', calls: ['note'] },
    { thinking: 'signed', text: 'done' },
  ];
  const ROOM_FOR_TEN = BIG_TOKENS * 10;
  /** Nothing is set aside, so every thinking part goes back. */
  const ALL_WHOLE = [
    { thinking: 0, results: [] },
    { thinking: 1, results: ['whole', 'whole', 'whole'] },
    { thinking: 2, results: ['whole', 'whole', 'whole', 'whole'] },
  ];
  /** The two oldest are replaced one request late, and that request holds no thinking part. */
  const TWO_REPLACED_ONE_REQUEST_LATE = [
    { thinking: 0, results: [] },
    { thinking: 1, results: ['whole', 'whole', 'whole'] },
    { thinking: 0, results: ['replaced', 'replaced', 'whole', 'whole'] },
  ];

  test.each<{
    row: string;
    /** The conversation's own number; it has none when this is absent. */
    conversation?: number;
    /** The call's own budget; `asked` takes every request a function is asked with. */
    own: (asked: OutgoingRequest[]) => NonNullable<GenerateStreamParams['toolResultTokenBudget']>;
    requests: typeof ALL_WHOLE;
    askedOnce?: true;
  }>([
    {
      row: 'the call’s answer wins over the conversation’s number',
      conversation: BUDGET,
      own: () => () => ROOM_FOR_TEN,
      requests: ALL_WHOLE,
    },
    {
      row: 'a call’s number acts as the conversation’s does',
      own: () => BUDGET,
      requests: TWO_REPLACED_ONE_REQUEST_LATE,
    },
    {
      row: 'a function is asked once, with the call’s first request, and its first answer is held',
      conversation: BUDGET,
      // Room for ten when first asked, and 1 (no room) from then on.
      own: (asked) => (request) => (asked.push(request) === 1 ? ROOM_FOR_TEN : 1),
      requests: ALL_WHOLE,
      askedOnce: true,
    },
  ])(
    'a call may carry its own tool-result budget: $row',
    async ({ conversation, own, requests, askedOnce }) => {
      const asked: OutgoingRequest[] = [];
      const sent = held(
        await reply(
          'anthropic.messages',
          'claude-opus-5-6',
          THREE_IN_ONE_STEP,
          { toolResultTokenBudget: conversation },
          { toolResultTokenBudget: own(asked) }
        )
      );
      if (askedOnce) {
        // Asked with the call's first request as it stood before the budget acted: no tool had run yet.
        expect(
          asked.map((request) => ({
            stepNumber: request.stepNumber,
            modelString: request.modelString,
            provider: request.provider,
            toolMessages: request.messages.filter((message) => message.role === 'tool').length,
          }))
        ).toEqual([{ stepNumber: 0, modelString: 'claude-opus-5-6', provider: 'anthropic', toolMessages: 0 }]);
      }
      expect(sent).toEqual(requests);
    },
    TIMEOUT
  );

  test(
    'a replaced screenshot leaves the thinking out the same way',
    async () => {
      const looks: Step[] = Array.from({ length: 5 }, () => ({ thinking: 'signed' as const, calls: ['look'] }));
      const requests = held(
        await reply('anthropic.messages', 'claude-sonnet-5-6', [...looks, { thinking: 'signed', text: 'done' }], {
          toolImageRetention: 1,
        })
      );
      expect(requests.map((request) => request.thinking)).toEqual([0, 1, 2, 3, 4, 0]);
      expect(requests[4].results).toEqual(['whole', 'whole', 'whole', 'whole']);
      expect(requests[5].results).toEqual(['replaced', 'replaced', 'replaced', 'replaced', 'whole']);
    },
    TIMEOUT
  );

  test(
    'a request to another provider keeps its thinking parts through the same shortening',
    async () => {
      const requests = held(await reply('openai.responses', 'gpt-5.5', ONE_A_STEP, { toolResultTokenBudget: BUDGET }));
      expect(requests.map((request) => request.thinking)).toEqual([0, 1, 2, 3, 4]);
      expect(requests[3].results).toEqual(['replaced', 'replaced', 'whole']);
    },
    TIMEOUT
  );

  test('an assistant message that held nothing but thinking is not sent as an empty message', () => {
    type Projection = {
      projectOutgoingStepMessages(
        messages: AnyMessage[],
        args: { provider: string; tools: object; modelString: string; shortened?: boolean }
      ): AnyMessage[];
    };
    const conversation = new Conversation({
      modelData: fixtureModelData,
      name: 'shortened-requests-empty-message-test',
      logLevel: 'error',
      limits: { enforceLimits: false },
    }) as unknown as Projection;
    const thought = { type: 'reasoning', text: '', providerOptions: { anthropic: { signature: 'signature' } } };
    const messages: AnyMessage[] = [
      { role: 'user', content: 'go' },
      { role: 'assistant', content: [thought] },
      { role: 'user', content: 'and then?' },
      { role: 'assistant', content: [thought, { type: 'text', text: 'This.' }] },
    ];
    const args = { provider: 'anthropic', tools: {}, modelString: 'claude-sonnet-5-6' };
    const sent = conversation.projectOutgoingStepMessages(messages, { ...args, shortened: true });
    expect(sent.map((message) => message.role)).toEqual(['user', 'user', 'assistant']);
    expect(sent[2].content).toEqual([{ type: 'text', text: 'This.' }]);
    // Nothing shortened: every message goes as it is.
    const whole = conversation.projectOutgoingStepMessages(messages, args);
    expect(whole.map((message) => message.content)).toEqual(messages.map((message) => message.content));
  });
});
