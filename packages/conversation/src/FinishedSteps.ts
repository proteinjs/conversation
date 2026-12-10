import type { LanguageModelUsage } from 'ai';

/**
 * The steps a turn's calls finished, as the library itself saw each one finish: the ONE record
 * every usage sum handed to a caller is worked out from, the running one after each step and the
 * final one at the turn's end.
 *
 * A turn makes one call a round, and a side request is a call too. Each call adds a step when the
 * step finishes and says when its stream has ended, however it ended (it closed, it was stopped, it
 * failed). So the record holds the use of every finished step whether or not the call lived to
 * state a total of its own, and the final sum waits for nothing but the calls' streams to end. A
 * stream ends only after the hook at its last finished step has returned, so the final sum is
 * handed over after every running one.
 *
 * A step that was still in flight when its call ended states no use and is not in the record.
 */
export class FinishedSteps<Step extends { usage?: LanguageModelUsage }> {
  private readonly calls: Array<{ model: string; steps: Step[]; ended: Promise<void> }> = [];

  /**
   * A call to `model` begins. Its steps are listed after those of every call begun before it.
   * `add` takes each step as it finishes; `endsWith` takes what settles when the call's stream has
   * ended.
   */
  begin(model: string): { add: (step: Step) => void; endsWith: (streamEnd: PromiseLike<unknown>) => void } {
    let streamEnded!: () => void;
    const call = { model, steps: [] as Step[], ended: new Promise<void>((resolve) => (streamEnded = resolve)) };
    this.calls.push(call);
    return {
      add: (step) => {
        call.steps.push(step);
      },
      endsWith: (streamEnd) => {
        Promise.resolve(streamEnd).then(streamEnded, streamEnded);
      },
    };
  }

  /** Every step finished so far: the calls in the order they began, a call's steps in the order they finished. */
  steps(): Step[] {
    return this.calls.flatMap((call) => call.steps);
  }

  /**
   * The use of every step finished so far.
   *
   * A call's steps are added as the client library adds them into a call's own total: a count no
   * step states stays unstated, and a count some steps state is their sum. The calls are then
   * added count by count, an unstated count as zero and an unstated total as input plus output.
   * For a call that ended normally this is the total the client library states for it.
   */
  sum(): LanguageModelUsage {
    return FinishedSteps.sumOf(this.calls);
  }

  /**
   * The same use told apart by the model each call ran on, with the model of each listed step: a
   * step that one model refused and another ran again is priced at its own model's price.
   * `sums` holds each model's use in the order the models first ran; `stepModels` goes with
   * `steps()`, entry for entry.
   */
  byModel(): { sums: Array<{ model: string; usage: LanguageModelUsage }>; stepModels: string[] } {
    const models = this.calls.map((call) => call.model).filter((model, at, all) => all.indexOf(model) === at);
    return {
      sums: models.map((model) => ({
        model,
        usage: FinishedSteps.sumOf(this.calls.filter((call) => call.model === model)),
      })),
      stepModels: this.calls.flatMap((call) => call.steps.map(() => call.model)),
    };
  }

  /** Settles when every call begun, those begun while it waited too, has seen its stream end. */
  async settled(): Promise<void> {
    let seen: number;
    do {
      seen = this.calls.length;
      await Promise.all(this.calls.map((call) => call.ended));
    } while (this.calls.length !== seen);
  }

  private static sumOf(calls: Array<{ steps: Array<{ usage?: LanguageModelUsage }> }>): LanguageModelUsage {
    const summed = calls
      .map((call) => call.steps.reduce<StatedCounts>(FinishedSteps.addStep, {}))
      .reduce<SummedCounts>(
        (acc, call) => ({
          inputTokens: acc.inputTokens + (call.inputTokens ?? 0),
          outputTokens: acc.outputTokens + (call.outputTokens ?? 0),
          totalTokens: acc.totalTokens + (call.totalTokens ?? (call.inputTokens ?? 0) + (call.outputTokens ?? 0)),
          inputTokenDetails: {
            cacheReadTokens: acc.inputTokenDetails.cacheReadTokens + (call.cacheReadTokens ?? 0),
            cacheWriteTokens: acc.inputTokenDetails.cacheWriteTokens + (call.cacheWriteTokens ?? 0),
          },
          outputTokenDetails: {
            reasoningTokens: acc.outputTokenDetails.reasoningTokens + (call.reasoningTokens ?? 0),
          },
        }),
        {
          inputTokens: 0,
          outputTokens: 0,
          totalTokens: 0,
          inputTokenDetails: { cacheReadTokens: 0, cacheWriteTokens: 0 },
          outputTokenDetails: { reasoningTokens: 0 },
        }
      );
    return summed as LanguageModelUsage;
  }

  private static addStep(sum: StatedCounts, step: { usage?: LanguageModelUsage }): StatedCounts {
    const usage = step.usage;
    return {
      inputTokens: FinishedSteps.add(sum.inputTokens, usage?.inputTokens),
      outputTokens: FinishedSteps.add(sum.outputTokens, usage?.outputTokens),
      totalTokens: FinishedSteps.add(sum.totalTokens, usage?.totalTokens),
      cacheReadTokens: FinishedSteps.add(sum.cacheReadTokens, usage?.inputTokenDetails?.cacheReadTokens),
      cacheWriteTokens: FinishedSteps.add(sum.cacheWriteTokens, usage?.inputTokenDetails?.cacheWriteTokens),
      reasoningTokens: FinishedSteps.add(sum.reasoningTokens, usage?.outputTokenDetails?.reasoningTokens),
    };
  }

  /** Two counts as the client library adds them: unstated only when neither is stated. */
  private static add(a: number | undefined, b: number | undefined): number | undefined {
    return a == null && b == null ? undefined : (a ?? 0) + (b ?? 0);
  }
}

/** The counts a usage sum reads, each as stated so far (unstated until some step states it). */
type StatedCounts = {
  inputTokens?: number;
  outputTokens?: number;
  totalTokens?: number;
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
  reasoningTokens?: number;
};

/** The same counts added over every call, each a number, in the shape a usage carries them. */
type SummedCounts = {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  inputTokenDetails: { cacheReadTokens: number; cacheWriteTokens: number };
  outputTokenDetails: { reasoningTokens: number };
};
