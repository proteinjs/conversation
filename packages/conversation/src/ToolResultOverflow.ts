import { randomUUID } from 'crypto';
import type { ToolSet } from 'ai';
import type { Logger } from '@proteinjs/logger';
import type { Function } from './Function';

/** A tool result set aside WHOLE — what the consumer's store keeps and what the read tool opens. */
export type ToolResultRecord = {
  /** The tool call's id — the pointer the transcript carries and the read tool takes. */
  id: string;
  toolName: string;
  /** The call's arguments as the model gave them (a store may bound its own copy). */
  input: unknown;
  /** The whole result as text: a string result verbatim, any other value as its JSON. */
  text: string;
  chars: number;
  lines: number;
  /** The count of `text` in the encoder every budgeting layer shares (o200k). */
  tokens: number;
  /**
   * Why it was set aside: larger than the per-result ceiling when the tool returned it, or
   * evicted from the outgoing request by the per-turn budget (`toolResultTokenBudget`).
   */
  reason: 'over-ceiling' | 'over-budget';
};

/** The consumer's durable keep of a set-aside result (an artifact, a file — its own record). */
export type ToolResultStore = {
  keep(record: ToolResultRecord): Promise<void> | void;
};

/**
 * The per-result ceiling on what a tool result may carry INTO the conversation whole, and the
 * store that keeps the whole when one is set aside (see {@link ToolResultOverflow}).
 */
export type ToolResultCeiling = {
  /** The largest result that enters the transcript whole, in tokens of the shared (o200k) encoder. */
  tokensPerResult: number;
  /**
   * The durable keep. Optional: without one the whole lives in the conversation's own registry
   * for the conversation's lifetime, which is all the model's read door needs.
   */
  store?: ToolResultStore;
};

/** The arguments of the read tool ({@link ToolResultOverflow.READ_TOOL_NAME}). */
export type ReadToolResultArgs = {
  id: string;
  /** 1-based first line of the range (default 1). */
  from?: number;
  /**
   * The part of line `from` at which the range starts, when that line is long and is read in parts
   * (1-based, default 1). It means nothing with `find`.
   */
  part?: number;
  /** Lines in the range, or matches for a search (default 200, at most 1,000); a part of a long line counts as one. */
  lines?: number;
  /**
   * Literal text to search for (case-insensitive) — the matching lines with their numbers, instead of a
   * range; of a long line, the parts that hold a match.
   */
  find?: string;
};

/**
 * One piece of a kept result as the read tool hands it out: a whole line, or, where a line is longer
 * than the head's length, one of its consecutive parts of at most that length.
 */
type ReadPiece = {
  /** The line's 1-based number in the kept text. It never changes, however the line is read. */
  line: number;
  /** The piece's 1-based place in its line; 1 of 1 for a whole line. */
  part: number;
  parts: number;
  /** Where the piece begins in its line (0 for a whole line and for a first part). */
  at: number;
  text: string;
};

/** The symbol `buildAiSdkTools` stashes resolved multimodal content parts under (a registry symbol, shared by key). */
export const MULTIMODAL_TOOL_RESULT: unique symbol = Symbol.for('conversation.tool.multimodal');

type TextPartLike = { type?: string; text?: string };

/**
 * AN OVERSIZED TOOL RESULT NEVER ENTERS THE CONVERSATION WHOLE — the categorical law for every
 * tool the loop executes in-process (function tools and provider-defined tools alike), never a
 * special case for one tool. A loop resends every prior step's results on every step, and one
 * result can be larger than a model's whole window (a listing of forty thousand paths counted
 * over a million tokens by itself, 2026-09-29): nothing downstream can bound what has already
 * been appended, so the bound sits where the result is produced.
 *
 * Over the ceiling, the result is SET ASIDE: the whole is kept (the conversation's registry for
 * the model's read door; the consumer's store for its durable record — nothing is lost, nothing
 * is trimmed away) and the transcript gets its head and a pointer. The model opens the whole
 * through {@link READ_TOOL_NAME}: a range of lines, or a search for literal text. The per-turn
 * budget's eviction ({@link evicted}) hands out the same pointer, so a result evicted from the
 * request is re-openable instead of gone.
 *
 * THE READ TOOL RETURNS THE PART THAT WAS ASKED FOR. A kept result is read in pieces: a line, or,
 * where a line is longer than the head's length, one of its consecutive parts, written with its
 * line's number and its place in the line. A read is itself bound by the ceiling, so a read that
 * returned whole lines could come back larger than the ceiling, be set aside again under the
 * read's own id, and show the model the head once more, whatever it asked: a result that is one
 * long line, and every result that is not a string (one line, its JSON), could never be read past
 * its head. Read in pieces, no read is larger than the ceiling and none comes back set aside.
 */
export class ToolResultOverflow {
  static readonly READ_TOOL_NAME = 'read_tool_result';

  private static readonly HEAD_LINES = 40;
  /** The head's length in characters, and the length of one part of a long line as the read tool hands it out. */
  private static readonly HEAD_CHARS = 4_000;
  private static readonly READ_LINES_DEFAULT = 200;
  private static readonly READ_LINES_MAX = 1_000;

  /** How many times this call has read each kept result, by its id: this object is made once for a call. */
  private readonly readsById = new Map<string, number>();

  constructor(
    private readonly args: {
      ceiling: ToolResultCeiling;
      /** The conversation's registry of set-aside results — shared across its calls so a later call's read finds an earlier set-aside. */
      registry: Map<string, ToolResultRecord>;
      countTokens: (text: string) => number;
      logger: Logger;
    }
  ) {}

  /** Every tool that executes in-process gets its output bounded — a tool without `execute` (a server tool) rides untouched. */
  wrapTools(tools: ToolSet): ToolSet {
    const wrapped: ToolSet = {};
    for (const [name, tool] of Object.entries(tools)) {
      const execute = (tool as { execute?: unknown }).execute;
      if (typeof execute !== 'function') {
        wrapped[name] = tool;
        continue;
      }
      wrapped[name] = {
        ...tool,
        execute: async (input: unknown, options?: { toolCallId?: string }) => {
          const output = await (execute as (input: unknown, options?: unknown) => Promise<unknown>)(input, options);
          return this.bound(output, { toolCallId: options?.toolCallId ?? randomUUID(), toolName: name, input });
        },
      } as ToolSet[string];
    }
    return wrapped;
  }

  /** The tool the model opens a set-aside result with. */
  readFunction(): Function {
    return {
      definition: {
        name: ToolResultOverflow.READ_TOOL_NAME,
        description:
          'Open a tool result that was set aside because it was too large to enter the conversation whole. ' +
          'Read a range of its lines (from, lines) or search it for literal text (find). ' +
          'A line longer than 4,000 characters is read in parts: each part is marked with its line and its place ' +
          'in the line, a range can start at a part (from, part), and a search returns the parts that hold a match. ' +
          'The message that replaced the result names its id.',
        parameters: {
          type: 'object',
          properties: {
            id: { type: 'string', description: 'The set-aside result’s id, as the message that replaced it names it.' },
            from: { type: 'number', description: '1-based first line to read (default 1).' },
            part: {
              type: 'number',
              description:
                'The part of line `from` to start at, when that line is long and is read in parts (1-based, default 1). Not used with find.',
            },
            lines: {
              type: 'number',
              description:
                'How many lines to read, or how many matches to return (default 200, at most 1000). A part of a long line counts as one.',
            },
            find: {
              type: 'string',
              description:
                'Literal text to search for (case-insensitive): returns the matching lines with their numbers instead of a range; of a long line, the parts that hold a match.',
            },
          },
          required: ['id'],
          additionalProperties: false,
        },
      },
      call: async (args: ReadToolResultArgs) => this.read(args),
    };
  }

  /**
   * What replaces a result the per-turn budget evicts from the outgoing request: the whole is
   * registered (and kept by the store, detached — a projection never waits on I/O) and the
   * pointer comes back as the placeholder's text. Idempotent per tool call.
   */
  evicted(part: { toolCallId?: string; toolName?: string; input?: unknown }, text: string): string {
    const id = part.toolCallId ?? randomUUID();
    let record = this.args.registry.get(id);
    if (!record) {
      record = this.record({ id, toolName: part.toolName ?? 'tool', input: part.input, text, reason: 'over-budget' });
      this.args.registry.set(id, record);
      // The first time this result is set aside for the budget: ids, names and counts, never its text.
      this.args.logger.info({
        message: 'Tool result set aside: over the tool-result budget',
        obj: { id: record.id, toolName: record.toolName, tokens: record.tokens, lines: record.lines },
      });
      const store = this.args.ceiling.store;
      if (store) {
        void Promise.resolve()
          .then(() => store.keep(record!))
          .catch((error: unknown) => {
            this.args.logger.warn({
              message: 'The store did not keep an evicted tool result',
              obj: { id, error: error instanceof Error ? error.message : String(error) },
            });
          });
      }
    }
    return (
      `[Tool result set aside to fit the context budget: ${record.toolName}, ${ToolResultOverflow.n(record.tokens)} tokens ` +
      `over ${ToolResultOverflow.n(record.lines)} lines. The whole is kept as tool result "${id}" — read it with ` +
      `${ToolResultOverflow.READ_TOOL_NAME} (id, from, lines) or search it with ${ToolResultOverflow.READ_TOOL_NAME} (id, find).]`
    );
  }

  /** The record the registry holds and the store keeps. */
  private record(args: {
    id: string;
    toolName: string;
    input: unknown;
    text: string;
    reason: ToolResultRecord['reason'];
  }): ToolResultRecord {
    return {
      id: args.id,
      toolName: args.toolName,
      input: args.input,
      text: args.text,
      chars: args.text.length,
      lines: ToolResultOverflow.lineCount(args.text),
      tokens: this.args.countTokens(args.text),
      reason: args.reason,
    };
  }

  /**
   * The bound at the tool's return: a result whose text is over the ceiling is set aside and its
   * head + pointer go back in its place. A multimodal result keeps its image parts and has its
   * text parts replaced; a result with no text form (a streaming tool's iterable) rides untouched.
   */
  private async bound(
    output: unknown,
    call: { toolCallId: string; toolName: string; input: unknown }
  ): Promise<unknown> {
    const text = ToolResultOverflow.textOf(output);
    if (text === undefined) {
      return output;
    }
    const tokens = this.args.countTokens(text);
    if (tokens <= this.args.ceiling.tokensPerResult) {
      return output;
    }
    const record: ToolResultRecord = {
      ...this.record({ id: call.toolCallId, toolName: call.toolName, input: call.input, text, reason: 'over-ceiling' }),
      tokens,
    };
    this.args.registry.set(record.id, record);
    await this.args.ceiling.store?.keep(record);
    this.args.logger.info({
      message: 'Tool result set aside: over the per-result ceiling',
      obj: {
        id: record.id,
        toolName: record.toolName,
        tokens,
        lines: record.lines,
        ceiling: this.args.ceiling.tokensPerResult,
      },
    });
    const placeholder = this.setAsideText(record);
    if (ToolResultOverflow.isMultimodal(output)) {
      const parts = (output as Record<symbol, TextPartLike[]>)[MULTIMODAL_TOOL_RESULT];
      return {
        [MULTIMODAL_TOOL_RESULT]: [...parts.filter((p) => p.type !== 'text'), { type: 'text', text: placeholder }],
      };
    }
    return placeholder;
  }

  private setAsideText(record: ToolResultRecord): string {
    return (
      `[Tool result set aside: ${ToolResultOverflow.n(record.tokens)} tokens over ${ToolResultOverflow.n(record.lines)} lines is ` +
      `past the ${ToolResultOverflow.n(this.args.ceiling.tokensPerResult)}-token limit for one result. The whole is kept as ` +
      `tool result "${record.id}" — read it with ${ToolResultOverflow.READ_TOOL_NAME} (id, from, lines) or search it ` +
      `with ${ToolResultOverflow.READ_TOOL_NAME} (id, find). It begins:\n${ToolResultOverflow.head(record.text)}]`
    );
  }

  /**
   * The read door: a range of numbered pieces, or the pieces of a literal search that hold a match — never
   * more than the ceiling. A piece is a line, or one part of a line longer than the head's length; a range
   * returns up to `lines` pieces from line `from` and its part `part`, and its header says which lines it
   * holds and, when it ends inside a long line, the line and part to continue from.
   */
  private read(args: ReadToolResultArgs): string {
    const record = this.args.registry.get(String(args.id ?? ''));
    if (!record) {
      return `No set-aside tool result has id "${String(args.id ?? '')}".`;
    }
    this.noteRead(record);
    const pieces = ToolResultOverflow.pieces(record.text);
    const total = pieces[pieces.length - 1].line;
    const limit = ToolResultOverflow.clamp(
      args.lines ?? ToolResultOverflow.READ_LINES_DEFAULT,
      1,
      ToolResultOverflow.READ_LINES_MAX
    );
    if (typeof args.find === 'string' && args.find.length > 0) {
      const find = args.find;
      const matching = ToolResultOverflow.matching(pieces, find);
      return this.withinCeiling(
        matching.slice(0, limit),
        (shown) =>
          `Matches for "${find}" in tool result "${record.id}" (${record.toolName}, ${ToolResultOverflow.n(total)} lines): ${ToolResultOverflow.n(shown.length)} of ${ToolResultOverflow.n(matching.length)} shown.`
      );
    }
    const from = ToolResultOverflow.clamp(Math.floor(args.from ?? 1), 1, total);
    const first = pieces.findIndex((piece) => piece.line === from);
    const start = first + ToolResultOverflow.clamp(Math.floor(args.part ?? 1), 1, pieces[first].parts) - 1;
    return this.withinCeiling(pieces.slice(start, start + limit), (shown) => {
      const head = shown[0];
      const last = shown[shown.length - 1];
      return (
        `Lines ${ToolResultOverflow.n(head.line)}–${ToolResultOverflow.n(last.line)} of ${ToolResultOverflow.n(total)} (tool result "${record.id}", ${record.toolName}).` +
        (head.part > 1 ? ` It starts at part ${head.part} of line ${head.line}.` : '') +
        (last.part < last.parts
          ? ` Line ${last.line} goes on: continue with from ${last.line}, part ${last.part + 1}.`
          : '')
      );
    });
  }

  /**
   * A read is itself a tool result: it stays under the ceiling. Its pieces are halved from the end until it
   * fits, and the cut names the line and part to continue from. While the text is over the ceiling there is
   * more than one piece to halve, for any ceiling larger than one piece (the head assumes as much of itself).
   */
  private withinCeiling(pieces: ReadPiece[], header: (shown: ReadPiece[]) => string): string {
    let shown = pieces;
    let text = [header(shown), ...shown.map(ToolResultOverflow.written)].join('\n');
    while (this.args.countTokens(text) > this.args.ceiling.tokensPerResult && shown.length > 1) {
      shown = shown.slice(0, Math.max(1, Math.floor(shown.length / 2)));
      const next = pieces[shown.length];
      text = [
        header(shown),
        ...shown.map(ToolResultOverflow.written),
        `[cut at the ${ToolResultOverflow.n(this.args.ceiling.tokensPerResult)}-token limit after ${ToolResultOverflow.n(shown.length)} of the ${ToolResultOverflow.n(pieces.length)} asked for — continue with from ${next.line}${next.parts > 1 ? `, part ${next.part}` : ''}]`,
      ].join('\n');
    }
    return text;
  }

  /**
   * One line at info for each read of a kept result: its id, its tool, why it was kept, how many times this
   * call has read it and how many reads this call has made. Never a result's text, never a search's words. A
   * read whose kept result is itself a result of the read tool is a call reading the same thing again.
   */
  private noteRead(record: ToolResultRecord): void {
    const readsOfThisResult = (this.readsById.get(record.id) ?? 0) + 1;
    this.readsById.set(record.id, readsOfThisResult);
    let readsByThisCall = 0;
    this.readsById.forEach((count) => {
      readsByThisCall += count;
    });
    this.args.logger.info({
      message: 'Kept tool result read',
      obj: { id: record.id, toolName: record.toolName, reason: record.reason, readsOfThisResult, readsByThisCall },
    });
  }

  /**
   * A result's text form — what the model reads of it: a string verbatim, a multimodal result's
   * text parts, anything else as its JSON; none for a value with no text form (a streaming tool's
   * iterable). The ceiling judges a result by this text, and the per-step usage measures it by
   * the same text, so the two agree on a result's size.
   */
  static textOf(output: unknown): string | undefined {
    if (typeof output === 'string') {
      return output;
    }
    if (output === undefined || output === null) {
      return undefined;
    }
    if (ToolResultOverflow.isMultimodal(output)) {
      const parts = (output as Record<symbol, TextPartLike[]>)[MULTIMODAL_TOOL_RESULT];
      const texts = parts.filter((p) => p.type === 'text' && typeof p.text === 'string').map((p) => p.text as string);
      return texts.length > 0 ? texts.join('\n') : undefined;
    }
    if (typeof output === 'object' && Symbol.asyncIterator in (output as object)) {
      return undefined;
    }
    try {
      return JSON.stringify(output) ?? String(output);
    } catch {
      return String(output);
    }
  }

  private static isMultimodal(output: unknown): boolean {
    return (
      typeof output === 'object' &&
      output !== null &&
      MULTIMODAL_TOOL_RESULT in (output as object) &&
      Array.isArray((output as Record<symbol, unknown>)[MULTIMODAL_TOOL_RESULT])
    );
  }

  private static head(text: string): string {
    const lines = text.split('\n').slice(0, ToolResultOverflow.HEAD_LINES).join('\n');
    return lines.length > ToolResultOverflow.HEAD_CHARS ? `${lines.slice(0, ToolResultOverflow.HEAD_CHARS)}…` : lines;
  }

  private static lineCount(text: string): number {
    return text.length === 0 ? 0 : text.split('\n').length;
  }

  /** A kept text as the read door hands it out, piece by piece, in order. A line's number is the text's own. */
  private static pieces(text: string): ReadPiece[] {
    const pieces: ReadPiece[] = [];
    text.split('\n').forEach((line, index) => {
      const starts = ToolResultOverflow.partStarts(line);
      starts.forEach((at, p) => {
        pieces.push({
          line: index + 1,
          part: p + 1,
          parts: starts.length,
          at,
          text: line.slice(at, p + 1 < starts.length ? starts[p + 1] : line.length),
        });
      });
    });
    return pieces;
  }

  /**
   * Where each part of a line begins: one part for a line within the head's length, else consecutive
   * parts of at most that length, never cut between the two halves of one character.
   */
  private static partStarts(line: string): number[] {
    const starts = [0];
    while (line.length - starts[starts.length - 1] > ToolResultOverflow.HEAD_CHARS) {
      let next = starts[starts.length - 1] + ToolResultOverflow.HEAD_CHARS;
      const code = line.charCodeAt(next);
      if (code >= 0xdc00 && code <= 0xdfff) {
        next--;
      }
      starts.push(next);
    }
    return starts;
  }

  /**
   * The pieces that hold a match of `find` (case-insensitive), in order. A line matches as it always did;
   * of a long line, each part a match touches is returned, so a match that crosses two parts returns both.
   */
  private static matching(pieces: ReadPiece[], find: string): ReadPiece[] {
    const needle = find.toLowerCase();
    const matching: ReadPiece[] = [];
    for (let i = 0; i < pieces.length; i += pieces[i].parts) {
      const ofLine = pieces.slice(i, i + pieces[i].parts);
      const line = ofLine
        .map((piece) => piece.text)
        .join('')
        .toLowerCase();
      const hit = new Set<ReadPiece>();
      let p = 0;
      for (let at = line.indexOf(needle); at !== -1 && hit.size < ofLine.length; at = line.indexOf(needle, at + 1)) {
        while (p < ofLine.length - 1 && ofLine[p].at + ofLine[p].text.length <= at) {
          p++;
        }
        for (let q = p; q < ofLine.length && (q === p || ofLine[q].at < at + needle.length); q++) {
          hit.add(ofLine[q]);
        }
      }
      ofLine.forEach((piece) => {
        if (hit.has(piece)) {
          matching.push(piece);
        }
      });
    }
    return matching;
  }

  /** A piece as the read door writes it: a whole line with its number; a part with its line's number and its place in the line. */
  private static written(piece: ReadPiece): string {
    return piece.parts === 1
      ? `${piece.line}: ${piece.text}`
      : `${piece.line} (part ${piece.part} of ${piece.parts}): ${piece.text}`;
  }

  private static clamp(value: number, min: number, max: number): number {
    return Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : min;
  }

  private static n(value: number): string {
    return new Intl.NumberFormat('en-US').format(value);
  }
}
