/**
 * Adapters from OpenAI-shape content parts (`ChatCompletionContentPart[]` — what
 * `@n3xah/chat-server` produces for UI uploads and what `getFiles`-style tool
 * factories return) to the Vercel AI SDK shapes used on the two seams where
 * content-part data must reach the model intact:
 *
 *   - User / assistant message content → `UserContent` shape
 *     (`Array<TextPart | ImagePart | FilePart>`).  Used by
 *     `Conversation.buildAiSdkMessages` when a message has array content.
 *
 *   - Tool result content → `ToolResultOutput.type: 'content'`'s `value` shape
 *     (`Array<{type: 'text'|'image-data'|'image-url'|...}>`).  Used by
 *     `Conversation.buildAiSdkTools` when a tool returns a
 *     `ChatCompletionMessageParamFactory` (e.g. `getFiles`) or a raw array of
 *     content parts.
 *
 * The two output shapes differ — messages use `{type:'image', image, mediaType}`
 * while tool-result content uses `{type:'image-data', data, mediaType}` — so the
 * helpers are siblings rather than one function with a mode switch.
 *
 * Without these adapters, images get stripped before reaching the provider
 * adapters (the legacy path collapsed `ChatCompletionContentPart[]` to a plain
 * string, and the default tool-result path JSON-stringified factory objects to
 * useless metadata blobs).  Providers like Anthropic then emit "I don't see an
 * image attached" even though the file is present a few layers upstream.
 */

import type { TextPart, ImagePart, FilePart } from '@ai-sdk/provider-utils';
import type { ChatCompletionContentPart, ChatCompletionMessageParam } from 'openai/resources/chat';
import { ChatCompletionMessageParamFactory } from './ChatCompletionMessageParamFactory';

/**
 * One entry in a `ToolResultOutput`'s `type: 'content'` value array. We support
 * the subset actually produced today: text, inlined image bytes (data URI),
 * external image URL, and a file's own bytes. Extend here when new inbound shapes appear.
 */
export type SdkToolResultContentPart =
  | { type: 'text'; text: string }
  | { type: 'image-data'; data: string; mediaType: string }
  | { type: 'image-url'; url: string }
  | { type: 'file-data'; data: string; mediaType: string; filename: string };

/**
 * A FILE HANDED TO THE MODEL AS THE FILE ITSELF: its own bytes, its media type and its name, beside the text to hand
 * in its place to a provider that does not take such a file as bytes. One part holds both forms, so whoever makes the
 * part never needs to know which provider will read it: the mapping below is the one place that knows which provider
 * takes which file (`FILE_TAKERS`), wherever a part can stand: in a message and in a tool's result.
 *
 * The shape is OpenAI's own `file` content part with two added fields (`media_type`, `fallback_text`). A file part
 * with no fallback text is not a part: an accepted list always maps whole, on every provider.
 *
 * A step a provider refused can be run again on another model (`GenerateStreamParams.refusalLadder`) over the
 * transcript as it was already built. A ladder whose rungs cross providers would hand one provider's form of this
 * part to another: keep such a ladder inside one provider, or among providers that take the same files.
 */
export type FileContentPart = {
  type: 'file';
  file: {
    /** The file's own bytes, base64 encoded. */
    file_data: string;
    /** The file's media type, as in `application/pdf`. */
    media_type: string;
    /** The file's name, as the provider is told it. */
    filename: string;
    /** What a provider that does not take this file as bytes is handed in its place. */
    fallback_text: string;
  };
};

/** The providers that take a file of each media type as its own bytes, in a message and in a tool's result. */
const FILE_TAKERS: Record<string, ReadonlySet<string>> = {
  'application/pdf': new Set(['anthropic', 'openai', 'google']),
};

type Target = 'user' | 'tool-result';

/** A factory recognized by shape alone: `instanceof` misses one that crossed a package boundary. */
type StructuralFactory = { create: () => unknown | Promise<unknown> };

/**
 * Stateless adapters between OpenAI-shape `ChatCompletionContentPart[]` and the
 * Vercel AI SDK's two distinct multimodal shapes (user-message parts vs.
 * tool-result content parts). All methods are static by design — there is no
 * per-conversation state — but they live on a class per this codebase's
 * "classes over modules of functions" convention.
 */
export class SdkContentParts {
  // ────────────────────────────────────────────────────────────
  // Public API
  // ────────────────────────────────────────────────────────────

  /**
   * Convert OpenAI-shape content parts into Vercel AI SDK user-message parts.
   * Drops parts it can't interpret. Empty input → empty output (the caller
   * decides whether to coerce back to a string for empty messages).
   *
   * `provider` is the provider the message is handed to (`routedProvider`): it decides whether a
   * {@link FileContentPart} goes as the file or as its fallback text. Absent, a file goes as its fallback text.
   */
  static toUserContentParts(
    parts: ReadonlyArray<ChatCompletionContentPart | FileContentPart>,
    provider?: string
  ): Array<TextPart | ImagePart | FilePart> {
    const out: Array<TextPart | ImagePart | FilePart> = [];
    for (const part of parts) {
      const mapped = SdkContentParts.mapPart(part, 'user', provider);
      if (mapped) {
        out.push(mapped as unknown as TextPart | ImagePart | FilePart);
      }
    }
    return out;
  }

  /**
   * Convert OpenAI-shape content parts into the value array for a
   * `ToolResultOutput.type: 'content'` payload. `provider` as in {@link toUserContentParts}.
   */
  static toToolResultContentParts(
    parts: ReadonlyArray<ChatCompletionContentPart | FileContentPart>,
    provider?: string
  ): SdkToolResultContentPart[] {
    const out: SdkToolResultContentPart[] = [];
    for (const part of parts) {
      const mapped = SdkContentParts.mapPart(part, 'tool-result', provider);
      if (mapped) {
        out.push(mapped as SdkToolResultContentPart);
      }
    }
    return out;
  }

  /**
   * Runtime shape-detection for tool return values: recognize both the legacy
   * `ChatCompletionMessageParamFactory` (async `create()` → messages with
   * content parts) and bare `ChatCompletionContentPart[]` arrays. Returns the
   * extracted content-parts array, or `undefined` when the tool returned
   * something that shouldn't be treated as structured content (primitives,
   * plain JSON objects, etc. — those flow through unchanged to preserve
   * backward-compat for tools that return strings/objects today).
   */
  static async extractContentPartsFromToolReturn(result: unknown): Promise<ChatCompletionContentPart[] | undefined> {
    if (!SdkContentParts.isStructuredToolReturn(result)) {
      return undefined;
    }

    // Direct array-of-parts: `[{type:'text',...}, {type:'image_url',...}]`.
    if (SdkContentParts.isContentPartArray(result)) {
      return result;
    }

    // Legacy factory shape — includes `getFiles`'s FileContentPartFactory.
    if (result instanceof ChatCompletionMessageParamFactory) {
      const messages = await result.create();
      return SdkContentParts.flattenMessageContentParts(messages);
    }

    // Some factories inherit via structural typing (`extends` across package
    // boundaries) and instanceof misses them. Duck-type fallback: async
    // `create()` that yields message-like objects.
    if (SdkContentParts.hasCreate(result)) {
      try {
        const produced = await result.create();
        if (Array.isArray(produced)) {
          // Could be an array of messages OR an array of parts.
          if (produced.length > 0 && SdkContentParts.looksLikeContentPart(produced[0])) {
            return produced as ChatCompletionContentPart[];
          }
          return SdkContentParts.flattenMessageContentParts(produced as ChatCompletionMessageParam[]);
        }
      } catch {
        // Not a factory after all — fall through to `undefined`.
      }
    }

    return undefined;
  }

  /**
   * THE shape detection for tool return values — its one owner. True for a value
   * `extractContentPartsFromToolReturn` would read as structured content: a
   * non-empty `ChatCompletionContentPart[]`, a `ChatCompletionMessageParamFactory`,
   * or an object with a `create()` (a factory typed structurally across a package
   * boundary). Synchronous, and it never calls `create()`.
   *
   * An array is content parts only when EVERY element is a part `mapPart` can carry
   * to the model (a text part with a string `text`; an `image_url` part with a
   * non-empty `image_url.url`; a file part with its bytes, type, name and fallback
   * text) — so an accepted array always maps to as many parts as
   * it has elements, never to an empty result. The elements' `type` alone decides
   * nothing: a list of plain records whose `type` happens to be 'text' or 'file' is
   * data. One element that is not a valid part makes the whole array data (the strict
   * reading): it is serialized whole, and no element is dropped on its way to the model.
   *
   * Anything that carries a tool's return value on its way to the executor — a
   * tool that calls another tool on the model's behalf, like `SkillDispatcherSkill`'s
   * `useSkill` — asks this before it serializes the value, and hands a structured
   * one through UNCHANGED: the executor owns the one conversion. Serializing it
   * first turns a picture into its base64 text; the model never sees the picture
   * and the bytes are counted as input text.
   */
  static isStructuredToolReturn(
    result: unknown
  ): result is ChatCompletionContentPart[] | ChatCompletionMessageParamFactory | StructuralFactory {
    if (result == null) {
      return false;
    }
    return (
      SdkContentParts.isContentPartArray(result) ||
      result instanceof ChatCompletionMessageParamFactory ||
      SdkContentParts.hasCreate(result)
    );
  }

  // ────────────────────────────────────────────────────────────
  // Private helpers
  // ────────────────────────────────────────────────────────────

  private static isContentPartArray(result: unknown): result is ChatCompletionContentPart[] {
    if (!Array.isArray(result) || result.length === 0) {
      return false;
    }
    // `for…of` reads a hole in a sparse list as `undefined`, exactly as the mapping loops do;
    // `every` would skip it, accept the list, and the hole would map to no part.
    for (const part of result) {
      if (!SdkContentParts.isMappablePart(part)) {
        return false;
      }
    }
    return true;
  }

  /**
   * A part this class can carry to the model: valid is exactly what `mapPart` maps, so the two cannot drift. No
   * provider is named: a part maps on every provider or on none (a file maps to itself or to its fallback text).
   */
  private static isMappablePart(part: unknown): boolean {
    return SdkContentParts.mapPart(part, 'tool-result', undefined) !== undefined;
  }

  private static hasCreate(result: unknown): result is StructuralFactory {
    return typeof (result as { create?: unknown }).create === 'function';
  }

  private static mapPart(
    part: unknown,
    target: Target,
    provider: string | undefined
  ): Record<string, unknown> | undefined {
    if (typeof part !== 'object' || part == null) {
      return undefined;
    }
    const p = part as Record<string, unknown>;

    if (p.type === 'text' && typeof p.text === 'string') {
      return { type: 'text', text: p.text };
    }

    // A file as itself (`FileContentPart`): the file's bytes on a provider that takes its type, with its name; its
    // fallback text on any other. Without all four fields it is not a part.
    if (p.type === 'file') {
      const file = SdkContentParts.fileOf(p.file);
      if (!file) {
        return undefined;
      }
      if (!provider || !FILE_TAKERS[file.media_type]?.has(provider)) {
        return { type: 'text', text: file.fallback_text };
      }
      return target === 'user'
        ? { type: 'file', data: file.file_data, mediaType: file.media_type, filename: file.filename }
        : { type: 'file-data', data: file.file_data, mediaType: file.media_type, filename: file.filename };
    }

    // OpenAI's `image_url` part:
    //   { type: 'image_url', image_url: { url, detail? } }
    // `url` is either a data URI (`data:image/png;base64,...`) or a plain https URL.
    if (p.type === 'image_url') {
      const imageUrlField = p.image_url as { url?: unknown } | undefined;
      const url = typeof imageUrlField?.url === 'string' ? imageUrlField.url : undefined;
      if (!url) {
        return undefined;
      }
      const parsed = SdkContentParts.parseDataUri(url);
      if (parsed) {
        return target === 'user'
          ? { type: 'image', image: parsed.data, mediaType: parsed.mediaType }
          : { type: 'image-data', data: parsed.data, mediaType: parsed.mediaType };
      }
      return target === 'user' ? { type: 'image', image: url } : { type: 'image-url', url };
    }

    return undefined;
  }

  /** A file part's own fields, when it holds all four as non-empty strings (the fallback text may be any string but none). */
  private static fileOf(file: unknown): FileContentPart['file'] | undefined {
    if (typeof file !== 'object' || file == null) {
      return undefined;
    }
    const f = file as Record<string, unknown>;
    const filled = (value: unknown): value is string => typeof value === 'string' && value.length > 0;
    if (!filled(f.file_data) || !filled(f.media_type) || !filled(f.filename) || !filled(f.fallback_text)) {
      return undefined;
    }
    return { file_data: f.file_data, media_type: f.media_type, filename: f.filename, fallback_text: f.fallback_text };
  }

  private static parseDataUri(url: string): { mediaType: string; data: string } | undefined {
    if (!url.startsWith('data:')) {
      return undefined;
    }
    const comma = url.indexOf(',');
    if (comma < 0) {
      return undefined;
    }
    // head: `image/png;base64` or `image/png`
    const head = url.slice(5, comma);
    const data = url.slice(comma + 1);
    const mediaType = head.split(';')[0] || 'application/octet-stream';
    return { mediaType, data };
  }

  private static looksLikeContentPart(p: unknown): boolean {
    if (typeof p !== 'object' || p == null) {
      return false;
    }
    const t = (p as { type?: unknown }).type;
    return t === 'text' || t === 'image_url' || t === 'image' || t === 'file' || t === 'input_audio';
  }

  private static flattenMessageContentParts(
    messages: ChatCompletionMessageParam[]
  ): ChatCompletionContentPart[] | undefined {
    const out: ChatCompletionContentPart[] = [];
    for (const msg of messages) {
      if (Array.isArray(msg?.content)) {
        for (const part of msg.content as ChatCompletionContentPart[]) {
          out.push(part);
        }
      } else if (typeof msg?.content === 'string' && msg.content.length > 0) {
        out.push({ type: 'text', text: msg.content });
      }
    }
    return out.length > 0 ? out : undefined;
  }
}
