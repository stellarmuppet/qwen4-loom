// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 chat protocol encoder, streaming channel scanner, tool-call codec and
// canonical transcript builder in direct C++/loomcxx.
//
// The rendering and channel semantics match the publisher's reference
// encoding_qwen4.py and the archived preview program/text/qwen3_8/chat.loom
// with Qwen4 framing (<think>/</think> and tool_call tokens are control
// tokens, tool results are role=tool turns).

#include "../service.h"

struct ParsedJson {
  Bytes fields;
  int type;
  long long count;
};

struct EncodeResult {
  Bytes tokens;
  long long count;
};

struct JsonField {
  long long begin;
  long long length;
  long long kind;
  bool found;
};

struct JsonValue {
  Bytes raw;
  long long kind;
  bool found;
};

[[loom::import("json")]] ParsedJson members(ConstBytes value);
[[loom::import("json")]] long long unescape(ConstBytes source, long long offset,
                                             long long length, Bytes target,
                                             long long target_offset);
[[loom::import("json")]] double parse_f64(ConstBytes source, long long offset,
                                          long long length);
[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);
[[loom::import("input")]] EncodeResult encode(ConstBytes text, int flags,
                                              long long capacity);
[[loom::import("tools")]] Bytes parse_xml(ConstBytes schemas, ConstBytes xml,
                                          long long truncated);

using ByteView =
    loom::type::view<loom::type::shape<loom::type::dynamic>,
                     const unsigned char>;
using MutableByteView =
    loom::type::view<loom::type::shape<loom::type::dynamic>, unsigned char>;

static constexpr long long kJsonString = 0;
static constexpr long long kJsonNumber = 1;
static constexpr long long kJsonObject = 2;
static constexpr long long kJsonArray = 3;
static constexpr long long kJsonTrue = 4;
static constexpr long long kJsonFalse = 5;
static constexpr long long kJsonNull = 6;
static constexpr long long kJsonUndefined = 7;
static constexpr int kJsonObjectType = 2;
static constexpr int kJsonArrayType = 3;

static ConstBytes lit(const unsigned char* data) {
  return loom::buffer::root(data);
}

static ConstBytes as_const(Bytes value) {
  return loom::buffer::cast<const unsigned char>(value);
}

static Bytes empty_bytes() {
  Offset zero{0};
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(zero);
  return loom::buffer::root(pointer);
}

static Offset offset_from(long long value) {
  loom::assume(loom::predicate::range(value, 0, 9223372036854775807LL));
  return loom::offset::cast(value);
}

static long long byte_length(ConstBytes value) {
  return loom::offset::cast<long long>(loom::buffer::length(value));
}

static ByteView byte_view(ConstBytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static MutableByteView mutable_byte_view(Bytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static unsigned char load_byte(ByteView view, long long position) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  return loom::view::load(view, at);
}

static void store_byte(MutableByteView view, long long position, int value) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  loom::view::store(static_cast<unsigned char>(value), view, at);
}

static int byte_at(ConstBytes text, long long position) {
  ByteView view = byte_view(text);
  return static_cast<int>(load_byte(view, position));
}

static bool bytes_equal(ConstBytes a, ConstBytes b) {
  Offset a_length = loom::buffer::length(a);
  Offset b_length = loom::buffer::length(b);
  if (a_length != b_length) return false;
  Offset zero{0};
  int compared = loom::buffer::compare::bytes(a, zero, b, zero, a_length);
  return compared == 0;
}

static bool marker_at(ConstBytes text, long long at, ConstBytes marker) {
  long long length = byte_length(text);
  long long marker_length = byte_length(marker);
  bool fits_at = at >= 0 && at <= length;
  bool fits = marker_length <= length - at;
  if (!(fits_at && fits)) return false;
  Offset zero{0};
  Offset start = offset_from(at);
  Offset size = offset_from(marker_length);
  return loom::buffer::compare::bytes(text, start, marker, zero, size) == 0;
}

static Bytes copy_range(ConstBytes source, long long begin, long long length) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  Offset start = offset_from(begin);
  Offset size = offset_from(length);
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(size);
  Bytes result = loom::buffer::root(pointer);
  Offset zero{0};
  loom::buffer::copy(source, start, result, zero, size);
  return result;
}

static Bytes copy_bytes(ConstBytes source) {
  return copy_range(source, 0, byte_length(source));
}

static Bytes join2(ConstBytes a, ConstBytes b) {
  Offset a_length = loom::buffer::length(a);
  Offset b_length = loom::buffer::length(b);
  Offset total = a_length + b_length;
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(total);
  Bytes result = loom::buffer::root(pointer);
  Offset zero{0};
  loom::buffer::copy(a, zero, result, zero, a_length);
  loom::buffer::copy(b, zero, result, a_length, b_length);
  return result;
}

static Bytes join3(ConstBytes a, ConstBytes b, ConstBytes c) {
  return join2(as_const(join2(a, b)), c);
}

static Bytes join4(ConstBytes a, ConstBytes b, ConstBytes c, ConstBytes d) {
  return join2(as_const(join3(a, b, c)), d);
}

static Bytes join5(ConstBytes a, ConstBytes b, ConstBytes c, ConstBytes d,
                   ConstBytes e) {
  return join2(as_const(join4(a, b, c, d)), e);
}

static void check_valid(bool condition, const unsigned char* diagnostic) {
  require(static_cast<int>(condition), lit(diagnostic));
}

// Decode one JSON string span (source bytes without surrounding quotes).
static Bytes decode_span(ConstBytes source, long long begin, long long length) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  Offset capacity = offset_from(length);
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(capacity);
  Bytes storage = loom::buffer::root(pointer);
  long long zero64 = 0;
  long long used = unescape(source, begin, length, storage, zero64);
  return copy_range(as_const(storage), zero64, used);
}

static Bytes value_span_copy(ConstBytes source, long long begin,
                             long long length, long long kind) {
  if (kind == kJsonString) return decode_span(source, begin, length);
  return copy_range(source, begin, length);
}

// Validate that every key in an object has a decodable JSON escape sequence.
static bool key_matches(ConstBytes source, long long begin, long long length,
                        ConstBytes key) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  bool escaped = false;
  for (long long i = 0; i < length; i = i + 1) {
    if (byte_at(source, begin + i) == 92) {
      escaped = true;
      i = length;
    }
  }
  if (!escaped) {
    long long key_length = byte_length(key);
    if (length != key_length) return false;
    Offset source_origin = offset_from(begin);
    Offset key_origin{0};
    Offset size = offset_from(length);
    return loom::buffer::compare::bytes(source, source_origin, key, key_origin,
                                        size) == 0;
  }
  Bytes decoded = decode_span(source, begin, length);
  return bytes_equal(as_const(decoded), key);
}

// Last matching JSON object member, matching native json lookup semantics.
static JsonField find_field(ConstBytes object, ConstBytes key) {
  ParsedJson table = members(object);
  long long count_value = table.count;
  loom::assume(loom::predicate::range(count_value, 0, 2147483647LL));
  Index count = loom::index::cast(count_value);
  auto fields_i64 = loom::buffer::cast<long long>(table.fields);
  auto rows = loom::buffer::view<loom::type::dynamic, 5>(
      fields_i64, Offset{0}, loom::type::indices{count});
  JsonField result{0, 0, 0, false};
  Index zero{0};
  Index one{1};
  for (Index i = zero; i < count; i = i + one) {
    loom::assume(loom::predicate::lt(i, count));
    long long key_begin = loom::view::load(rows, i, Index{0});
    long long key_length = loom::view::load(rows, i, Index{1});
    if (key_matches(object, key_begin, key_length, key)) {
      result.begin = loom::view::load(rows, i, Index{2});
      result.length = loom::view::load(rows, i, Index{3});
      result.kind = loom::view::load(rows, i, Index{4});
      result.found = true;
    }
  }
  return result;
}

static JsonValue field_value(ConstBytes object, ConstBytes key) {
  JsonField field = find_field(object, key);
  if (!field.found) return {empty_bytes(), kJsonUndefined, false};
  Bytes raw = value_span_copy(object, field.begin, field.length, field.kind);
  return {raw, field.kind, true};
}

static JsonValue member_at(ConstBytes source, ParsedJson table,
                           long long ordinal) {
  long long count_value = table.count;
  loom::assume(loom::predicate::range(count_value, 1, 2147483647LL));
  loom::assume(loom::predicate::range(ordinal, 0, 2147483647LL));
  Index count = loom::index::cast(count_value);
  Index at = loom::index::cast(ordinal);
  loom::assume(loom::predicate::lt(at, count));
  auto fields_i64 = loom::buffer::cast<long long>(table.fields);
  auto rows = loom::buffer::view<loom::type::dynamic, 5>(
      fields_i64, Offset{0}, loom::type::indices{count});
  long long begin = loom::view::load(rows, at, Index{2});
  long long length = loom::view::load(rows, at, Index{3});
  long long kind = loom::view::load(rows, at, Index{4});
  Bytes raw = value_span_copy(source, begin, length, kind);
  return {raw, kind, true};
}

static Bytes member_key(ConstBytes source, ParsedJson table, long long ordinal) {
  long long count_value = table.count;
  loom::assume(loom::predicate::range(count_value, 1, 2147483647LL));
  loom::assume(loom::predicate::range(ordinal, 0, 2147483647LL));
  Index count = loom::index::cast(count_value);
  Index at = loom::index::cast(ordinal);
  loom::assume(loom::predicate::lt(at, count));
  auto fields_i64 = loom::buffer::cast<long long>(table.fields);
  auto rows = loom::buffer::view<loom::type::dynamic, 5>(
      fields_i64, Offset{0}, loom::type::indices{count});
  long long begin = loom::view::load(rows, at, Index{0});
  long long length = loom::view::load(rows, at, Index{1});
  return decode_span(source, begin, length);
}

static Bytes json_quote(ConstBytes text) {
  ByteView view = byte_view(text);
  long long size = byte_length(text);
  long long capacity = 2;
  for (long long i = 0; i < size; i = i + 1) {
    int byte = static_cast<int>(load_byte(view, i));
    bool short_escape =
        byte == 34 || byte == 92 || byte == 8 || byte == 9 || byte == 10 ||
        byte == 12 || byte == 13;
    if (short_escape) {
      capacity = capacity + 2;
    } else if (byte < 32) {
      capacity = capacity + 6;
    } else {
      capacity = capacity + 1;
    }
  }
  Offset output_bytes = offset_from(capacity);
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(output_bytes);
  Bytes output = loom::buffer::root(pointer);
  MutableByteView output_view = mutable_byte_view(output);
  long long position = 0;
  store_byte(output_view, position, 34);
  position = position + 1;
  for (long long i = 0; i < size; i = i + 1) {
    int byte = static_cast<int>(load_byte(view, i));
    if (byte == 34 || byte == 92) {
      store_byte(output_view, position, 92);
      position = position + 1;
      store_byte(output_view, position, byte);
      position = position + 1;
    } else if (byte == 8 || byte == 9 || byte == 10 || byte == 12 ||
               byte == 13) {
      int escaped = 98;
      if (byte == 9) escaped = 116;
      if (byte == 10) escaped = 110;
      if (byte == 12) escaped = 102;
      if (byte == 13) escaped = 114;
      store_byte(output_view, position, 92);
      position = position + 1;
      store_byte(output_view, position, escaped);
      position = position + 1;
    } else if (byte < 32) {
      int high = byte >> 4;
      int low = byte & 15;
      int high_char = high < 10 ? 48 + high : 97 + high - 10;
      int low_char = low < 10 ? 48 + low : 97 + low - 10;
      store_byte(output_view, position, 92);
      store_byte(output_view, position + 1, 117);
      store_byte(output_view, position + 2, 48);
      store_byte(output_view, position + 3, 48);
      store_byte(output_view, position + 4, high_char);
      store_byte(output_view, position + 5, low_char);
      position = position + 6;
    } else {
      store_byte(output_view, position, byte);
      position = position + 1;
    }
  }
  store_byte(output_view, position, 34);
  return output;
}

static Bytes value_tojson(JsonValue value);

static Bytes object_tojson(ConstBytes object) {
  ParsedJson table = members(object);
  long long count = table.count;
  if (count == 0) return copy_bytes(lit(loom::buffer::constant("{}")));
  ParsedJson copy = table;
  Bytes result = copy_bytes(lit(loom::buffer::constant("{")));
  for (long long i = 0; i < count; i = i + 1) {
    if (i != 0) {
      result = join2(as_const(result), lit(loom::buffer::constant(", ")));
    }
    Bytes key = member_key(object, copy, i);
    JsonValue item = member_at(object, copy, i);
    result = join2(as_const(result), as_const(json_quote(as_const(key))));
    result = join2(as_const(result), lit(loom::buffer::constant(": ")));
    result = join2(as_const(result), as_const(value_tojson(item)));
  }
  return join2(as_const(result), lit(loom::buffer::constant("}")));
}

static Bytes array_tojson(ConstBytes array) {
  ParsedJson table = members(array);
  long long count = table.count;
  if (count == 0) return copy_bytes(lit(loom::buffer::constant("[]")));
  ParsedJson copy = table;
  Bytes result = copy_bytes(lit(loom::buffer::constant("[")));
  for (long long i = 0; i < count; i = i + 1) {
    if (i != 0) {
      result = join2(as_const(result), lit(loom::buffer::constant(", ")));
    }
    JsonValue item = member_at(array, copy, i);
    result = join2(as_const(result), as_const(value_tojson(item)));
  }
  return join2(as_const(result), lit(loom::buffer::constant("]")));
}

static Bytes canonical_number(ConstBytes raw) {
  if (bytes_equal(raw, lit(loom::buffer::constant("-0")))) {
    return copy_bytes(lit(loom::buffer::constant("0")));
  }
  return copy_bytes(raw);
}

static Bytes value_tojson(JsonValue value) {
  if (value.kind == kJsonString) return json_quote(as_const(value.raw));
  if (value.kind == kJsonNumber) return canonical_number(as_const(value.raw));
  if (value.kind == kJsonObject) return object_tojson(as_const(value.raw));
  if (value.kind == kJsonArray) return array_tojson(as_const(value.raw));
  if (value.kind == kJsonTrue) {
    return copy_bytes(lit(loom::buffer::constant("true")));
  }
  if (value.kind == kJsonFalse) {
    return copy_bytes(lit(loom::buffer::constant("false")));
  }
  if (value.kind == kJsonNull) {
    return copy_bytes(lit(loom::buffer::constant("null")));
  }
  return empty_bytes();
}

// Python _as_text: strings pass through unchanged; every other JSON value is
// serialized with json.dumps(ensure_ascii=False) spacing.
static Bytes value_text(JsonValue value) {
  if (value.kind == kJsonString) return copy_bytes(as_const(value.raw));
  return value_tojson(value);
}

// Python str.strip() subset used by the reference encoder (ASCII whitespace
// plus the common Unicode whitespace widths the old C++ frontend supported).
static long long whitespace_width(ConstBytes text, long long position) {
  long long size = byte_length(text);
  int first = byte_at(text, position);
  if ((first >= 9 && first <= 13) || (first >= 28 && first <= 32)) return 1;
  long long remaining = size - position;
  if (remaining >= 2) {
    int second = byte_at(text, position + 1);
    if (first == 194 && (second == 133 || second == 160)) return 2;
    if (remaining >= 3) {
      int third = byte_at(text, position + 2);
      if (first == 225 && second == 154 && third == 128) return 3;
      if (first == 226 && second == 128 && third >= 128 && third <= 138) {
        return 3;
      }
      if (first == 226 && second == 129 && third == 159) return 3;
      if (first == 226 && second == 128 &&
          (third == 168 || third == 169 || third == 175)) {
        return 3;
      }
      if (first == 227 && second == 128 && third == 128) return 3;
    }
  }
  return 0;
}

static Bytes trim_text(ConstBytes text) {
  long long size = byte_length(text);
  long long begin = 0;
  bool scanning = true;
  while (scanning && begin < size) {
    long long width = whitespace_width(text, begin);
    if (width == 0) {
      scanning = false;
    } else {
      begin = begin + width;
    }
  }
  long long end = begin;
  long long position = begin;
  while (position < size) {
    long long width = whitespace_width(text, position);
    if (width == 0) {
      position = position + 1;
      end = position;
    } else {
      position = position + width;
    }
  }
  return copy_range(text, begin, end - begin);
}

static bool is_space_ascii(int byte) {
  return byte == 32 || (byte >= 9 && byte <= 13);
}

// Preview qwen38_chat_is_query: empty queries count; only a complete trimmed
// <tool_response>...</tool_response> wrapper is excluded.
static bool is_real_user_query(ConstBytes text) {
  long long size = byte_length(text);
  long long begin = 0;
  while (begin < size && is_space_ascii(byte_at(text, begin))) begin = begin + 1;
  long long end = size;
  while (end > begin && is_space_ascii(byte_at(text, end - 1))) end = end - 1;
  long long trimmed = end - begin;
  ConstBytes open = lit(loom::buffer::constant("<tool_response>"));
  ConstBytes close = lit(loom::buffer::constant("</tool_response>"));
  long long open_length = byte_length(open);
  long long close_length = byte_length(close);
  if (trimmed >= open_length + close_length) {
    bool prefix_ok = marker_at(text, begin, open);
    bool suffix_ok = marker_at(text, end - close_length, close);
    if (prefix_ok && suffix_ok) return false;
  }
  return true;
}

// --- Content / reasoning / tool call rendering ---------------------------

static Bytes render_content_parts(ConstBytes content, long long kind) {
  if (kind == kJsonUndefined || kind == kJsonNull) return empty_bytes();
  if (kind == kJsonString) return copy_bytes(content);
  if (kind == kJsonArray) {
    Bytes result = empty_bytes();
    ParsedJson table = members(content);
    long long count = table.count;
    ParsedJson copy = table;
    for (long long i = 0; i < count; i = i + 1) {
      JsonValue part = member_at(content, copy, i);
      if (part.kind == kJsonString) {
        result = join2(as_const(result), as_const(part.raw));
      } else if (part.kind == kJsonObject) {
        ConstBytes part_raw = as_const(part.raw);
        JsonValue type =
            field_value(part_raw, lit(loom::buffer::constant("type")));
        bool is_text = !type.found ||
                       (type.kind == kJsonNull) ||
                       (type.kind == kJsonString &&
                        bytes_equal(as_const(type.raw),
                                    lit(loom::buffer::constant("text"))));
        if (is_text) {
          JsonValue text =
              field_value(part_raw, lit(loom::buffer::constant("text")));
          if (text.found && text.kind == kJsonString) {
            result = join2(as_const(result), as_const(text.raw));
          }
        } else {
          check_valid(type.kind == kJsonString,
                      loom::buffer::constant("unsupported content part type"));
          ConstBytes type_text = as_const(type.raw);
          if (bytes_equal(type_text, lit(loom::buffer::constant("image"))) ||
              bytes_equal(type_text,
                          lit(loom::buffer::constant("image_url")))) {
            result = join2(
                as_const(result),
                lit(loom::buffer::constant(
                    "<|vision_start|><|image_pad|><|vision_end|>")));
          } else if (bytes_equal(type_text,
                                 lit(loom::buffer::constant("video"))) ||
                     bytes_equal(type_text,
                                 lit(loom::buffer::constant("video_url")))) {
            result = join2(
                as_const(result),
                lit(loom::buffer::constant(
                    "<|vision_start|><|video_pad|><|vision_end|>")));
          } else if (bytes_equal(type_text,
                                 lit(loom::buffer::constant("audio"))) ||
                     bytes_equal(type_text,
                                 lit(loom::buffer::constant("audio_url")))) {
            result = join2(
                as_const(result),
                lit(loom::buffer::constant(
                    "<|audio_start|><|audio_pad|><|audio_end|>")));
          } else {
            check_valid(false,
                        loom::buffer::constant(
                            "unsupported content part type"));
          }
        }
      } else {
        result =
            join2(as_const(result), as_const(value_text(part)));
      }
    }
    return result;
  }
  return value_text(JsonValue{copy_bytes(content), kind, true});
}

static Bytes render_content(ConstBytes content, long long kind) {
  return render_content_parts(content, kind);
}

static Bytes render_reasoning(ConstBytes content, long long kind) {
  if (kind == kJsonUndefined || kind == kJsonNull) return empty_bytes();
  if (kind == kJsonString) return copy_bytes(content);
  if (kind == kJsonArray) {
    Bytes result = empty_bytes();
    ParsedJson table = members(content);
    long long count = table.count;
    ParsedJson copy = table;
    for (long long i = 0; i < count; i = i + 1) {
      JsonValue part = member_at(content, copy, i);
      if (part.kind == kJsonString) {
        result = join2(as_const(result), as_const(part.raw));
      } else if (part.kind == kJsonObject) {
        ConstBytes part_raw = as_const(part.raw);
        JsonValue type =
            field_value(part_raw, lit(loom::buffer::constant("type")));
        bool is_text = !type.found || type.kind == kJsonNull ||
                       (type.kind == kJsonString &&
                        bytes_equal(as_const(type.raw),
                                    lit(loom::buffer::constant("text"))));
        if (is_text) {
          JsonValue text =
              field_value(part_raw, lit(loom::buffer::constant("text")));
          if (text.found && text.kind == kJsonString) {
            result = join2(as_const(result), as_const(text.raw));
          }
        } else {
          result = join2(as_const(result), as_const(value_text(part)));
        }
      } else {
        result = join2(as_const(result), as_const(value_text(part)));
      }
    }
    return result;
  }
  return value_text(JsonValue{copy_bytes(content), kind, true});
}

// --- Tool-call history formatting ----------------------------------------

struct ToolArgs {
  // Values are either a JSON string (decoded) or an already-canonical JSON
  // value. The renderer writes them directly.
  JsonValue key;
  Bytes value;
  bool value_is_string;
};

static void check_identifier(ConstBytes name) {
  long long length = byte_length(name);
  bool valid_length = length >= 1 && length <= 128;
  check_valid(valid_length,
              loom::buffer::constant(
                  "tool function name must be 1 to 128 bytes"));
  ByteView view = byte_view(name);
  bool valid = true;
  for (long long i = 0; i < length; i = i + 1) {
    int byte = static_cast<int>(load_byte(view, i));
    bool letter = (byte >= 'a' && byte <= 'z') ||
                  (byte >= 'A' && byte <= 'Z');
    bool digit = byte >= '0' && byte <= '9';
    bool punct = byte == '_' || byte == '-' || byte == '.';
    if (!(letter || digit || punct)) {
      valid = false;
      i = length;
    }
  }
  check_valid(valid,
              loom::buffer::constant(
                  "tool function name must contain only ASCII letters, digits, "
                  "'_', '-', or '.'"));
}

static Bytes render_tool_call_body(ConstBytes name, ConstBytes arguments,
                                   bool validate) {
  if (validate) check_identifier(name);
  Bytes body = copy_bytes(lit(loom::buffer::constant("<tool_call>\n<function=")));
  body = join2(as_const(body), name);
  body = join2(as_const(body), lit(loom::buffer::constant(">\n")));
  Bytes trimmed = trim_text(arguments);
  long long trimmed_length = byte_length(as_const(trimmed));
  if (trimmed_length > 0) {
    ParsedJson table = members(as_const(trimmed));
    check_valid(table.type == kJsonObjectType,
                loom::buffer::constant("tool arguments must be one JSON object"));
    long long count = table.count;
    ParsedJson copy = table;
    ConstBytes raw = as_const(trimmed);
    for (long long i = 0; i < count; i = i + 1) {
      Bytes key = member_key(raw, copy, i);
      JsonValue item = member_at(raw, copy, i);
      if (validate) check_identifier(as_const(key));
      body = join3(as_const(body),
                   lit(loom::buffer::constant("<parameter=")), as_const(key));
      body = join2(as_const(body), lit(loom::buffer::constant(">\n")));
      Bytes value = item.kind == kJsonString ? item.raw : value_tojson(item);
      body = join2(as_const(body), as_const(value));
      body = join2(as_const(body),
                   lit(loom::buffer::constant("\n</parameter>\n")));
    }
  }
  body = join2(as_const(body),
               lit(loom::buffer::constant("</function>\n</tool_call>")));
  return body;
}

static Bytes render_tool_call(ConstBytes call_raw) {
  ParsedJson table = members(call_raw);
  check_valid(table.type == kJsonObjectType,
              loom::buffer::constant("tool call must be a JSON object"));
  JsonValue function = field_value(call_raw, lit(loom::buffer::constant("function")));
  Bytes name = empty_bytes();
  JsonValue arguments{empty_bytes(), kJsonUndefined, false};
  if (function.found && function.kind == kJsonObject) {
    name = value_text(field_value(as_const(function.raw),
                                  lit(loom::buffer::constant("name"))));
    arguments = field_value(as_const(function.raw),
                            lit(loom::buffer::constant("arguments")));
  } else {
    name = value_text(field_value(call_raw, lit(loom::buffer::constant("name"))));
    arguments = field_value(call_raw, lit(loom::buffer::constant("arguments")));
  }
  Bytes args_text = empty_bytes();
  if (arguments.found && arguments.kind != kJsonNull) {
    if (arguments.kind == kJsonString) {
      args_text = arguments.raw;
    } else {
      // Non-string arguments are accepted by the reference encoder only as a
      // JSON object/list; canonicalize before parsing the member order.
      args_text = value_tojson(arguments);
    }
  }
  // Arguments may be a list of one-entry objects in the reference encoder;
  // normal object arguments are the common path. Render each ordered pair via
  // a direct object parser so object member order is preserved.
  if (arguments.found && arguments.kind == kJsonArray) {
    Bytes body = copy_bytes(lit(loom::buffer::constant("<tool_call>\n<function=")));
    body = join2(as_const(body), as_const(name));
    body = join2(as_const(body), lit(loom::buffer::constant(">\n")));
    ParsedJson list = members(as_const(args_text));
    long long count = list.count;
    ParsedJson copy = list;
    for (long long i = 0; i < count; i = i + 1) {
      JsonValue item = member_at(as_const(args_text), copy, i);
      check_valid(item.kind == kJsonObject,
                  loom::buffer::constant(
                      "tool arguments list elements must be objects"));
      ParsedJson inner = members(as_const(item.raw));
      long long inner_count = inner.count;
      ParsedJson inner_copy = inner;
      for (long long j = 0; j < inner_count; j = j + 1) {
        Bytes key = member_key(as_const(item.raw), inner_copy, j);
        JsonValue value = member_at(as_const(item.raw), inner_copy, j);
        body = join3(as_const(body),
                     lit(loom::buffer::constant("<parameter=")), as_const(key));
        body = join2(as_const(body), lit(loom::buffer::constant(">\n")));
        Bytes rendered =
            value.kind == kJsonString ? value.raw : value_tojson(value);
        body = join2(as_const(body), as_const(rendered));
        body = join2(as_const(body),
                     lit(loom::buffer::constant("\n</parameter>\n")));
      }
    }
    body = join2(as_const(body),
                 lit(loom::buffer::constant("</function>\n</tool_call>")));
    return body;
  }
  return render_tool_call_body(as_const(name), as_const(args_text), false);
}

// --- Tool schema normalization -------------------------------------------

static Bytes normalize_tool_schema(JsonValue tool) {
  check_valid(tool.kind == kJsonObject,
              loom::buffer::constant("tool schema must be a JSON object"));
  ConstBytes raw = as_const(tool.raw);
  JsonValue type = field_value(raw, lit(loom::buffer::constant("type")));
  JsonValue function =
      field_value(raw, lit(loom::buffer::constant("function")));
  bool is_function_type =
      type.found && type.kind == kJsonString &&
      bytes_equal(as_const(type.raw), lit(loom::buffer::constant("function")));
  if (is_function_type && function.found) {
    return value_tojson(tool);
  }
  if (function.found) {
    Bytes wrapped =
        copy_bytes(lit(loom::buffer::constant(
            "{\"type\": \"function\", \"function\": ")));
    wrapped = join2(as_const(wrapped), as_const(value_tojson(function)));
    return join2(as_const(wrapped), lit(loom::buffer::constant("}")));
  }
  Bytes wrapped =
      copy_bytes(lit(loom::buffer::constant(
          "{\"type\": \"function\", \"function\": ")));
  wrapped = join2(as_const(wrapped), as_const(value_tojson(tool)));
  return join2(as_const(wrapped), lit(loom::buffer::constant("}")));
}

// --- Message parsing helpers ---------------------------------------------

static constexpr int kRoleUnknown = 0;
static constexpr int kRoleSystem = 1;
static constexpr int kRoleDeveloper = 2;
static constexpr int kRoleUser = 3;
static constexpr int kRoleAssistant = 4;
static constexpr int kRoleTool = 5;

static int message_role_code(ConstBytes raw) {
  ParsedJson table = members(raw);
  check_valid(table.type == kJsonObjectType,
              loom::buffer::constant("message must be a JSON object"));
  JsonValue role = field_value(raw, lit(loom::buffer::constant("role")));
  if (!role.found || role.kind != kJsonString) return kRoleUnknown;
  ConstBytes text = as_const(role.raw);
  if (bytes_equal(text, lit(loom::buffer::constant("system")))) {
    return kRoleSystem;
  }
  if (bytes_equal(text, lit(loom::buffer::constant("developer")))) {
    return kRoleDeveloper;
  }
  if (bytes_equal(text, lit(loom::buffer::constant("user")))) {
    return kRoleUser;
  }
  if (bytes_equal(text, lit(loom::buffer::constant("assistant")))) {
    return kRoleAssistant;
  }
  if (bytes_equal(text, lit(loom::buffer::constant("tool")))) return kRoleTool;
  return kRoleUnknown;
}

static Bytes message_content(ConstBytes raw) {
  JsonValue content = field_value(raw, lit(loom::buffer::constant("content")));
  if (!content.found) return empty_bytes();
  return render_content(as_const(content.raw), content.kind);
}

static Bytes message_reasoning(ConstBytes raw) {
  JsonValue reasoning =
      field_value(raw, lit(loom::buffer::constant("reasoning_content")));
  if (!reasoning.found) {
    reasoning = field_value(raw, lit(loom::buffer::constant("reasoning")));
  }
  if (!reasoning.found) return empty_bytes();
  return render_reasoning(as_const(reasoning.raw), reasoning.kind);
}

static bool message_is_query(ConstBytes raw) {
  if (message_role_code(raw) != kRoleUser) return false;
  Bytes content = message_content(raw);
  return is_real_user_query(as_const(content));
}

static Bytes message_id_text(ConstBytes raw, ConstBytes key) {
  JsonValue value = field_value(raw, key);
  if (!value.found || value.kind == kJsonNull) return empty_bytes();
  if (value.kind == kJsonString) return copy_bytes(as_const(value.raw));
  return value_tojson(value);
}

static long long message_match_position(ConstBytes assistant_raw,
                                        ConstBytes tool_raw) {
  if (byte_length(assistant_raw) == 0) return 0;
  Bytes id = message_id_text(tool_raw, lit(loom::buffer::constant("tool_call_id")));
  if (byte_length(as_const(id)) == 0) {
    id = message_id_text(tool_raw, lit(loom::buffer::constant("id")));
  }
  if (byte_length(as_const(id)) == 0) return 0;
  JsonValue calls =
      field_value(assistant_raw, lit(loom::buffer::constant("tool_calls")));
  if (!calls.found || calls.kind != kJsonArray) return 0;
  ParsedJson table = members(as_const(calls.raw));
  long long count = table.count;
  ParsedJson copy = table;
  for (long long i = 0; i < count; i = i + 1) {
    JsonValue call = member_at(as_const(calls.raw), copy, i);
    if (call.kind != kJsonObject) continue;
    JsonValue call_id =
        field_value(as_const(call.raw), lit(loom::buffer::constant("id")));
    if (!call_id.found || call_id.kind == kJsonNull) continue;
    Bytes call_id_text = call_id.kind == kJsonString
                             ? copy_bytes(as_const(call_id.raw))
                             : value_tojson(call_id);
    if (bytes_equal(as_const(call_id_text), as_const(id))) {
      return i + 1;
    }
  }
  return 0;
}

// --- Ordered rendering ----------------------------------------------------

struct RenderState {
  int thinking;
  int has_user;
  int last_role;
};

static Bytes render_message_turn(ConstBytes raw, bool keep_reasoning) {
  int role = message_role_code(raw);
  check_valid(role != kRoleUnknown,
              loom::buffer::constant(
                  "unsupported role, role fields, or message order"));
  if (role == kRoleSystem || role == kRoleDeveloper) {
    Bytes content = message_content(raw);
    return join4(lit(loom::buffer::constant("<|im_start|>system\n")),
                 as_const(content), lit(loom::buffer::constant("<|im_end|>\n")),
                 lit(loom::buffer::constant("")));
  }
  if (role == kRoleUser) {
    Bytes content = message_content(raw);
    return join4(lit(loom::buffer::constant("<|im_start|>user\n")),
                 as_const(content), lit(loom::buffer::constant("<|im_end|>\n")),
                 lit(loom::buffer::constant("")));
  }
  if (role == kRoleTool) {
    Bytes content = message_content(raw);
    return join4(lit(loom::buffer::constant("<|im_start|>tool\n")),
                 as_const(content),
                 lit(loom::buffer::constant("\n<|im_end|>\n")),
                 lit(loom::buffer::constant("")));
  }
  // assistant
  Bytes content = message_content(raw);
  Bytes trimmed_content = trim_text(as_const(content));
  Bytes reasoning = message_reasoning(raw);
  Bytes trimmed_reasoning = keep_reasoning
                                ? trim_text(as_const(reasoning))
                                : empty_bytes();
  Bytes body =
      copy_bytes(lit(loom::buffer::constant("<|im_start|>assistant\n<think>")));
  body = join3(as_const(body), as_const(trimmed_reasoning),
               lit(loom::buffer::constant("</think>")));
  body = join2(as_const(body), as_const(trimmed_content));
  JsonValue calls =
      field_value(raw, lit(loom::buffer::constant("tool_calls")));
  if (calls.found && calls.kind != kJsonNull) {
    check_valid(calls.kind == kJsonArray,
                loom::buffer::constant("tool_calls must be an array"));
    ParsedJson table = members(as_const(calls.raw));
    long long count = table.count;
    ParsedJson copy = table;
    for (long long i = 0; i < count; i = i + 1) {
      JsonValue call = member_at(as_const(calls.raw), copy, i);
      Bytes rendered = render_tool_call(as_const(call.raw));
      body = join2(as_const(body), as_const(rendered));
    }
  }
  return join2(as_const(body), lit(loom::buffer::constant("<|im_end|>\n")));
}

// Render a pre-computed ordered message index list. The order buffer holds
// n little-endian i64 indices; we avoid IREE array dependencies by storing
// values in a private byte buffer viewed as i64.
static void order_store(Bytes buffer, long long index, long long value) {
  Offset origin = offset_from(index * 8);
  auto view = loom::buffer::view<1>(loom::buffer::cast<long long>(buffer),
                                    origin, {});
  loom::view::store(value, view, Index{0});
}

static long long order_load(Bytes buffer, long long index) {
  Offset origin = offset_from(index * 8);
  auto view = loom::buffer::view<1>(loom::buffer::cast<long long>(buffer),
                                    origin, {});
  return loom::view::load(view, Index{0});
}

static Bytes render_conversation(ConstBytes request, ConstBytes tools_arg,
                                 int thinking, int preserve_thinking,
                                 int add_generation,
                                 RenderState* state_out) {
  JsonValue messages_value =
      field_value(request, lit(loom::buffer::constant("messages")));
  check_valid(messages_value.found && messages_value.kind == kJsonArray,
              loom::buffer::constant(
                  "messages must be a JSON array"));
  ConstBytes messages_raw = as_const(messages_value.raw);
  ParsedJson message_table = members(messages_raw);
  long long n = message_table.count;
  loom::assume(loom::predicate::range(n, 0, 2147483647LL));

  // Tool schema block.
  ParsedJson tools_table = members(tools_arg);
  check_valid(tools_table.type == kJsonArrayType,
              loom::buffer::constant("tools must be a JSON array"));
  long long tool_count = tools_table.count;
  bool has_tools = tool_count > 0;

  // Compute preserve-thinking cutoff on the original message order.
  long long last_user = -1;
  for (long long i = 0; i < n; i = i + 1) {
    JsonValue message = member_at(messages_raw, message_table, i);
    if (message_is_query(as_const(message.raw))) last_user = i;
  }

  // Initial order is identity. Reorder consecutive tool runs to match the
  // preceding assistant's tool_calls order when every id resolves.
  Offset order_bytes = offset_from(n * 8 + 8);
  auto* order_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(order_bytes);
  Bytes order = loom::buffer::root(order_ptr);
  for (long long i = 0; i < n; i = i + 1) order_store(order, i, i);
  long long last_assistant = -1;
  for (long long i = 0; i < n; i = i + 1) {
    JsonValue message = member_at(messages_raw, message_table, i);
    int role = message_role_code(as_const(message.raw));
    if (role == kRoleAssistant) {
      last_assistant = i;
      continue;
    }
    if (role != kRoleTool) continue;
    long long run_begin = i;
    long long run_end = i;
    bool unresolved = false;
    // Allocate a position array of n i64 entries; reuse order's tail? Keep a
    // separate private array for positions.
    Offset pos_bytes = offset_from(n * 8 + 8);
    auto* pos_ptr =
        loom::buffer::alloca<loom::memory_space::private_, 8>(pos_bytes);
    Bytes positions = loom::buffer::root(pos_ptr);
    for (long long k = 0; k < n; k = k + 1) order_store(positions, k, 0);
    while (run_end < n) {
      JsonValue tool = member_at(messages_raw, message_table, run_end);
      if (message_role_code(as_const(tool.raw)) != kRoleTool) break;
      long long pos = 0;
      if (last_assistant >= 0) {
        JsonValue assistant =
            member_at(messages_raw, message_table, last_assistant);
        pos = message_match_position(as_const(assistant.raw),
                                     as_const(tool.raw));
      }
      if (pos == 0) unresolved = true;
      order_store(positions, run_end, pos);
      run_end = run_end + 1;
    }
    if (!unresolved && run_end > run_begin) {
      for (long long a = run_begin + 1; a < run_end; a = a + 1) {
        long long key = order_load(order, a);
        long long key_pos = order_load(positions, key);
        long long b = a;
        while (b > run_begin) {
          long long prev = order_load(order, b - 1);
          long long prev_pos = order_load(positions, prev);
          if (prev_pos <= key_pos) break;
          order_store(order, b, prev);
          b = b - 1;
        }
        order_store(order, b, key);
      }
    }
    i = run_end - 1;
  }

  // Reason about the actual last role and user queries.
  int has_user = 0;
  int last_role = 0;
  if (n > 0) {
    for (long long i = 0; i < n; i = i + 1) {
      JsonValue message = member_at(messages_raw, message_table, order_load(order, i));
      int role = message_role_code(as_const(message.raw));
      if (role == kRoleUnknown) {
        check_valid(false,
                    loom::buffer::constant(
                        "unsupported role, role fields, or message order"));
      }
      if (role == kRoleAssistant) last_role = 2;
      else if (role == kRoleTool) last_role = 3;
      else if (role == kRoleUser) last_role = 1;
      else last_role = 0;
      if (role == kRoleUser) {
        Bytes content = message_content(as_const(message.raw));
        if (is_real_user_query(as_const(content))) has_user = 1;
      }
    }
  }

  // System effort/tools prefix.
  // The caller supplies the effort label in state_out->last_role.
  // system prefix; encode it in the high bits of thinking? Instead the caller
  // passes it through state_out->last_role temporarily. See chat_begin.
  int effort = state_out != nullptr ? state_out->last_role : 3;
  Bytes result = empty_bytes();
  if (effort == 1) {
    result = copy_bytes(lit(loom::buffer::constant(
        "<|im_start|>system\nReasoning effort is set to off.")));
  } else if (effort == 2) {
    result = copy_bytes(lit(loom::buffer::constant(
        "<|im_start|>system\nReasoning effort is set to low.")));
  } else if (effort == 3) {
    result = copy_bytes(lit(loom::buffer::constant(
        "<|im_start|>system\nReasoning effort is set to high.")));
  } else {
    result = copy_bytes(lit(loom::buffer::constant(
        "<|im_start|>system\nReasoning effort is set to xhigh.")));
  }
  if (has_tools) {
    result = join2(
        as_const(result),
        lit(loom::buffer::constant(
            "\n\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n")));
    ParsedJson tools_copy = tools_table;
    for (long long i = 0; i < tool_count; i = i + 1) {
      JsonValue tool = member_at(tools_arg, tools_copy, i);
      Bytes schema = normalize_tool_schema(tool);
      result = join3(as_const(result), as_const(schema),
                     lit(loom::buffer::constant("\n")));
    }
    result = join2(
        as_const(result),
        lit(loom::buffer::constant(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function={function-name}>\n"
            "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
            "</function>\n</tool_call>")));
  }
  result = join2(as_const(result), lit(loom::buffer::constant("<|im_end|>\n")));

  // Render each message in order.
  for (long long i = 0; i < n; i = i + 1) {
    long long original = order_load(order, i);
    JsonValue message = member_at(messages_raw, message_table, original);
    int role = message_role_code(as_const(message.raw));
    bool keep_reasoning = true;
    if (!preserve_thinking && role == kRoleAssistant && last_user >= 0 &&
        original < last_user) {
      keep_reasoning = false;
    }
    if (role == kRoleAssistant) {
      // assistant content trimming is done in render_message_turn.
    }
    Bytes turn = render_message_turn(as_const(message.raw), keep_reasoning);
    result = join2(as_const(result), as_const(turn));
  }

  if (state_out != nullptr) {
    state_out->thinking = thinking;
    state_out->has_user = has_user;
    state_out->last_role = last_role;
  }
  (void)add_generation;
  return result;
}

// --- Output channels, tools, completion ----------------------------------

struct ChatDecision {
  long long kind;
  long long end;
  long long next_state;
};

static ChatDecision output_next_values(Bytes response, long long previous,
                                       long long state, Bytes controls) {
  ConstBytes text = as_const(response);
  long long size = byte_length(text);
  long long channel = state == 1 ? 2 : 1;
  long long controls_length = byte_length(as_const(controls));
  if (controls_length > 0) {
    auto first = loom::buffer::view<3>(
        loom::buffer::cast<long long>(controls), Offset{0}, {});
    long long begin = loom::view::load(first, Index{0});
    long long after = loom::view::load(first, Index{1});
    long long id = loom::view::load(first, Index{2});
    bool thinking = state == 1;
    long long boundary = thinking ? 248069 : 248058;
    bool matches = id == boundary;
    bool here = previous == begin;
    bool consume = matches && thinking && here;
    long long kind = consume ? 0 : channel;
    long long stop = matches ? begin : after;
    long long end = consume ? after : stop;
    long long new_state = consume ? 0 : state;
    return {kind, end, new_state};
  }
  return {channel, size, state};
}

static long long skip_output_space(ConstBytes text, long long start) {
  long long size = byte_length(text);
  long long position = start;
  bool active = true;
  while (active && position < size) {
    int byte = byte_at(text, position);
    bool space = byte == 32 || (byte >= 9 && byte <= 13);
    if (!space) active = false;
    else position = position + 1;
  }
  return position;
}

static long long expect_marker(ConstBytes text, long long at, long long limit,
                               ConstBytes marker) {
  long long marker_length = byte_length(marker);
  bool valid_limit = limit <= byte_length(text) && at <= limit;
  bool fits = marker_length <= limit - at;
  bool matched = marker_at(text, at, marker);
  bool valid = marker_length != 0 && valid_limit && fits && matched;
  check_valid(valid, loom::buffer::constant("invalid generated output"));
  return at + marker_length;
}

static long long find_marker(ConstBytes text, long long start,
                             ConstBytes marker) {
  long long size = byte_length(text);
  long long position = start;
  bool found = false;
  while (!found && position < size) {
    if (marker_at(text, position, marker)) found = true;
    else position = position + 1;
  }
  check_valid(found, loom::buffer::constant("invalid generated output"));
  return position;
}

static void check_no_collision(ConstBytes value, ConstBytes marker) {
  long long size = byte_length(value);
  long long position = 0;
  bool found = false;
  while (!found && position < size) {
    if (marker_at(value, position, marker)) found = true;
    else position = position + 1;
  }
  check_valid(!found, loom::buffer::constant("invalid generated output"));
}

static Bytes unframe_newline(Bytes value) {
  long long length = byte_length(as_const(value));
  long long begin = 0;
  if (marker_at(as_const(value), 0, lit(loom::buffer::constant("\n")))) {
    begin = 1;
  }
  long long end = length;
  if (length - begin >= 1 &&
      marker_at(as_const(value), length - 1,
                lit(loom::buffer::constant("\n")))) {
    end = length - 1;
  }
  return copy_range(as_const(value), begin, end - begin);
}

static Bytes canonical_tool_body(ConstBytes name, ConstBytes args) {
  Bytes result =
      copy_bytes(lit(loom::buffer::constant("<tool_call>\n<function=")));
  result = join2(as_const(result), name);
  result = join2(as_const(result), lit(loom::buffer::constant(">\n")));
  Bytes trimmed = trim_text(args);
  long long trimmed_length = byte_length(as_const(trimmed));
  if (trimmed_length > 0) {
    ParsedJson table = members(as_const(trimmed));
    check_valid(table.type == kJsonObjectType,
                loom::buffer::constant(
                    "tool arguments must be one JSON object"));
    ParsedJson copy = table;
    long long count = table.count;
    ConstBytes raw = as_const(trimmed);
    for (long long i = 0; i < count; i = i + 1) {
      Bytes key = member_key(raw, copy, i);
      JsonValue item = member_at(raw, copy, i);
      result = join3(as_const(result),
                     lit(loom::buffer::constant("<parameter=")), as_const(key));
      result = join2(as_const(result), lit(loom::buffer::constant(">\n")));
      Bytes value = item.kind == kJsonString ? item.raw : value_tojson(item);
      result = join2(as_const(result), as_const(value));
      result = join2(as_const(result),
                     lit(loom::buffer::constant("\n</parameter>\n")));
    }
  }
  return join2(as_const(result),
               lit(loom::buffer::constant("</function>\n</tool_call>")));
}

static Bytes parse_tools_qwen(Bytes schemas, Bytes response, Bytes controls,
                              long long truncated) {
  Bytes calls = parse_xml(as_const(schemas), as_const(response), truncated);
  ParsedJson table = members(as_const(calls));
  long long count = table.count;
  long long rows = byte_length(as_const(controls)) / 24;
  bool pending = false;
  bool paired = true;
  long long frames = 0;
  for (long long i = 0; i < rows; i = i + 1) {
    Offset origin = offset_from(i * 24);
    auto row = loom::buffer::view<3>(loom::buffer::cast<long long>(controls),
                                     origin, {});
    long long id = loom::view::load(row, Index{2});
    bool start = id == 248058;
    bool end = id == 248059;
    bool boundary = start || end;
    bool match = pending == end;
    bool ordered = boundary ? match : true;
    paired = paired && ordered;
    if (boundary) pending = start;
    if (end) frames = frames + 1;
  }
  bool complete = !pending || truncated != 0;
  bool same = frames == count;
  bool valid = complete && paired && same;
  check_valid(valid,
              loom::buffer::constant(
                  "Qwen4 tool frames require matching control tokens"));
  return calls;
}

static CompleteTextResult complete_text_qwen(
    Bytes prompt, Bytes response, Bytes content, Bytes reasoning, Bytes tools,
    long long initial_state, long long final_state) {
  bool thinking = initial_state == 1;
  Bytes prefix = thinking
                     ? join3(as_const(prompt),
                             as_const(trim_text(as_const(reasoning))),
                             lit(loom::buffer::constant("</think>")))
                     : copy_bytes(as_const(prompt));
  Bytes trimmed_content = trim_text(as_const(content));
  Bytes result = join3(as_const(prefix), as_const(trimmed_content),
                       as_const(tools));
  result = join2(as_const(result),
                 lit(loom::buffer::constant("<|im_end|>\n")));
  // Reusable only when the entirely closed output matches the canonical
  // suffix byte for byte (minus the turn close that the next input appends).
  ConstBytes prompt_const = as_const(prompt);
  long long prompt_length = byte_length(prompt_const);
  long long result_length = byte_length(as_const(result));
  ConstBytes close = lit(loom::buffer::constant("<|im_end|>\n"));
  long long close_length = byte_length(close);
  long long suffix_end = result_length - close_length;
  long long suffix_length = suffix_end - prompt_length;
  long long response_length = byte_length(as_const(response));
  bool same_length = suffix_length == response_length;
  bool identical = false;
  if (same_length) {
    // marker_at at prompt_length? compare response against result suffix.
    Offset result_start = offset_from(prompt_length);
    Offset response_start{0};
    Offset size = offset_from(response_length);
    int compared = loom::buffer::compare::bytes(
        as_const(result), result_start, as_const(response), response_start,
        size);
    identical = compared == 0;
  }
  bool closed = final_state != 1;
  bool reusable = closed && identical;
  CompleteTextResult out{result, reusable ? 1 : 0};
  return out;
}

// --- Public exports -------------------------------------------------------

static constexpr int kNoSpecialTokenMatching = 8;

static long long emit_piece(Bytes out, long long capacity, long long used,
                            bool write, ConstBytes text, bool allow_special) {
  long long length = byte_length(text);
  if (length == 0) return used;
  int flags = allow_special ? 0 : kNoSpecialTokenMatching;
  EncodeResult measured = encode(text, flags, -1);
  long long count = measured.count;
  if (count < 0) return -1;
  if (used + count > capacity) return -1;
  if (write && count > 0) {
    EncodeResult encoded = encode(text, flags, count);
    Offset src_origin{0};
    Offset dst_origin = offset_from(used * 4);
    Offset size = offset_from(count * 4);
    loom::buffer::copy(as_const(encoded.tokens), src_origin, out, dst_origin,
                       size);
  }
  return used + count;
}

static long long emit_range(Bytes out, long long capacity, long long used,
                            bool write, ConstBytes text, long long begin,
                            long long end, bool allow_special) {
  if (end <= begin) return used;
  Bytes slice = copy_range(text, begin, end - begin);
  return emit_piece(out, capacity, used, write, as_const(slice),
                    allow_special);
}

static long long find_marker_after(ConstBytes text, long long start,
                                   ConstBytes marker) {
  long long size = byte_length(text);
  long long marker_length = byte_length(marker);
  for (long long p = start; p + marker_length <= size; p = p + 1) {
    if (marker_at(text, p, marker)) return p;
  }
  return -1;
}

static long long find_byte_after(ConstBytes text, long long start, int byte) {
  long long size = byte_length(text);
  for (long long p = start; p < size; p = p + 1) {
    if (byte_at(text, p) == byte) return p;
  }
  return -1;
}

static bool range_equals(ConstBytes text, long long begin, long long end,
                         ConstBytes expected) {
  long long length = end - begin;
  if (length != byte_length(expected)) return false;
  ByteView view = byte_view(expected);
  for (long long i = 0; i < length; i = i + 1) {
    if (byte_at(text, begin + i) != static_cast<int>(load_byte(view, i))) {
      return false;
    }
  }
  return true;
}

static long long emit_tool_controls(Bytes out, long long capacity,
                                    long long used, bool write, ConstBytes text,
                                    long long begin, long long end) {
  ConstBytes open = lit(loom::buffer::constant("<tool_call>"));
  ConstBytes close = lit(loom::buffer::constant("</tool_call>"));
  long long open_length = byte_length(open);
  long long close_length = byte_length(close);
  long long cursor = begin;
  long long p = begin;
  while (p < end) {
    if (p + open_length <= end && marker_at(text, p, open)) {
      used = emit_range(out, capacity, used, write, text, cursor, p, false);
      if (used < 0) return -1;
      used = emit_range(out, capacity, used, write, text, p, p + open_length,
                        true);
      if (used < 0) return -1;
      p = p + open_length;
      cursor = p;
    } else if (p + close_length <= end && marker_at(text, p, close)) {
      used = emit_range(out, capacity, used, write, text, cursor, p, false);
      if (used < 0) return -1;
      used = emit_range(out, capacity, used, write, text, p, p + close_length,
                        true);
      if (used < 0) return -1;
      p = p + close_length;
      cursor = p;
    } else {
      p = p + 1;
    }
  }
  return emit_range(out, capacity, used, write, text, cursor, end, false);
}

static long long emit_assistant_body(Bytes out, long long capacity,
                                     long long used, bool write,
                                     ConstBytes text, long long begin,
                                     long long end) {
  long long cursor = begin;
  ConstBytes think_open = lit(loom::buffer::constant("<think>"));
  ConstBytes think_close = lit(loom::buffer::constant("</think>"));
  long long open_length = byte_length(think_open);
  long long close_length = byte_length(think_close);
  if (cursor + open_length <= end && marker_at(text, cursor, think_open)) {
    used = emit_range(out, capacity, used, write, text, cursor,
                      cursor + open_length, true);
    if (used < 0) return -1;
    long long reasoning_begin = cursor + open_length;
    long long close = find_marker_after(text, reasoning_begin, think_close);
    if (close < 0 || close + close_length > end) {
      return emit_range(out, capacity, used, write, text, reasoning_begin, end,
                        false);
    }
    used = emit_range(out, capacity, used, write, text, reasoning_begin, close,
                      false);
    if (used < 0) return -1;
    used = emit_range(out, capacity, used, write, text, close,
                      close + close_length, true);
    if (used < 0) return -1;
    cursor = close + close_length;
  }
  return emit_tool_controls(out, capacity, used, write, text, cursor, end);
}

static long long parse_rendered_template(ConstBytes text, Bytes out,
                                         long long capacity, long long used,
                                         bool write) {
  ConstBytes header = lit(loom::buffer::constant("<|im_start|>"));
  ConstBytes end_marker = lit(loom::buffer::constant("<|im_end|>\n"));
  long long header_length = byte_length(header);
  long long end_length = byte_length(end_marker);
  long long size = byte_length(text);
  long long pos = 0;
  while (pos < size) {
    if (!marker_at(text, pos, header)) {
      return emit_range(out, capacity, used, write, text, pos, size, false);
    }
    long long newline = find_byte_after(text, pos + header_length, '\n');
    if (newline < 0) {
      return emit_range(out, capacity, used, write, text, pos, size, true);
    }
    long long role_begin = pos + header_length;
    long long role_end = newline;
    used = emit_range(out, capacity, used, write, text, pos, newline + 1, true);
    if (used < 0) return -1;
    pos = newline + 1;
    bool is_system = range_equals(
        text, role_begin, role_end, lit(loom::buffer::constant("system")));
    bool is_user = range_equals(
        text, role_begin, role_end, lit(loom::buffer::constant("user")));
    bool is_tool = range_equals(
        text, role_begin, role_end, lit(loom::buffer::constant("tool")));
    bool is_assistant = range_equals(
        text, role_begin, role_end, lit(loom::buffer::constant("assistant")));
    if (is_assistant) {
      long long end = find_marker_after(text, pos, end_marker);
      if (end < 0) {
        return emit_range(out, capacity, used, write, text, pos, size, true);
      }
      used = emit_assistant_body(out, capacity, used, write, text, pos, end);
      if (used < 0) return -1;
      used = emit_range(out, capacity, used, write, text, end,
                        end + end_length, true);
      if (used < 0) return -1;
      pos = end + end_length;
    } else if (is_user) {
      long long end = find_marker_after(text, pos, end_marker);
      if (end < 0) {
        return emit_range(out, capacity, used, write, text, pos, size, false);
      }
      used = emit_range(out, capacity, used, write, text, pos, end, false);
      if (used < 0) return -1;
      used = emit_range(out, capacity, used, write, text, end,
                        end + end_length, true);
      if (used < 0) return -1;
      pos = end + end_length;
    } else if (is_tool) {
      long long end = find_marker_after(text, pos, end_marker);
      if (end < 0) {
        return emit_range(out, capacity, used, write, text, pos, size, false);
      }
      long long content_end = end;
      long long control_begin = end;
      if (end > pos && byte_at(text, end - 1) == '\n') {
        content_end = end - 1;
        control_begin = end - 1;
      }
      used = emit_range(out, capacity, used, write, text, pos, content_end,
                        false);
      if (used < 0) return -1;
      used = emit_range(out, capacity, used, write, text, control_begin,
                        end + end_length, true);
      if (used < 0) return -1;
      pos = end + end_length;
    } else if (is_system) {
      long long end = find_marker_after(text, pos, end_marker);
      if (end < 0) {
        return emit_range(out, capacity, used, write, text, pos, size, false);
      }
      used = emit_tool_controls(out, capacity, used, write, text, pos, end);
      if (used < 0) return -1;
      used = emit_range(out, capacity, used, write, text, end,
                        end + end_length, true);
      if (used < 0) return -1;
      pos = end + end_length;
    } else {
      return emit_range(out, capacity, used, write, text, pos, size, false);
    }
  }
  return used;
}

static bool is_chat_template_prompt(ConstBytes text) {
  ConstBytes prefix = lit(loom::buffer::constant(
      "<|im_start|>system\nReasoning effort is set to "));
  long long prefix_length = byte_length(prefix);
  if (byte_length(text) < prefix_length) return false;
  return marker_at(text, 0, prefix);
}

static long long encode_framed_user(ConstBytes text, ConstBytes separator,
                                    ConstBytes prefix, ConstBytes suffix,
                                    Bytes out, long long capacity,
                                    long long used, bool write) {
  used = emit_piece(out, capacity, used, write, separator, true);
  if (used < 0) return -1;
  used = emit_piece(out, capacity, used, write, prefix, true);
  if (used < 0) return -1;
  used = emit_piece(out, capacity, used, write, text, false);
  if (used < 0) return -1;
  return emit_piece(out, capacity, used, write, suffix, true);
}

PrepareInputResult prepare_input_qwen(Bytes text, Bytes markers,
                                      long long marker_count, int format,
                                      int boundary, long long capacity) {
  bool valid_text_only = marker_count == 0;
  bool valid_format = static_cast<unsigned>(format) <= 1U;
  bool valid_boundary = static_cast<unsigned>(boundary) <= 2U;
  bool valid_capacity =
      static_cast<unsigned long long>(capacity) <=
      2305843009213693950ULL;
  check_valid(valid_text_only && valid_format && valid_boundary &&
                  valid_capacity,
              loom::buffer::constant(
                  "unsupported source input format, boundary, media or "
                  "capacity"));
  ConstBytes empty_key = lit(loom::buffer::constant(""));
  ConstBytes user_prefix = lit(loom::buffer::constant("<|im_start|>user\n"));
  ConstBytes user_suffix = lit(loom::buffer::constant(
      "<|im_end|>\n<|im_start|>assistant\n<think></think>"));
  ConstBytes separator = empty_key;
  if (boundary == 1) {
    separator = lit(loom::buffer::constant("<|im_end|>\n"));
  } else if (boundary == 2) {
    separator = lit(loom::buffer::constant("\n"));
  }
  ConstBytes input = as_const(text);
  bool framed_user = format == 1;
  bool templated = format == 0 && is_chat_template_prompt(input);
  if (!framed_user && !templated) {
    const bool measuring = capacity == -1;
    long long probe = measuring ? -1 : capacity + 1;
    EncodeResult encoded = encode(input, 0, probe);
    bool fits = encoded.count <= capacity;
    Bytes tokens = fits ? encoded.tokens : empty_bytes();
    Bytes spans = empty_bytes();
    return {tokens, encoded.count, spans};
  }
  Bytes empty = empty_bytes();
  long long measured = 0;
  if (framed_user) {
    measured = encode_framed_user(input, separator, user_prefix, user_suffix,
                                  empty, 1000000000LL, 0, false);
  } else {
    measured = parse_rendered_template(input, empty, 1000000000LL, 0, false);
  }
  check_valid(measured >= 0,
              loom::buffer::constant("source input token encoding failed"));
  long long total = measured;
  bool fits = total <= capacity;
  if (!fits || capacity == -1) {
    return {empty_bytes(), total, empty_bytes()};
  }
  Bytes tokens = empty_bytes();
  if (total > 0) {
    Offset bytes = offset_from(total * 4);
    auto* pointer =
        loom::buffer::alloca<loom::memory_space::private_, 1>(bytes);
    tokens = loom::buffer::root(pointer);
  }
  long long written = 0;
  if (framed_user) {
    written = encode_framed_user(input, separator, user_prefix, user_suffix,
                                 tokens, total, 0, true);
  } else {
    written = parse_rendered_template(input, tokens, total, 0, true);
  }
  check_valid(written == total,
              loom::buffer::constant("source input token encoding failed"));
  return {tokens, total, empty_bytes()};
}

static long long merge_control_value(long long slot, long long value) {
  if (slot != 0 && slot != value) {
    check_valid(false,
                loom::buffer::constant(
                    "top-level and chat_template_kwargs reasoning controls "
                    "must agree"));
  }
  return value;
}

static long long parse_bool_control_value(JsonValue value, long long slot) {
  if (!value.found || value.kind == kJsonNull) return slot;
  check_valid(value.kind == kJsonTrue || value.kind == kJsonFalse,
              loom::buffer::constant(
                  "Qwen enable_thinking and preserve_thinking must be "
                  "booleans"));
  return merge_control_value(slot, value.kind == kJsonTrue ? 2 : 1);
}

static long long parse_effort_control_value(JsonValue value, long long slot) {
  if (!value.found || value.kind == kJsonNull) return slot;
  check_valid(value.kind == kJsonString,
              loom::buffer::constant(
                  "Qwen4 expects reasoning_effort to be a string"));
  ConstBytes effort = as_const(value.raw);
  long long parsed = 0;
  if (bytes_equal(effort, lit(loom::buffer::constant("off"))) ||
      bytes_equal(effort, lit(loom::buffer::constant("none")))) {
    parsed = 1;
  } else if (bytes_equal(effort, lit(loom::buffer::constant("low"))) ||
             bytes_equal(effort, lit(loom::buffer::constant("minimal")))) {
    parsed = 2;
  } else if (bytes_equal(effort, lit(loom::buffer::constant("high")))) {
    parsed = 3;
  } else if (bytes_equal(effort, lit(loom::buffer::constant("xhigh"))) ||
             bytes_equal(effort, lit(loom::buffer::constant("max")))) {
    parsed = 4;
  } else {
    check_valid(false,
                loom::buffer::constant(
                    "Qwen4 expects consistent enable_thinking and "
                    "reasoning_effort (off, low, high, or xhigh)"));
  }
  return merge_control_value(slot, parsed);
}

ChatBeginResult chat_begin_qwen(Bytes request, Bytes tools) {
  ConstBytes text = as_const(request);
  ParsedJson table = members(text);
  check_valid(table.type == kJsonObjectType,
              loom::buffer::constant("chat request must be a JSON object"));

  // Controls.
  long long thinking_opt = 0;  // 0 absent, 1 false, 2 true
  long long effort_opt = 0;    // 0 absent, 1 off, 2 low, 3 high, 4 xhigh
  long long preserve_opt = 0;  // 0 absent, 1 false, 2 true
  bool add_generation = true;

  // Top-level controls.
  thinking_opt = parse_bool_control_value(
      field_value(text, lit(loom::buffer::constant("enable_thinking"))),
      thinking_opt);
  effort_opt = parse_effort_control_value(
      field_value(text, lit(loom::buffer::constant("reasoning_effort"))),
      effort_opt);
  preserve_opt = parse_bool_control_value(
      field_value(text, lit(loom::buffer::constant("preserve_thinking"))),
      preserve_opt);

  // chat_template_kwargs object; semantic aliases merge in member order.
  JsonValue template_kwargs =
      field_value(text, lit(loom::buffer::constant("chat_template_kwargs")));
  if (template_kwargs.found && template_kwargs.kind != kJsonNull) {
    check_valid(template_kwargs.kind == kJsonObject,
                loom::buffer::constant(
                    "Qwen chat_template_kwargs must be an object"));
    ParsedJson kwargs_table = members(as_const(template_kwargs.raw));
    long long count = kwargs_table.count;
    ParsedJson copy = kwargs_table;
    for (long long i = 0; i < count; i = i + 1) {
      Bytes key = member_key(as_const(template_kwargs.raw), copy, i);
      JsonValue value = member_at(as_const(template_kwargs.raw), copy, i);
      ConstBytes key_bytes = as_const(key);
      if (bytes_equal(key_bytes,
                      lit(loom::buffer::constant("enable_thinking")))) {
        thinking_opt = parse_bool_control_value(value, thinking_opt);
      } else if (bytes_equal(key_bytes,
                             lit(loom::buffer::constant(
                                 "reasoning_effort")))) {
        effort_opt = parse_effort_control_value(value, effort_opt);
      } else if (bytes_equal(key_bytes,
                             lit(loom::buffer::constant(
                                 "preserve_thinking")))) {
        preserve_opt = parse_bool_control_value(value, preserve_opt);
      }
    }
  }

  JsonValue add_prompt = field_value(
      text, lit(loom::buffer::constant("add_generation_prompt")));
  if (add_prompt.found && add_prompt.kind != kJsonNull) {
    check_valid(add_prompt.kind == kJsonTrue || add_prompt.kind == kJsonFalse,
                loom::buffer::constant(
                    "add_generation_prompt must be a boolean"));
    add_generation = add_prompt.kind == kJsonTrue;
  }
  JsonValue model_options =
      field_value(text, lit(loom::buffer::constant("model_options")));
  if (model_options.found && model_options.kind != kJsonNull) {
    check_valid(model_options.kind == kJsonObject,
                loom::buffer::constant("model_options must be an object"));
    JsonValue option_prompt = field_value(
        as_const(model_options.raw),
        lit(loom::buffer::constant("add_generation_prompt")));
    if (option_prompt.found && option_prompt.kind != kJsonNull) {
      check_valid(option_prompt.kind == kJsonTrue ||
                      option_prompt.kind == kJsonFalse,
                  loom::buffer::constant(
                      "add_generation_prompt must be a boolean"));
      add_generation = option_prompt.kind == kJsonTrue;
    }
  }

  // Resolve thinking/effort.
  bool has_thinking_opt = thinking_opt != 0;
  bool has_effort_opt = effort_opt != 0;
  bool enabled = has_thinking_opt ? thinking_opt == 2 : true;
  bool effort_enabled = has_effort_opt ? effort_opt > 1 : enabled;
  if (has_thinking_opt && has_effort_opt) {
    check_valid(enabled == effort_enabled,
                loom::buffer::constant(
                    "Qwen4 expects consistent enable_thinking and "
                    "reasoning_effort (off, low, high, or xhigh)"));
  }
  int thinking = has_effort_opt ? (effort_opt > 1 ? 1 : 0) : (enabled ? 1 : 0);
  int effort = has_effort_opt ? static_cast<int>(effort_opt)
                              : (thinking ? 3 : 1);
  int preserve = preserve_opt == 1 ? 0 : 1;

  RenderState state{};
  state.thinking = thinking;
  state.last_role = effort;  // render_conversation reads effort here.
  Bytes rendered = render_conversation(text, as_const(tools), thinking, preserve,
                                       add_generation ? 1 : 0, &state);
  long long packed_state = 0;
  if (thinking) packed_state |= 1LL;
  if (state.has_user) packed_state |= 2LL;
  if (add_generation) packed_state |= 4LL;
  packed_state |= (static_cast<long long>(state.last_role) & 3LL) << 8;
  return {rendered, packed_state};
}

ChatMessageResult chat_message_qwen(
    Bytes raw, Bytes role, Bytes content, Bytes parts, Bytes frames,
    Bytes reasoning, Bytes calls, long long state, long long ordinal,
    long long fields, long long part_count) {
  (void)raw;
  (void)role;
  (void)content;
  (void)parts;
  (void)frames;
  (void)reasoning;
  (void)calls;
  (void)ordinal;
  (void)fields;
  (void)part_count;
  Bytes empty = empty_bytes();
  return {empty, state, empty, 0};
}

ChatEndResult chat_end_qwen(long long state) {
  bool has_user = (state & 2LL) != 0;
  long long role = (static_cast<unsigned long long>(state) >> 8) & 3ULL;
  bool thinking = (state & 1LL) != 0;
  bool add_generation = (state & 4LL) != 0;
  bool not_assistant = role != 2 || add_generation;
  check_valid(has_user && not_assistant,
              loom::buffer::constant(
                  "chat must contain a user query and end with user or tool "
                  "input"));

  Bytes result = empty_bytes();
  if (add_generation) {
    result = thinking
                 ? copy_bytes(lit(loom::buffer::constant(
                       "<|im_start|>assistant\n<think>")))
                 : copy_bytes(lit(loom::buffer::constant(
                       "<|im_start|>assistant\n<think></think>")));
  }
  return {result, thinking ? 1 : 0};
}

OutputNextResult output_next_qwen(Bytes response, long long previous,
                                  long long state, int phase, Bytes controls) {
  long long size = byte_length(as_const(response));
  bool valid_cursor =
      previous >= 0 &&
      static_cast<unsigned long long>(previous) <=
          static_cast<unsigned long long>(size);
  check_valid(valid_cursor, loom::buffer::constant("invalid generated output"));
  bool valid_phase = phase == 0 || phase == 1;
  check_valid(valid_phase, loom::buffer::constant("invalid generated output"));
  ChatDecision decision = output_next_values(response, previous, state, controls);
  return {decision.kind, previous, decision.end, decision.next_state};
}

Bytes parse_tools_export(Bytes schemas, Bytes response, Bytes controls,
                         long long truncated, long long base) {
  (void)base;
  return parse_tools_qwen(schemas, response, controls, truncated);
}

RenderToolResult render_tool_qwen(Bytes name, Bytes raw_arguments,
                                  long long ordinal) {
  (void)ordinal;
  check_identifier(as_const(name));
  Bytes trimmed = trim_text(as_const(raw_arguments));
  Bytes body = copy_bytes(lit(loom::buffer::constant("<tool_call>\n<function=")));
  body = join2(as_const(body), as_const(name));
  body = join2(as_const(body), lit(loom::buffer::constant(">\n")));
  long long trimmed_length = byte_length(as_const(trimmed));
  if (trimmed_length > 0) {
    ParsedJson table = members(as_const(trimmed));
    check_valid(table.type == kJsonObjectType,
                loom::buffer::constant(
                    "tool arguments must be one JSON object"));
    ParsedJson copy = table;
    long long count = table.count;
    ConstBytes raw = as_const(trimmed);
    for (long long i = 0; i < count; i = i + 1) {
      Bytes key = member_key(raw, copy, i);
      check_identifier(as_const(key));
      JsonValue item = member_at(raw, copy, i);
      body = join3(as_const(body),
                   lit(loom::buffer::constant("<parameter=")), as_const(key));
      body = join2(as_const(body), lit(loom::buffer::constant(">\n")));
      Bytes value = item.kind == kJsonString ? item.raw : value_tojson(item);
      body = join2(as_const(body), as_const(value));
      body = join2(as_const(body),
                   lit(loom::buffer::constant("\n</parameter>\n")));
    }
  }
  body = join2(as_const(body),
               lit(loom::buffer::constant("</function>\n</tool_call>")));
  long long length = byte_length(as_const(body));
  return {body, length};
}

CompleteTextResult complete_text_export(
    Bytes prompt, Bytes response, Bytes content, Bytes reasoning, Bytes tools,
    long long initial_state, long long final_state) {
  return complete_text_qwen(prompt, response, content, reasoning, tools,
                            initial_state, final_state);
}

ReasoningResult chat_reasoning_qwen() { return {1, 53, 4}; }

ImageLimitsResult chat_image_limits_qwen() { return {0, 0, 0, 0, 0}; }
