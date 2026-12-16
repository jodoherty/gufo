#include <algorithm>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/constraint/json_constraint.hpp"

namespace gufo::sampling {

JsonConstraint::State JsonConstraint::Advance(const State& state,
                                              unsigned char byte, bool control,
                                              bool strict_close,
                                              bool strict_tool) const {
  State next;
  for (const auto& stack : state) {
    if (stack.symbols.empty())
      continue;
    const auto symbol = stack.symbols.back();
    if (control && !(symbol & kControl))
      continue;
    if (symbol & kLexeme) {
      const auto& lexeme = lexemes_.at(symbol & kSymbolMask);
      if (!lexeme->AllowsByte(byte))
        continue;
      auto lexeme_state = stack.lexeme;
      const auto result = lexeme->AdvanceControl(lexeme_state, byte, control,
                                                 strict_close, strict_tool);
      if (!result.prefix && !result.complete)
        continue;
      Stack candidate{stack.symbols, std::move(lexeme_state),
                      stack.used_parameters};
      if (result.complete) {
        if (result.prefix)
          next.push_back(candidate);
        candidate.symbols.pop_back();
        candidate.lexeme.clear();
      }
      next.push_back(std::move(candidate));
    } else if (classes_.at(symbol & kSymbolMask).test(byte)) {
      next.push_back(stack);
      auto& symbols = next.back().symbols;
      symbols.pop_back();
      if (!control && !symbols.empty()) {
        if (strict_close && symbols.back() == reasoning_close_enter_)
          symbols.back() = reasoning_close_base_;
        else if (strict_tool && symbols.back() == prose_enter_)
          symbols.back() = prose_base_;
      }
    }
  }
  return Expand(std::move(next));
}

bool JsonConstraint::AllowsControl(const State& state) const {
  return std::ranges::any_of(state, [](const auto& stack) {
    return !stack.symbols.empty() && (stack.symbols.back() & kControl) != 0;
  });
}

bool ConstraintVocabulary::StrictClose(
    const JsonConstraint& grammar) const noexcept {
  if (grammar.reasoning_close_.empty() || control_tokens_.empty())
    return false;
  for (const auto token : control_tokens_) {
    if (pieces_[token].text == grammar.reasoning_close_)
      return true;
  }
  return false;
}

bool ConstraintVocabulary::StrictTool(
    const JsonConstraint& grammar) const noexcept {
  if (control_tokens_.empty())
    return false;
  const auto has_prefix = [&](std::string_view marker) {
    if (marker.empty())
      return false;
    for (const auto token : control_tokens_) {
      const auto& text = pieces_[token].text;
      if (text.size() >= 2 && marker.starts_with(text))
        return true;
    }
    return false;
  };
  return has_prefix(grammar.tool_open_marker_) ||
         has_prefix(grammar.reasoning_tool_prefix_);
}

JsonConstraint::State ConstraintVocabulary::Accept(
    const JsonConstraint& grammar, const JsonConstraint::State& state,
    std::uint32_t token) const {
  const auto& piece = pieces_.at(token);
  if ((piece.stop || (grammar.automatic_tools_ && piece.text.empty())) &&
      grammar.Complete(state))
    return state;
  if (piece.stop || piece.text.empty())
    throw ConstraintRuntimeError("invalid token accepted by JSON constraint");
  const bool strict_close = StrictClose(grammar);
  const bool strict_tool = StrictTool(grammar);
  auto next = state;
  for (unsigned char byte : piece.text)
    next =
        grammar.Advance(next, byte, piece.control, strict_close, strict_tool);
  if (next.empty())
    throw ConstraintRuntimeError("invalid token accepted by JSON constraint");
  return next;
}

bool ConstraintVocabulary::Allows(const JsonConstraint& grammar,
                                  const JsonConstraint::State& state,
                                  std::uint32_t token) const {
  const auto& piece = pieces_.at(token);
  if (grammar.stop_only_when_complete_ && grammar.Complete(state))
    return piece.stop;
  if (piece.stop)
    return grammar.Complete(state);
  if (piece.text.empty())
    return grammar.automatic_tools_ && grammar.Complete(state);
  if (piece.control && !grammar.AllowsControl(state))
    return false;
  const bool strict_close = StrictClose(grammar);
  const bool strict_tool = StrictTool(grammar);
  auto next = state;
  for (const unsigned char byte : piece.text) {
    next =
        grammar.Advance(next, byte, piece.control, strict_close, strict_tool);
    if (next.empty())
      return false;
  }
  return true;
}

std::string JsonConstraint::ForcedPrefix(const State& state,
                                         std::size_t max_bytes,
                                         const WhitespaceStyle* style,
                                         char previous_byte) const {
  if (state.empty() || max_bytes == 0 || Complete(state) || InReasoning(state))
    return {};
  const auto* ws_lexeme = JsonSchemaLexeme::Whitespace().get();
  State cur = state;
  std::string out;
  out.reserve(std::min<std::size_t>(max_bytes, 64));
  char prev = previous_byte;
  bool depth_changed = false;
  while (out.size() < max_bytes) {
    if (cur.empty() || Complete(cur) || InReasoning(cur))
      break;
    std::bitset<256> bytes;
    bool optional_ws = false;
    bool blocked = false;
    for (const auto& stack : cur) {
      if (stack.symbols.empty()) {
        blocked = true;
        break;
      }
      const auto sym = stack.symbols.back();
      if (sym & kLexeme) {
        if (lexemes_.at(sym & kSymbolMask).get() == ws_lexeme) {
          optional_ws = true;
        } else {
          blocked = true;
          break;
        }
      } else {
        bytes |= classes_.at(sym & kSymbolMask);
      }
    }
    if (blocked || bytes.count() != 1) {
      // Even when the value after ':' offers a choice (boolean, number, union),
      // emit the observed post-colon space (e.g., `": "`) so pretty-printed
      // BPE tokenizers match their merged `": "` token instead of stopping at
      // bare `":"`.
      if (optional_ws && style != nullptr && !out.empty() && prev == ':' &&
          style->has_colon && !style->after_colon.empty() &&
          out.size() + style->after_colon.size() <= max_bytes) {
        auto next = cur;
        bool ok = true;
        for (unsigned char b : style->after_colon) {
          next = Advance(next, b);
          if (next.empty()) {
            ok = false;
            break;
          }
        }
        if (ok)
          out.append(style->after_colon);
      }
      break;
    }
    unsigned char forced = 0;
    for (std::size_t b = 0; b < 256; ++b) {
      if (bytes.test(b)) {
        forced = static_cast<unsigned char>(b);
        break;
      }
    }
    std::string_view ws;
    if (optional_ws) {
      if (style == nullptr)
        break;
      const bool pretty_indented =
          (style->has_open &&
           style->after_open.find('\n') != std::string::npos) ||
          (style->has_comma &&
           style->after_comma.find('\n') != std::string::npos);
      if (depth_changed && pretty_indented)
        break;
      if (forced == ':' || forced == ',' || prev == ' ' || prev == '\t') {
        ws = {};
      } else if (prev == '\n') {
        if (forced == '}' || forced == ']') {
          if (!style->has_close)
            break;
          ws = style->before_close;
        } else if (style->has_comma) {
          ws = style->after_comma;
        } else if (style->has_open) {
          ws = style->after_open;
        } else {
          break;
        }
        if (!ws.empty() && ws.front() == '\n')
          ws.remove_prefix(1);
      } else if (forced == '}' || forced == ']') {
        if (style->has_close) {
          ws = style->before_close;
        } else if (style->has_open && !pretty_indented) {
          ws = {};
        } else {
          break;
        }
      } else if (prev == ':') {
        if (!style->has_colon)
          break;
        ws = style->after_colon;
      } else if (prev == ',') {
        if (style->has_comma) {
          ws = style->after_comma;
        } else if (style->has_open) {
          ws = style->after_open;
        } else {
          break;
        }
      } else if (prev == '{' || prev == '[') {
        if (!style->has_open)
          break;
        ws = style->after_open;
      } else if (prev == '\0') {
        ws = {};
      } else {
        break;
      }
    }
    if (out.size() + ws.size() + 1 > max_bytes)
      break;
    auto next = cur;
    bool ok = true;
    for (unsigned char b : ws) {
      next = Advance(next, b);
      if (next.empty()) {
        ok = false;
        break;
      }
    }
    if (!ok)
      break;
    next = Advance(next, forced);
    if (next.empty())
      break;
    out.append(ws);
    out.push_back(static_cast<char>(forced));
    if (forced == '{' || forced == '[' || forced == '}' || forced == ']')
      depth_changed = true;
    prev = static_cast<char>(forced);
    cur = std::move(next);
  }
  return out;
}

std::vector<std::uint32_t> ConstraintVocabulary::TokenizeForcedPrefix(
    const JsonConstraint& grammar, const JsonConstraint::State& state,
    std::string_view bytes, std::size_t max_tokens) const {
  if (bytes.empty() || max_tokens == 0)
    return {};
  const auto is_letter = [](unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  const auto is_json_punct = [](unsigned char c) {
    return c == '"' || c == ':' || c == ',' || c == '{' || c == '}' ||
           c == '[' || c == ']';
  };
  // 1-D Viterbi DP over the vocabulary trie: minimize (token_count,
  // sum_of_token_ids). In BPE vocabularies, lower token IDs correspond to
  // earlier merge ranks, so among equal-token-count splits this selects the
  // canonical BPE split (e.g. `customer` + `_record` over `customer_r` +
  // `ecord`). Forbid tokens that straddle a JSON punctuation/letter boundary.
  const std::size_t n = bytes.size();
  constexpr std::uint32_t kInf = UINT32_MAX;
  struct NodeCost {
    std::uint32_t count{kInf};
    std::uint64_t id_sum{UINT64_MAX};
    std::uint32_t prev{0};
    std::uint32_t token{kInf};
  };
  std::vector<NodeCost> dp(n + 1);
  dp[0] = {.count = 0, .id_sum = 0, .prev = 0, .token = kInf};
  std::size_t farthest = 0;

  // Control tokens are excluded from `trie_` so they are never selected inside
  // JSON or tool-argument data. Track per-byte grammar states when the
  // vocabulary has control tokens so structural framing (e.g. `<tool_call>`)
  // still selects its control token over a multi-token BPE spelling.
  std::vector<JsonConstraint::State> prefix_states;
  if (!control_tokens_.empty()) {
    prefix_states.reserve(n);
    prefix_states.push_back(state);
    for (std::size_t i = 0; i + 1 < n; ++i) {
      auto next = grammar.Advance(prefix_states.back(),
                                  static_cast<unsigned char>(bytes[i]));
      if (next.empty())
        break;
      prefix_states.push_back(std::move(next));
    }
  }

  for (std::size_t i = 0; i < n; ++i) {
    if (dp[i].count == kInf)
      continue;
    if (i < prefix_states.size() && grammar.AllowsControl(prefix_states[i])) {
      for (const auto tok : control_tokens_) {
        const auto& text = pieces_[tok].text;
        const std::size_t next_pos = i + text.size();
        if (next_pos > n || bytes.substr(i, text.size()) != text)
          continue;
        if (!Allows(grammar, prefix_states[i], tok))
          continue;
        const std::uint32_t cand_count = dp[i].count + 1;
        const std::uint64_t cand_sum = dp[i].id_sum + tok;
        if (cand_count < dp[next_pos].count ||
            (cand_count == dp[next_pos].count &&
             cand_sum < dp[next_pos].id_sum)) {
          dp[next_pos] = {.count = cand_count,
                          .id_sum = cand_sum,
                          .prev = static_cast<std::uint32_t>(i),
                          .token = tok};
          if (next_pos > farthest)
            farthest = next_pos;
        }
      }
    }
    std::uint32_t node = 0;
    bool saw_letter = false;
    bool saw_punct = false;
    for (std::size_t step = 0; i + step < n; ++step) {
      const auto want = static_cast<unsigned char>(bytes[i + step]);
      if (is_letter(want))
        saw_letter = true;
      else if (is_json_punct(want))
        saw_punct = true;
      if (step > 0 && saw_letter && saw_punct)
        break;
      auto child = trie_[node].child;
      while (child != UINT32_MAX && trie_[child].byte != want)
        child = trie_[child].sibling;
      if (child == UINT32_MAX)
        break;
      node = child;
      std::uint32_t best_tok = kInf;
      for (auto tok = trie_[node].token; tok != UINT32_MAX;
           tok = next_token_[tok]) {
        if (!pieces_[tok].stop && tok < best_tok)
          best_tok = tok;
      }
      if (best_tok == kInf)
        continue;
      const std::size_t next_pos = i + step + 1;
      const std::uint32_t cand_count = dp[i].count + 1;
      const std::uint64_t cand_sum = dp[i].id_sum + best_tok;
      if (cand_count < dp[next_pos].count ||
          (cand_count == dp[next_pos].count &&
           cand_sum < dp[next_pos].id_sum)) {
        dp[next_pos] = {.count = cand_count,
                        .id_sum = cand_sum,
                        .prev = static_cast<std::uint32_t>(i),
                        .token = best_tok};
        if (next_pos > farthest)
          farthest = next_pos;
      }
    }
  }
  if (farthest == 0)
    return {};
  std::vector<std::uint32_t> path;
  for (std::size_t pos = farthest; pos > 0; pos = dp[pos].prev)
    path.push_back(dp[pos].token);
  std::ranges::reverse(path);

  std::vector<std::uint32_t> tokens;
  tokens.reserve(std::min(max_tokens, path.size()));
  auto cur = state;
  for (const auto tok : path) {
    if (tokens.size() >= max_tokens || !Allows(grammar, cur, tok))
      break;
    cur = Accept(grammar, cur, tok);
    tokens.push_back(tok);
  }
  return tokens;
}

}  // namespace gufo::sampling
