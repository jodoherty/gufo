//! Unconstrained output (`ParseGeneration`): an optional reasoning phase,
//! then content with calls of the request's dialect.

use super::{Parsed, append_spans, copy, rebase, set_text};
use crate::config::{
    Config, ControlKind, ControlSpan, Error, Host, Initial, ToolChoice, Unsatisfied, find_marker,
    has_control_at,
};
use crate::framing::content_before;
use crate::markers::{earliest_with_controls, held_prefix_with_controls};
use crate::markup::{dialect, qwen};
use crate::quote::QuoteTracker;
use crate::reasoning::{LEADING, after_separator};
use crate::text::{NPOS, find_first_not_of, offset_in, substr, trim};

/// Strips duplicate `ControlKind::ReasoningClose` control tokens from
/// `parsed.text` when `strict_close` is active, preserving `parsed.spans`.
pub(crate) fn strip_duplicate_reasoning_close(
    parsed: &mut Parsed,
    text_base_offset: usize,
    close: &[u8],
    controls: &[ControlSpan],
) -> Result<(), Error> {
    if close.is_empty() || parsed.text.is_empty() || controls.is_empty() {
        return Ok(());
    }
    let abs_end = text_base_offset + parsed.text.len();
    let idx = controls.partition_point(|span| span.begin < text_base_offset);
    let has_dup = controls[idx..].iter().take_while(|span| span.begin < abs_end).any(|span| {
        span.kind == ControlKind::ReasoningClose
            && parsed.text[span.begin - text_base_offset..].starts_with(close)
    });
    if !has_dup {
        return Ok(());
    }
    let full = std::mem::take(&mut parsed.text);
    let old_spans = std::mem::take(&mut parsed.spans);
    let mut out = Vec::new();
    out.try_reserve(full.len())?;
    let mut cursor = 0;
    for span in &controls[idx..] {
        if span.begin >= abs_end {
            break;
        }
        if span.kind == ControlKind::ReasoningClose {
            let rel = span.begin - text_base_offset;
            if rel >= cursor && full[rel..].starts_with(close) {
                if rel > cursor {
                    out.extend_from_slice(&full[cursor..rel]);
                    append_spans(&mut parsed.spans, &old_spans, cursor, rel - cursor);
                }
                cursor = rel + close.len();
            }
        }
    }
    if cursor < full.len() {
        out.extend_from_slice(&full[cursor..]);
        append_spans(&mut parsed.spans, &old_spans, cursor, full.len() - cursor);
    }
    parsed.text = out;
    Ok(())
}

/// Recovers a Qwen tool call whose `<tool_call>` opener was BPE-merged with a
/// preceding character (e.g. `` `<tool_call> `` tokenized as `` ` `` + `<` +
/// `tool` + `_call` + `>`) when the model still emitted the real
/// `ControlKind::ToolClose` (`</tool_call>`) control token to end the call.
pub(crate) fn recover_tool_close_calls(
    raw: &[u8],
    parsed: &mut Parsed,
    config: &Config,
    controls: &[ControlSpan],
    host: &mut dyn Host,
) -> Result<(), Error> {
    use crate::text::find;
    if !parsed.calls.is_empty()
        || !config.markup.strict_tool_open
        || !config.markup.qwen_calls
        || !config.recognize_tools()
        || config.markup.qwen_open.is_empty()
    {
        return Ok(());
    }
    let has_tool_close = controls.iter().any(|span| span.kind == ControlKind::ToolClose);
    if !has_tool_close {
        return Ok(());
    }
    let open = &config.markup.qwen_open;
    // Locate the first `<tool_call>` in `raw` that parses into at least one
    // complete declared call whose end lands on a `ControlKind::ToolClose`
    // control token.
    let mut cursor = 0;
    while cursor < raw.len() {
        let opener = find(raw, open, cursor);
        if opener == NPOS {
            break;
        }
        let mut calls = Vec::new();
        let mut spans = Vec::new();
        qwen::parse_calls(
            &raw[opener..],
            opener,
            open,
            &config.tools,
            &mut calls,
            Some(&mut spans),
            false,
            false,
            false,
            controls,
            host,
        )?;
        calls.retain(|call| config.tools.iter().any(|tool| tool.name == call.name));
        let ends_at_control_close = !calls.is_empty()
            && spans.iter().any(|&(_begin, end)| {
                let abs_end = opener + end;
                controls
                    .iter()
                    .any(|c| c.kind == ControlKind::ToolClose && c.begin + c.size == abs_end)
            });
        if ends_at_control_close {
            // Trim the call markup out of `parsed.text` or `parsed.reasoning`.
            if !parsed.text.is_empty() {
                if let Some(rel) = find(&parsed.text, open, 0).checked_sub(0)
                    && rel != NPOS
                {
                    let old_spans = std::mem::take(&mut parsed.spans);
                    append_spans(&mut parsed.spans, &old_spans, 0, rel);
                    parsed.text.truncate(rel);
                }
            } else if !parsed.reasoning.is_empty() {
                let rel = find(&parsed.reasoning, open, 0);
                if rel != NPOS {
                    let trimmed = trim(&parsed.reasoning[..rel]).to_vec();
                    parsed.reasoning = trimmed;
                }
            }
            parsed.calls = calls;
            parsed.hide_tool_markup = true;
            return Ok(());
        }
        cursor = opener + open.len();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn parse(
    raw: &[u8],
    base_offset: usize,
    initial: Initial,
    config: &Config,
    controls: &[ControlSpan],
    enforce_required: bool,
    quotes: &mut QuoteTracker,
    partial: bool,
    track: bool,
    host: &mut dyn Host,
) -> Result<Parsed, Error> {
    let markup = &config.markup;
    let markers = &markup.markers;
    let closers = &markup.closers;
    let envelope = &markup.envelope;
    let reasoning = &config.reasoning;
    let separator = &markup.reasoning_separator;
    let tools = &config.tools;
    let choice = config.choice;
    let required = choice == ToolChoice::Required;
    let strict_tool = markup.strict_tool_open;
    let qwen_open = &markup.qwen_open;
    quotes.reset(raw, 0);
    let mut parsed = Parsed::default();
    let mut content = raw;
    let mut text_base_offset = base_offset;
    let mut reasoning_call_context: &[u8] = &[];
    let mut reasoning_call_base: usize = base_offset;
    let mut unfinished_reasoning_quote = false;
    let recognize = config.recognize_tools();
    let tool_marker = |text: &[u8], text_base: usize, quotes: &mut QuoteTracker| {
        quotes.reset(text, 0);
        if recognize {
            earliest_with_controls(
                text,
                text_base,
                markers,
                quotes,
                0,
                strict_tool,
                qwen_open,
                controls,
            )
        } else {
            NPOS
        }
    };

    match initial {
        Initial::Reasoning => {
            if !reasoning.open.is_empty()
                && content.starts_with(&reasoning.open)
                && (!reasoning.strict_open
                    || has_control_at(controls, base_offset, ControlKind::ReasoningOpen))
            {
                content = &content[reasoning.open.len()..];
            }
            let content_base = base_offset + offset_in(raw, content);
            let mut think_end = find_marker(
                content,
                content_base,
                0,
                &reasoning.close,
                reasoning.strict_close,
                ControlKind::ReasoningClose,
                controls,
            );
            let marker = tool_marker(content, content_base, quotes);
            if marker < think_end {
                think_end = NPOS;
            }
            if think_end == NPOS {
                parsed.reasoning = copy(trim(substr(content, 0, marker)))?;
                if marker == NPOS {
                    if enforce_required && required {
                        return Err(Error::ToolChoiceUnsatisfied(Unsatisfied::NotProduced));
                    }
                    return Ok(parsed);
                }
                reasoning_call_context = content;
                reasoning_call_base = content_base;
                let marker_is_control = strict_tool
                    && !qwen_open.is_empty()
                    && content[marker..].starts_with(qwen_open)
                    && has_control_at(controls, content_base + marker, ControlKind::ToolOpen);
                unfinished_reasoning_quote = !marker_is_control && quotes.unclosed_at(marker);
                text_base_offset = content_base + marker;
                set_text(&mut parsed, &content[marker..], raw, track)?;
            } else {
                parsed.reasoning = copy(trim(&content[..think_end]))?;
                content = &content[think_end + reasoning.close.len()..];
                let after = after_separator(content, separator);
                text_base_offset = base_offset + offset_in(raw, after);
                set_text(&mut parsed, after, raw, track)?;
            }
        }
        Initial::Auto => {
            // Only the initial phase has reasoning markup semantics. A literal
            // tag inside an argument (or quoted ordinary text) must never be
            // stripped.
            let leading = find_first_not_of(content, LEADING);
            let think_start = if !reasoning.open.is_empty()
                && leading != NPOS
                && content[leading..].starts_with(&reasoning.open)
                && (!reasoning.strict_open
                    || has_control_at(controls, base_offset + leading, ControlKind::ReasoningOpen))
            {
                leading
            } else {
                NPOS
            };
            if think_start != NPOS {
                let think_content_start = think_start + reasoning.open.len();
                let mut think_end = find_marker(
                    content,
                    base_offset,
                    think_content_start,
                    &reasoning.close,
                    reasoning.strict_close,
                    ControlKind::ReasoningClose,
                    controls,
                );
                let marker = tool_marker(
                    &content[think_content_start..],
                    base_offset + think_content_start,
                    quotes,
                );
                if marker != NPOS && think_content_start + marker < think_end {
                    think_end = NPOS;
                }
                if think_end != NPOS {
                    parsed.reasoning = copy(trim(&content[think_content_start..think_end]))?;
                    let remaining =
                        after_separator(&content[think_end + reasoning.close.len()..], separator);
                    let remaining_base = base_offset + offset_in(raw, remaining);
                    if think_start > 0 {
                        set_text(&mut parsed, &content[..think_start], raw, track)?;
                        parsed.text.try_reserve(remaining.len())?;
                        parsed.text.extend_from_slice(remaining);
                        if track && !remaining.is_empty() {
                            parsed.spans.push(crate::events::Span {
                                begin: offset_in(raw, remaining),
                                size: remaining.len(),
                            });
                        }
                        text_base_offset = remaining_base.saturating_sub(think_start);
                    } else {
                        text_base_offset = remaining_base;
                        set_text(&mut parsed, remaining, raw, track)?;
                    }
                } else {
                    let remaining = &content[think_content_start..];
                    parsed.reasoning = copy(trim(substr(remaining, 0, marker)))?;
                    set_text(&mut parsed, &content[..think_start], raw, track)?;
                    if marker != NPOS {
                        reasoning_call_context = remaining;
                        reasoning_call_base = base_offset + think_content_start;
                        let marker_is_control = strict_tool
                            && !qwen_open.is_empty()
                            && remaining[marker..].starts_with(qwen_open)
                            && has_control_at(
                                controls,
                                reasoning_call_base + marker,
                                ControlKind::ToolOpen,
                            );
                        unfinished_reasoning_quote =
                            !marker_is_control && quotes.unclosed_at(marker);
                        parsed.text.try_reserve(remaining.len() - marker)?;
                        parsed.text.extend_from_slice(&remaining[marker..]);
                        if track {
                            parsed.spans.push(crate::events::Span {
                                begin: offset_in(raw, remaining) + marker,
                                size: remaining.len() - marker,
                            });
                        }
                        text_base_offset =
                            (reasoning_call_base + marker).saturating_sub(think_start);
                    }
                }
            } else {
                text_base_offset = base_offset;
                set_text(&mut parsed, content, raw, track)?;
            }
        }
        Initial::Content | Initial::ContentAfterReasoning => {
            // After reasoning the prompt closed, the model writes the
            // separator.
            let text = if initial == Initial::ContentAfterReasoning {
                after_separator(content, separator)
            } else {
                content
            };
            text_base_offset = base_offset + offset_in(raw, text);
            set_text(&mut parsed, text, raw, track)?;
        }
    }

    quotes.reset(&parsed.text, 0);
    let marker = earliest_with_controls(
        &parsed.text,
        text_base_offset,
        markers,
        quotes,
        0,
        strict_tool,
        qwen_open,
        controls,
    );
    if choice != ToolChoice::None && !tools.is_empty() && marker != NPOS {
        let marker_is_control = strict_tool
            && !qwen_open.is_empty()
            && parsed.text[marker..].starts_with(qwen_open)
            && has_control_at(controls, text_base_offset + marker, ControlKind::ToolOpen);
        if partial
            && (unfinished_reasoning_quote || (!marker_is_control && quotes.unclosed_at(marker)))
        {
            return Ok(parsed);
        }
        let mut spans = Vec::new();
        {
            let text_from_tools = &parsed.text[marker..];
            // The outer envelope selects the format, as in llama.cpp's model
            // parsers. Scanning both dialects would turn a literal call
            // inside an argument into an additional API invocation.
            if markup.qwen_calls && text_from_tools.starts_with(&markup.qwen_open) {
                qwen::parse_calls(
                    &parsed.text,
                    text_base_offset,
                    &markup.qwen_open,
                    tools,
                    &mut parsed.calls,
                    None,
                    unfinished_reasoning_quote,
                    markup.unenforced_values,
                    partial,
                    strict_tool,
                    controls,
                    host,
                )?;
            } else {
                dialect::parse_calls(
                    text_from_tools,
                    markup,
                    tools,
                    &mut parsed.calls,
                    &mut spans,
                    partial && !unfinished_reasoning_quote && !quotes.unclosed_at(marker),
                    host,
                )?;
            }
        }
        parsed.calls.retain(|call| tools.iter().any(|tool| tool.name == call.name));
        if parsed.calls.is_empty() && unfinished_reasoning_quote && !required {
            // The tentative implicit end of reasoning was an invalid quoted
            // example. Preserve it in its original phase, including a later
            // explicit boundary.
            let end = find_marker(
                reasoning_call_context,
                reasoning_call_base,
                0,
                &reasoning.close,
                reasoning.strict_close,
                ControlKind::ReasoningClose,
                controls,
            );
            if end != NPOS {
                let after = end + reasoning.close.len();
                parsed = parse(
                    &reasoning_call_context[after..],
                    reasoning_call_base + after,
                    Initial::Content,
                    config,
                    controls,
                    enforce_required,
                    quotes,
                    partial,
                    track,
                    host,
                )?;
                rebase(&mut parsed, offset_in(raw, reasoning_call_context) + after);
            } else {
                parsed.text.clear();
                parsed.spans.clear();
            }
            parsed.reasoning = copy(substr(reasoning_call_context, 0, end))?;
            return Ok(parsed);
        }
        if parsed.calls.is_empty() && !marker_is_control && quotes.unclosed_at(marker) && !required
        {
            if reasoning.strict_close {
                strip_duplicate_reasoning_close(
                    &mut parsed,
                    text_base_offset,
                    &reasoning.close,
                    controls,
                )?;
            }
            return Ok(parsed);
        }
        // An explicit stop can interrupt a call before its closing tags. Keep
        // complete calls, but do not expose an unfinished call as ordinary
        // text.
        if !parsed.calls.is_empty() || !enforce_required {
            // Text outside complete envelopes is content. Framing echoed
            // directly after a call is removed, as for Qwen calls (#383).
            let full = std::mem::take(&mut parsed.text);
            let old_spans = std::mem::take(&mut parsed.spans);
            let mut text = Vec::new();
            let mut append =
                |part: &[u8], spans: &mut Vec<crate::events::Span>| -> Result<(), Error> {
                    text.try_reserve(part.len())?;
                    text.extend_from_slice(part);
                    if !part.is_empty() {
                        append_spans(spans, &old_spans, offset_in(&full, part), part.len());
                    }
                    Ok(())
                };
            let quotes = &*quotes;
            append(
                content_before(&full, 0, marker, closers, envelope, quotes, tools, false),
                &mut parsed.spans,
            )?;
            let mut cursor = marker;
            for &(begin, end) in &spans {
                append(
                    content_before(
                        &full,
                        cursor,
                        marker + begin,
                        closers,
                        envelope,
                        quotes,
                        tools,
                        cursor > marker,
                    ),
                    &mut parsed.spans,
                )?;
                cursor = marker + end;
            }
            if !spans.is_empty() {
                let mut unfinished = earliest_with_controls(
                    &full,
                    text_base_offset,
                    markers,
                    quotes,
                    cursor,
                    strict_tool,
                    qwen_open,
                    controls,
                );
                if unfinished == NPOS && !enforce_required && required {
                    let held = held_prefix_with_controls(
                        &full,
                        full.len(),
                        markers,
                        quotes,
                        strict_tool,
                        qwen_open,
                    );
                    if held > 0 {
                        unfinished = full.len() - held;
                    }
                }
                append(
                    content_before(
                        &full, cursor, unfinished, closers, envelope, quotes, tools, true,
                    ),
                    &mut parsed.spans,
                )?;
            }
            parsed.text = text;
            parsed.hide_tool_markup = true;
        }
    } else if recognize {
        // No marker: the text is content, but the framing it carries still
        // goes. The streamed response drops it as the turn ends, and both
        // transports must report the same content.
        let part = content_before(
            &parsed.text,
            0,
            parsed.text.len(),
            closers,
            envelope,
            quotes,
            tools,
            false,
        );
        let mut spans = Vec::new();
        if !part.is_empty() {
            append_spans(&mut spans, &parsed.spans, offset_in(&parsed.text, part), part.len());
        }
        let part = copy(part)?;
        parsed.text = part;
        parsed.spans = spans;
    }
    if reasoning.strict_close {
        strip_duplicate_reasoning_close(&mut parsed, text_base_offset, &reasoning.close, controls)?;
    }
    if enforce_required && required && parsed.calls.is_empty() {
        return Err(Error::ToolChoiceUnsatisfied(Unsatisfied::NotProduced));
    }
    Ok(parsed)
}
