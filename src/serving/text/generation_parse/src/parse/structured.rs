//! Output under a response format or the tool grammar
//! (`ParseStructuredGeneration`). Markers in JSON strings are data; only the
//! initial reasoning phase has markup semantics.

use super::plain::strip_duplicate_reasoning_close;
use super::{Parsed, copy, rebase, set_text};
use crate::config::{
    Config, ControlKind, ControlSpan, Error, Host, Initial, ToolChoice, Unsatisfied, find_marker,
    has_control_at,
};
use crate::events::Span;
use crate::framing::content_before;
use crate::markers::{
    earliest_with_controls, held_prefix_with_controls, is_prefix, reasoning_tool_with_controls,
};
use crate::markup::qwen;
use crate::quote::QuoteTracker;
use crate::reasoning::{LEADING, after_separator};
use crate::text::{NPOS, find_first_not_of, offset_in, substr, trim};

#[allow(clippy::too_many_arguments)]
pub fn parse(
    raw: &[u8],
    initial: Initial,
    config: &Config,
    controls: &[ControlSpan],
    enforce_required: bool,
    tool_only: bool,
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
    let mut parsed = Parsed::default();
    let source = raw;
    let mut raw = raw;
    let mut initial = initial;
    if initial == Initial::Auto {
        let leading = find_first_not_of(raw, LEADING);
        if !reasoning.open.is_empty()
            && leading != NPOS
            && raw[leading..].starts_with(&reasoning.open)
            && (!reasoning.strict_open
                || has_control_at(controls, leading, ControlKind::ReasoningOpen))
        {
            raw = &raw[leading..];
            initial = Initial::Reasoning;
        }
    }
    if initial == Initial::Reasoning {
        if !reasoning.open.is_empty()
            && raw.starts_with(&reasoning.open)
            && (!reasoning.strict_open
                || has_control_at(controls, offset_in(source, raw), ControlKind::ReasoningOpen))
        {
            raw = &raw[reasoning.open.len()..];
        }
        let raw_base = offset_in(source, raw);
        let end = find_marker(
            raw,
            raw_base,
            0,
            &reasoning.close,
            reasoning.strict_close,
            ControlKind::ReasoningClose,
            controls,
        );
        quotes.reset(raw, 0);
        let call = if config.recognize_tools() {
            reasoning_tool_with_controls(
                raw,
                raw_base,
                &markup.reasoning_markers,
                quotes,
                0,
                strict_tool,
                qwen_open,
                controls,
            )
        } else {
            NPOS
        };
        if call < end {
            let call_is_control = strict_tool
                && !qwen_open.is_empty()
                && raw[call..].starts_with(qwen_open)
                && has_control_at(controls, raw_base + call, ControlKind::ToolOpen);
            if partial && !call_is_control && quotes.unclosed_at(call) {
                return Ok(parsed);
            }
            parsed.reasoning = copy(&raw[..call])?;
            raw = &raw[call..];
        } else {
            parsed.reasoning = copy(substr(raw, 0, end))?;
            if end == NPOS {
                return Ok(parsed);
            }
            raw = after_separator(&raw[end + reasoning.close.len()..], separator);
        }
    } else if initial == Initial::ContentAfterReasoning {
        raw = after_separator(raw, separator);
    }
    let trimmed = trim(raw);
    let held_opener = required && trimmed.is_empty() && !raw.is_empty() && is_prefix(raw, markers);
    let content = if tool_only || held_opener { raw } else { trimmed };
    let content_base = offset_in(source, content);
    quotes.reset(content, 0);
    let first = earliest_with_controls(
        content,
        content_base,
        markers,
        quotes,
        0,
        strict_tool,
        qwen_open,
        controls,
    );
    if !tools.is_empty()
        && choice != ToolChoice::None
        && (tool_only || first == 0)
        && first != NPOS
        && !(markup.qwen_calls && content[first..].starts_with(&markup.qwen_open))
    {
        let mut native = super::plain::parse(
            content,
            content_base,
            Initial::Content,
            config,
            controls,
            enforce_required,
            quotes,
            partial,
            track,
            host,
        )?;
        rebase(&mut native, content_base);
        native.reasoning = parsed.reasoning;
        return Ok(native);
    }
    let tool_start = &markup.qwen_open;
    let mut marker = if tool_only { first } else { 0 };
    if tool_only && required && marker == NPOS {
        let held = held_prefix_with_controls(
            content,
            content.len(),
            markers,
            quotes,
            strict_tool,
            qwen_open,
        );
        if held > 0 {
            marker = content.len() - held;
        }
    }
    let starts_tool = markup.qwen_calls
        && content.starts_with(tool_start)
        && (!strict_tool || has_control_at(controls, content_base, ControlKind::ToolOpen));
    if !tools.is_empty()
        && choice != ToolChoice::None
        && !content.is_empty()
        && marker != NPOS
        && (tool_only || starts_tool || is_prefix(content, markers))
    {
        let mut call = Parsed::default();
        let mut spans = Vec::new();
        qwen::parse_calls(
            content,
            content_base,
            tool_start,
            tools,
            &mut call.calls,
            if tool_only { Some(&mut spans) } else { None },
            false,
            markup.unenforced_values,
            partial,
            strict_tool,
            controls,
            host,
        )?;
        if tool_only {
            let quotes = &*quotes;
            let mut append = |part: &[u8]| -> Result<(), Error> {
                call.text.try_reserve(part.len())?;
                call.text.extend_from_slice(part);
                if track && !part.is_empty() {
                    call.spans.push(Span { begin: offset_in(source, part), size: part.len() });
                }
                Ok(())
            };
            let mut cursor = 0;
            for &(begin, end) in &spans {
                append(content_before(
                    content,
                    cursor,
                    begin,
                    closers,
                    envelope,
                    quotes,
                    tools,
                    cursor > 0,
                ))?;
                cursor = end;
            }
            let tail = &content[cursor..];
            let mut unfinished = earliest_with_controls(
                content,
                content_base,
                markers,
                quotes,
                cursor,
                strict_tool,
                qwen_open,
                controls,
            );
            if unfinished != NPOS {
                unfinished -= cursor;
            } else if !enforce_required && required {
                let held = held_prefix_with_controls(
                    content,
                    content.len(),
                    markers,
                    quotes,
                    strict_tool,
                    qwen_open,
                );
                if held > 0 {
                    // Wraps as C++ size_t does when the held bytes start
                    // before `cursor`; the stop then falls before it.
                    unfinished = tail.len().wrapping_sub(held);
                }
            }
            let limit = if spans.is_empty() { marker } else { unfinished };
            let stop = if limit == NPOS {
                content.len()
            } else {
                cursor.wrapping_add(limit).min(content.len())
            };
            // The model repeats the framing of the call it just made; that
            // echo is markup, not prose the client should replay on the next
            // turn (#383).
            append(content_before(
                content,
                cursor,
                stop,
                closers,
                envelope,
                quotes,
                tools,
                cursor > 0,
            ))?;
        }
        let marker_is_control = strict_tool
            && !qwen_open.is_empty()
            && marker < content.len()
            && content[marker..].starts_with(qwen_open)
            && has_control_at(controls, content_base + marker, ControlKind::ToolOpen);
        if call.calls.is_empty()
            && marker != NPOS
            && !marker_is_control
            && quotes.unclosed_at(marker)
            && !required
        {
            set_text(&mut parsed, raw, source, track)?;
            if tool_only && reasoning.strict_close {
                strip_duplicate_reasoning_close(
                    &mut parsed,
                    offset_in(source, raw),
                    &reasoning.close,
                    controls,
                )?;
            }
            return Ok(parsed);
        }
        call.hide_tool_markup = true;
        if call.calls.is_empty() && enforce_required && required {
            return Err(Error::ToolChoiceUnsatisfied(Unsatisfied::NotCompleted));
        }
        call.reasoning = parsed.reasoning;
        if tool_only && reasoning.strict_close {
            strip_duplicate_reasoning_close(&mut call, content_base, &reasoning.close, controls)?;
        }
        return Ok(call);
    }
    if enforce_required && required {
        return Err(Error::ToolChoiceUnsatisfied(Unsatisfied::NotCompleted));
    }
    // A constrained turn that produced no call is still reported without
    // framing: the streamed response drops it as the turn ends, and both
    // transports must report the same content.
    let text = if tool_only {
        content_before(raw, 0, raw.len(), closers, envelope, quotes, tools, false)
    } else {
        raw
    };
    set_text(&mut parsed, text, source, track)?;
    if tool_only && reasoning.strict_close {
        strip_duplicate_reasoning_close(
            &mut parsed,
            offset_in(source, text),
            &reasoning.close,
            controls,
        )?;
    }
    Ok(parsed)
}
