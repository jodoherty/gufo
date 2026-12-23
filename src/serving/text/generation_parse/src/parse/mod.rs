//! The whole-response parsers: plain output and output under a response
//! format or the tool grammar.

pub mod plain;
pub mod structured;

use crate::args::Call;
use crate::args::json_out::arguments_json;
use crate::config::{Config, ControlKind, ControlSpan, Error, Host, Mode, has_control_at};
use crate::events::{Event, Sink, Span};
use crate::quote::QuoteTracker;
use crate::text::{NPOS, find, offset_in};
use gufo_json::Numbers;

/// A parsed response (`ParsedGeneration`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Parsed {
    pub text: Vec<u8>,
    pub reasoning: Vec<u8>,
    pub calls: Vec<Call>,
    pub hide_tool_markup: bool,
    /// Where `text` came from, when tracked.
    pub spans: Vec<Span>,
    /// Source ranges for `text`, maintained for strict repeated-reasoning
    /// parses so control-token offsets survive markup removal.
    pub(crate) text_map: Vec<Span>,
    pub(crate) map_text: bool,
}

/// Appends the part of `source` that covers `[offset, offset + size)` of the
/// text it maps.
pub fn append_spans(output: &mut Vec<Span>, source: &[Span], mut offset: usize, mut size: usize) {
    for span in source {
        if offset >= span.size {
            offset -= span.size;
            continue;
        }
        let count = size.min(span.size - offset);
        if count > 0 {
            output.push(Span { begin: span.begin + offset, size: count });
        }
        size -= count;
        if size == 0 {
            break;
        }
        offset = 0;
    }
}

/// Sets the content to `text`, a part of `source`.
pub(crate) fn set_text(
    parsed: &mut Parsed,
    text: &[u8],
    source: &[u8],
    track: bool,
) -> Result<(), Error> {
    parsed.text.clear();
    parsed.text.try_reserve(text.len())?;
    parsed.text.extend_from_slice(text);
    parsed.spans.clear();
    parsed.text_map.clear();
    if !text.is_empty() {
        push_text_span(parsed, offset_in(source, text), text.len(), track);
    }
    Ok(())
}

pub(crate) fn rebase(parsed: &mut Parsed, offset: usize) {
    for span in &mut parsed.spans {
        span.begin += offset;
    }
    for span in &mut parsed.text_map {
        span.begin += offset;
    }
}

pub(crate) fn push_text_span(parsed: &mut Parsed, begin: usize, size: usize, track: bool) {
    if size == 0 {
        return;
    }
    if parsed.map_text {
        parsed.text_map.push(Span { begin, size });
    }
    if track {
        parsed.spans.push(Span { begin, size });
    }
}

fn absolute_text_offset(map: &[Span], offset: usize, size: usize) -> Option<usize> {
    let mut text_offset: usize = 0;
    for span in map {
        let end = text_offset.checked_add(span.size)?;
        if offset >= text_offset && offset <= end && size <= end - offset {
            return span.begin.checked_add(offset - text_offset);
        }
        text_offset = end;
    }
    None
}

/// Finds a marker in parsed text, requiring a real control token when strict
/// matching is requested. `map` translates parsed-text ranges to `raw`.
#[allow(clippy::too_many_arguments)]
fn find_text_marker(
    text: &[u8],
    map: &[Span],
    raw: &[u8],
    from: usize,
    pattern: &[u8],
    strict: bool,
    kind: ControlKind,
    controls: &[ControlSpan],
) -> usize {
    if pattern.is_empty() || from > text.len() {
        return NPOS;
    }
    if !strict {
        return find(text, pattern, from);
    }
    let mut at = from;
    while at < text.len() {
        let candidate = find(text, pattern, at);
        if candidate == NPOS {
            return NPOS;
        }
        if let Some(abs) = absolute_text_offset(map, candidate, pattern.len()) {
            let end = abs.checked_add(pattern.len());
            if end.is_some_and(|end| raw.get(abs..end) == Some(pattern))
                && has_control_at(controls, abs, kind)
            {
                return candidate;
            }
        }
        at = candidate + 1;
    }
    NPOS
}

pub(crate) fn copy(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    out.try_reserve(bytes.len())?;
    out.extend_from_slice(bytes);
    Ok(out)
}

/// Parses the response `raw` (decoded UTF-8) as the mode of `config` does
/// (`StreamingGeneration`), with sorted control-token spans in `raw`.
/// `partial` admits an unfinished trailing call when the dialect is native.
#[allow(clippy::too_many_arguments)]
pub fn parse(
    raw: &[u8],
    config: &Config,
    controls: &[ControlSpan],
    enforce_required: bool,
    partial: bool,
    track: bool,
    quotes: &mut QuoteTracker,
    host: &mut dyn Host,
) -> Result<Parsed, Error> {
    // Native grammars establish argument framing before the value completes.
    // Recovery from unconstrained/JSON fallback text still requires a full
    // call.
    let partial = partial && config.markup.native;
    match config.mode {
        Mode::Plain => {
            let mut parsed = plain::parse(
                raw,
                0,
                config.initial,
                config,
                controls,
                enforce_required,
                quotes,
                partial,
                track,
                host,
            )?;
            if config.reasoning.repeats {
                later_thoughts(&mut parsed, raw, config, controls)?;
            }
            if !partial {
                plain::recover_tool_close_calls(raw, &mut parsed, config, controls, host)?;
            }
            Ok(parsed)
        }
        Mode::Structured | Mode::ToolOnly => {
            let mut parsed = structured::parse(
                raw,
                config.initial,
                config,
                controls,
                enforce_required,
                config.mode == Mode::ToolOnly,
                quotes,
                partial,
                track,
                host,
            )?;
            // A response format is one value; only tool turns hold blocks.
            if config.mode == Mode::ToolOnly && config.reasoning.repeats {
                later_thoughts(&mut parsed, raw, config, controls)?;
            }
            if !partial {
                plain::recover_tool_close_calls(raw, &mut parsed, config, controls, host)?;
            }
            Ok(parsed)
        }
    }
}

/// Moves the thoughts content opened (`Reasoning::repeats`) from the content
/// to the reasoning, in order, as the streamed filter separates them: each
/// runs from an opener to its close (or the end), and the framing whitespace
/// after a close is dropped.
fn later_thoughts(
    parsed: &mut Parsed,
    raw: &[u8],
    config: &Config,
    controls: &[ControlSpan],
) -> Result<(), Error> {
    use crate::text::{NPOS, trim};
    let open = &config.reasoning.open;
    let close = &config.reasoning.close;
    if open.is_empty()
        || find_text_marker(
            &parsed.text,
            &parsed.text_map,
            raw,
            0,
            open,
            config.reasoning.strict_open,
            ControlKind::ReasoningOpen,
            controls,
        ) == NPOS
    {
        return Ok(());
    }
    let text = std::mem::take(&mut parsed.text);
    let spans = std::mem::take(&mut parsed.spans);
    let map = std::mem::take(&mut parsed.text_map);
    let mut content = Vec::new();
    content.try_reserve(text.len())?;
    let mut content_spans = Vec::new();
    let mut content_map = Vec::new();
    let mut keep = |from: usize, to: usize| {
        content.extend_from_slice(&text[from..to]);
        append_spans(&mut content_spans, &spans, from, to - from);
        append_spans(&mut content_map, &map, from, to - from);
    };
    let mut at = 0;
    loop {
        let opener = find_text_marker(
            &text,
            &map,
            raw,
            at,
            open,
            config.reasoning.strict_open,
            ControlKind::ReasoningOpen,
            controls,
        );
        if opener == NPOS {
            keep(at, text.len());
            break;
        }
        keep(at, opener);
        let begin = opener + open.len();
        let end = find_text_marker(
            &text,
            &map,
            raw,
            begin,
            close,
            config.reasoning.strict_close,
            ControlKind::ReasoningClose,
            controls,
        );
        let thought = trim(&text[begin..if end == NPOS { text.len() } else { end }]);
        parsed.reasoning.try_reserve(thought.len())?;
        parsed.reasoning.extend_from_slice(thought);
        if end == NPOS {
            break;
        }
        let rest = crate::reasoning::after_separator(
            &text[end + close.len()..],
            &config.markup.reasoning_separator,
        );
        at = text.len() - rest.len();
    }
    parsed.text = content;
    parsed.spans = content_spans;
    parsed.text_map = content_map;
    Ok(())
}

/// Reports `parsed` as final events.
pub fn emit_final(parsed: &Parsed, sink: &mut dyn Sink) -> Result<(), Error> {
    let stop = |accepted: bool| {
        if accepted { Ok(()) } else { Err(Error::Stopped) }
    };
    stop(sink.event(Event::FinalReasoning { text: &parsed.reasoning }))?;
    stop(sink.event(Event::FinalContent { text: &parsed.text, spans: &parsed.spans }))?;
    for (index, call) in parsed.calls.iter().enumerate() {
        let arguments = arguments_json(&call.arguments, Numbers::AsParsed)?;
        stop(sink.event(Event::FinalCall {
            index,
            name: call.name.as_bytes(),
            arguments: arguments.as_bytes(),
        }))?;
    }
    stop(sink.event(Event::FinalEnd { hide_tool_markup: parsed.hide_tool_markup }))
}
