//! Where call markers open, and how much of a streamed tail might still
//! become one.

use crate::config::{ControlKind, ControlSpan, has_control_at};
use crate::quote::QuoteTracker;
use crate::text::{NPOS, find_byte};

pub type Markers = [Vec<u8>];

/// Earliest call marker at or after `from` that is not quoted prose. A marker
/// the model writes inside a backtick span or a code fence is the model
/// *explaining* the format; an answer that names its tags must not be parsed
/// or cut at them (#383). `full` is the whole response so the surrounding
/// lines are visible.
pub fn earliest(full: &[u8], markers: &Markers, quotes: &QuoteTracker, from: usize) -> usize {
    earliest_with_controls(full, 0, markers, quotes, from, false, &[], &[])
}

/// As `earliest`, but when `strict_tool_open` is true, `qwen_open` only
/// matches at byte offsets tagged `ControlKind::ToolOpen` in `controls`
/// (relative to `base_offset`), ignoring Markdown quoting for real control
/// tokens.
#[allow(clippy::too_many_arguments)]
pub fn earliest_with_controls(
    full: &[u8],
    base_offset: usize,
    markers: &Markers,
    quotes: &QuoteTracker,
    from: usize,
    strict_tool_open: bool,
    qwen_open: &[u8],
    controls: &[ControlSpan],
) -> usize {
    let mut position = from;
    while position < full.len() {
        let next = find_byte(full, b'<', position);
        if next == NPOS {
            break;
        }
        // The cheap question first: only a position that carries a marker is
        // worth asking about quoting, which keeps a line full of '<' linear.
        for marker in markers {
            let tag_offset = find_byte(marker, b'<', 0);
            if tag_offset != NPOS
                && next - from >= tag_offset
                && full[next - tag_offset..].starts_with(marker)
            {
                let candidate = next - tag_offset;
                if strict_tool_open && !qwen_open.is_empty() && marker.as_slice() == qwen_open {
                    if has_control_at(controls, base_offset + candidate, ControlKind::ToolOpen) {
                        return candidate;
                    }
                    continue;
                }
                if !quotes.quoted_at(next) {
                    return candidate;
                }
            }
        }
        position = next + 1;
    }
    NPOS
}

/// The earliest marker outside quoted prose and outside an unfinished
/// quotation, as a constrained reasoning phase reads it.
pub fn reasoning_tool(full: &[u8], markers: &Markers, quotes: &QuoteTracker, from: usize) -> usize {
    reasoning_tool_with_controls(full, 0, markers, quotes, from, false, &[], &[])
}

#[allow(clippy::too_many_arguments)]
pub fn reasoning_tool_with_controls(
    full: &[u8],
    base_offset: usize,
    markers: &Markers,
    quotes: &QuoteTracker,
    from: usize,
    strict_tool_open: bool,
    qwen_open: &[u8],
    controls: &[ControlSpan],
) -> usize {
    let mut found = earliest_with_controls(
        full,
        base_offset,
        markers,
        quotes,
        from,
        strict_tool_open,
        qwen_open,
        controls,
    );
    while found != NPOS {
        let is_control = strict_tool_open
            && !qwen_open.is_empty()
            && full[found..].starts_with(qwen_open)
            && has_control_at(controls, base_offset + found, ControlKind::ToolOpen);
        if is_control || !quotes.unclosed_at(found) {
            break;
        }
        found = earliest_with_controls(
            full,
            base_offset,
            markers,
            quotes,
            found + 1,
            strict_tool_open,
            qwen_open,
            controls,
        );
    }
    found
}

/// Bytes at the end of [0, end) that could still open a call marker. A
/// marker that would open inside quoted prose is prose, so it is not held.
pub fn held_prefix(full: &[u8], end: usize, markers: &Markers, quotes: &QuoteTracker) -> usize {
    held_prefix_with_controls(full, end, markers, quotes, false, &[])
}

pub fn held_prefix_with_controls(
    full: &[u8],
    end: usize,
    markers: &Markers,
    quotes: &QuoteTracker,
    strict_tool_open: bool,
    qwen_open: &[u8],
) -> usize {
    let maximum_marker = markers
        .iter()
        .filter(|marker| {
            !(strict_tool_open && !qwen_open.is_empty() && marker.as_slice() == qwen_open)
        })
        .map(Vec::len)
        .max()
        .unwrap_or(0);
    let maximum = end.min(maximum_marker.saturating_sub(1));
    for length in (1..=maximum).rev() {
        let suffix = &full[end - length..end];
        if markers.iter().any(|marker| {
            !(strict_tool_open && !qwen_open.is_empty() && marker.as_slice() == qwen_open)
                && marker.starts_with(suffix)
        }) && !quotes.quoted_at(end - length)
        {
            return length;
        }
    }
    0
}

/// `text` is a prefix of some marker (an empty text is a prefix of any).
pub fn is_prefix(text: &[u8], markers: &Markers) -> bool {
    markers.iter().any(|marker| marker.starts_with(text))
}
