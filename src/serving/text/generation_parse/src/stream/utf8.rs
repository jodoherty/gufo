//! Token pieces can split a Unicode scalar or contain malformed byte
//! fallback output, as C++ `core::Utf8Decoder` reads them: incomplete valid
//! prefixes wait for the next piece, while malformed subsequences become
//! U+FFFD.

use crate::config::{ControlSpan, Error};

const REPLACEMENT: &[u8] = "\u{fffd}".as_bytes();

#[derive(Debug, Clone, Default)]
pub struct Decoder {
    pending: Vec<u8>,
}

impl Decoder {
    /// Appends the complete scalars of `pending + bytes` to `output`; with
    /// `last`, an incomplete tail becomes U+FFFD.
    pub fn push(&mut self, bytes: &[u8], last: bool, output: &mut Vec<u8>) -> Result<(), Error> {
        self.push_impl(bytes, last, output, None)
    }

    /// Like `push`, but returns decoded offsets for the new input piece's raw
    /// byte boundaries. Pending bytes from earlier pieces are included in the
    /// mapping, so a replacement before this piece is accounted for.
    pub fn push_with_offsets(
        &mut self,
        bytes: &[u8],
        last: bool,
        output: &mut Vec<u8>,
    ) -> Result<Vec<usize>, Error> {
        let mut offsets = Vec::new();
        self.push_impl(bytes, last, output, Some(&mut offsets))?;
        Ok(offsets)
    }

    fn push_impl(
        &mut self,
        bytes: &[u8],
        last: bool,
        output: &mut Vec<u8>,
        mut offsets: Option<&mut Vec<usize>>,
    ) -> Result<(), Error> {
        let pending_len = self.pending.len();
        if self.pending.is_empty() && bytes.is_ascii() {
            output.try_reserve(bytes.len())?;
            output.extend_from_slice(bytes);
            if let Some(map) = offsets.as_mut() {
                map.clear();
                map.try_reserve(bytes.len() + 1)?;
                for index in 0..=bytes.len() {
                    map.push(index);
                }
            }
            return Ok(());
        }
        self.pending.try_reserve(bytes.len())?;
        self.pending.extend_from_slice(bytes);
        let mut local = Vec::new();
        let used = if offsets.is_some() {
            local.try_reserve(self.pending.len() + 1)?;
            local.resize(self.pending.len() + 1, usize::MAX);
            decode_impl(&self.pending, last, output, Some(local.as_mut_slice()))?
        } else {
            decode(&self.pending, last, output)?
        };
        self.pending.drain(..used);
        if let Some(map) = offsets.as_mut() {
            map.clear();
            map.try_reserve(local.len())?;
            map.extend_from_slice(&local[pending_len..]);
        }
        Ok(())
    }
}

fn record_valid(
    offsets: &mut Option<&mut [usize]>,
    start: usize,
    end: usize,
    decoded_start: usize,
) {
    if let Some(map) = offsets.as_deref_mut() {
        for index in start..=end {
            if index < map.len() {
                map[index] = decoded_start + (index - start);
            }
        }
    }
}

fn record_replacement(
    offsets: &mut Option<&mut [usize]>,
    start: usize,
    end: usize,
    decoded_start: usize,
) {
    if let Some(map) = offsets.as_deref_mut() {
        for index in start..end {
            if index < map.len() {
                map[index] = decoded_start;
            }
        }
        if end < map.len() {
            map[end] = decoded_start + REPLACEMENT.len();
        }
    }
}

/// Append valid runs and replacements, optionally recording each raw byte
/// boundary's decoded offset relative to the output length on entry.
fn decode_impl(
    bytes: &[u8],
    last: bool,
    output: &mut Vec<u8>,
    mut offsets: Option<&mut [usize]>,
) -> Result<usize, Error> {
    if let Some(map) = offsets.as_deref_mut() {
        map.fill(usize::MAX);
        if !map.is_empty() {
            map[0] = 0;
        }
    }
    let output_base = output.len();
    let mut offset = 0;
    let mut valid_start = 0;
    while offset < bytes.len() {
        let lead = bytes[offset];
        if lead < 0x80 {
            offset += 1;
            continue;
        }
        let length = match lead {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => 0,
        };
        let mut prefix = 1;
        while prefix < length && offset + prefix < bytes.len() {
            let byte = bytes[offset + prefix];
            if !(0x80..=0xBF).contains(&byte)
                || (prefix == 1
                    && ((lead == 0xE0 && byte < 0xA0)
                        || (lead == 0xED && byte > 0x9F)
                        || (lead == 0xF0 && byte < 0x90)
                        || (lead == 0xF4 && byte > 0x8F)))
            {
                break;
            }
            prefix += 1;
        }
        if prefix == length {
            offset += length;
        } else if length != 0 && offset + prefix == bytes.len() && !last {
            break;
        } else {
            record_valid(&mut offsets, valid_start, offset, output.len() - output_base);
            let replacement = output.len() - output_base + (offset - valid_start);
            let valid = &bytes[valid_start..offset];
            output.try_reserve(valid.len() + REPLACEMENT.len())?;
            output.extend_from_slice(valid);
            output.extend_from_slice(REPLACEMENT);
            record_replacement(&mut offsets, offset, offset + prefix, replacement);
            offset += prefix;
            valid_start = offset;
        }
    }
    record_valid(&mut offsets, valid_start, offset, output.len() - output_base);
    output.try_reserve(offset - valid_start)?;
    output.extend_from_slice(&bytes[valid_start..offset]);
    if let Some(map) = offsets {
        let mut previous = 0;
        for entry in map.iter_mut() {
            if *entry == usize::MAX {
                *entry = previous;
            } else {
                previous = *entry;
            }
        }
        if !map.is_empty() {
            map[bytes.len()] = output.len() - output_base;
        }
    }
    Ok(offset)
}

/// Append valid runs and replacements, leaving any incomplete final scalar for the next piece.
fn decode(bytes: &[u8], last: bool, output: &mut Vec<u8>) -> Result<usize, Error> {
    decode_impl(bytes, last, output, None)
}

/// Decodes a complete response and translates raw control spans to decoded
/// byte ranges. This is used by the whole-response C ABI, where the input and
/// output buffers can have different lengths after malformed UTF-8 replacement.
pub(crate) fn decode_with_controls(
    bytes: &[u8],
    controls: &[ControlSpan],
) -> Result<(Vec<u8>, Vec<ControlSpan>), Error> {
    if controls.is_empty() {
        let mut decoded = Vec::new();
        Decoder::default().push(bytes, true, &mut decoded)?;
        return Ok((decoded, Vec::new()));
    }
    let mut decoded = Vec::new();
    let mut offsets = Vec::new();
    offsets.try_reserve(bytes.len() + 1)?;
    offsets.resize(bytes.len() + 1, usize::MAX);
    decode_impl(bytes, true, &mut decoded, Some(offsets.as_mut_slice()))?;
    let mut mapped = Vec::new();
    mapped.try_reserve(controls.len())?;
    for span in controls {
        let Some(end) = span.begin.checked_add(span.size) else {
            continue;
        };
        let (Some(&begin), Some(&finish)) = (offsets.get(span.begin), offsets.get(end)) else {
            continue;
        };
        if begin == usize::MAX || finish == usize::MAX || finish < begin {
            continue;
        }
        mapped.push(ControlSpan { begin, size: finish - begin, kind: span.kind });
    }
    Ok((decoded, mapped))
}

#[cfg(test)]
mod tests {
    use super::{Decoder, decode_with_controls};
    use crate::config::{ControlKind, ControlSpan};

    fn decode(pieces: &[&[u8]]) -> Vec<u8> {
        let mut decoder = Decoder::default();
        let mut out = Vec::new();
        for piece in pieces {
            decoder.push(piece, false, &mut out).unwrap();
        }
        decoder.push(&[], true, &mut out).unwrap();
        out
    }

    #[test]
    fn holds_split_scalars_and_replaces_malformed_bytes() {
        assert_eq!(decode(&[b"\xE2\x82", b"\xAC"]), "€".as_bytes());
        assert_eq!(decode(&[b"a\xFFb"]), "a\u{fffd}b".as_bytes());
        assert_eq!(decode(&[b"\xE2\x82"]), "\u{fffd}".as_bytes());
        assert_eq!(decode(&[b"\xED\xA0\x80"]), "\u{fffd}\u{fffd}\u{fffd}".as_bytes());
        assert_eq!(decode(&[b"\xF0\x9F", b"\x98", b"\x80!"]), "😀!".as_bytes());
    }

    #[test]
    fn control_spans_follow_malformed_utf8_replacement() {
        let raw = b"\xFF</think>";
        let controls = [ControlSpan { begin: 1, size: 8, kind: ControlKind::ReasoningClose }];
        let (decoded, mapped) = decode_with_controls(raw, &controls).unwrap();
        assert_eq!(decoded, "\u{fffd}</think>".as_bytes());
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0].begin, 3);
        assert_eq!(mapped[0].size, 8);

        let raw = "€</think>".as_bytes();
        let controls = [ControlSpan { begin: 3, size: 8, kind: ControlKind::ReasoningClose }];
        let (decoded, mapped) = decode_with_controls(raw, &controls).unwrap();
        assert_eq!(decoded, raw);
        assert_eq!(mapped[0].begin, 3);
        assert_eq!(mapped[0].size, 8);
    }

    #[test]
    fn piece_offsets_are_relative_to_existing_output() {
        let mut decoder = Decoder::default();
        let mut out = b"Reason".to_vec();
        decoder.push(b"\xE2", false, &mut out).unwrap();
        let offsets = decoder.push_with_offsets(b"</think>", false, &mut out).unwrap();
        assert_eq!(offsets.first(), Some(&3));
        assert_eq!(offsets.last(), Some(&11));
        assert_eq!(out, "Reason\u{fffd}</think>".as_bytes());
    }
}
