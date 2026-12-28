//! The one function that makes outside text safe to draw.
//!
//! The terminal acts on control characters it is given: an escape sequence
//! can clear the screen, set the title or write to the clipboard. Text from
//! the model, from the keyboard or a paste, from a path or from an error
//! message must go through [`clean`] before it reaches a cell.

/// What stands in for a character that is not drawn.
pub const MARK: char = '\u{fffd}';

/// Spaces that a tab becomes.
const TAB: &str = "    ";

/// Whether `c` is a control character (C0, DEL or C1) other than a newline or
/// a tab, or a bidirectional override, embedding or isolate.
fn is_unsafe(c: char) -> bool {
    (c.is_control() && c != '\n' && c != '\t')
        || ('\u{202a}'..='\u{202e}').contains(&c)
        || ('\u{2066}'..='\u{2069}').contains(&c)
}

/// `text` with each unsafe character replaced by [`MARK`] and each tab by four spaces.
// Newlines, ordinary text in any script, emoji and wide characters stay as they are.
pub fn clean(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c == '\t' {
            out.push_str(TAB);
        } else if is_unsafe(c) {
            out.push(MARK);
        } else {
            out.push(c);
        }
    }
    out
}

/// `text` with each unsafe character replaced by [`MARK`], preserving tabs.
pub fn clean_keep_tabs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if is_unsafe(c) {
            out.push(MARK);
        } else {
            out.push(c);
        }
    }
    out
}
