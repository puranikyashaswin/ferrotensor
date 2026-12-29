//! The text that exact duplicates are hashed on and MinHash shingles are cut from: DataTrove
//! 0.11.0's `simplify_text`, with `TextNormConfig(norm_numbers=False)` for documents and only
//! the whitespace step for rows of a prompt and a response.
//!
//! For documents the steps run in DataTrove's order: Python's `str.lower`, punctuation to
//! spaces, whitespace stripped and collapsed, NFD with the nonspacing marks left out, and a
//! last strip. Numbers stay: with DataTrove's default every number is `0`, and "the sum of
//! 8+5" is a duplicate of "the sum of 2+2". Rows keep case, punctuation and accents too,
//! since `x < y` and `x > y`, or `TRUE` and `True`, are different answers. The Unicode data
//! comes from the Python that DataTrove runs on (`tables.rs`), so a character lowers, splits
//! and decomposes as it does there.

use super::tables::{
    CASED, CASE_IGNORABLE, DECOMPOSE, LOWER, NONSPACING, NON_STARTER, PUNCTUATION,
    SPACING_NON_STARTER, WHITESPACE,
};

/// Whether `c` lies in one of the sorted, inclusive ranges of `table`.
pub(super) fn in_ranges(table: &[(u32, u32)], c: char) -> bool {
    let code = c as u32;
    let i = table.partition_point(|&(first, _)| first <= code);
    i > 0 && code <= table[i - 1].1
}

/// Python's `str.isspace`.
pub(super) fn is_space(c: char) -> bool {
    in_ranges(WHITESPACE, c)
}

/// The one-character `str.lower` of `c`, or `c`.
fn lower_one(c: char) -> char {
    if c.is_ascii() {
        return c.to_ascii_lowercase();
    }
    let code = c as u32;
    let i = LOWER.partition_point(|&(first, ..)| first <= code);
    if i == 0 {
        return c;
    }
    let (first, last, delta, step) = LOWER[i - 1];
    if code > last || !(code - first).is_multiple_of(step) {
        return c;
    }
    code.checked_add_signed(delta)
        .and_then(char::from_u32)
        .unwrap_or(c)
}

/// Python's final-sigma rule: a cased letter before (case-ignorable ones skipped) and none after.
fn final_sigma(chars: &[char], i: usize) -> bool {
    let before = chars[..i]
        .iter()
        .rev()
        .find(|&&c| !in_ranges(CASE_IGNORABLE, c));
    if !before.is_some_and(|&c| in_ranges(CASED, c)) {
        return false;
    }
    let after = chars[i + 1..]
        .iter()
        .find(|&&c| !in_ranges(CASE_IGNORABLE, c));
    !after.is_some_and(|&c| in_ranges(CASED, c))
}

fn lower(chars: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(chars.len());
    for (i, &c) in chars.iter().enumerate() {
        match c {
            '\u{130}' => out.extend(['i', '\u{307}']),
            '\u{3a3}' => out.push(if final_sigma(chars, i) {
                '\u{3c2}'
            } else {
                '\u{3c3}'
            }),
            _ => out.push(lower_one(c)),
        }
    }
    out
}

/// `\s+` to one space with the ends stripped, punctuation first made a space when `punctuation`.
fn collapse_space(chars: &[char], punctuation: bool) -> Vec<char> {
    let mut out = Vec::with_capacity(chars.len());
    let mut pending_space = false;
    for &c in chars {
        let c = if punctuation && in_ranges(PUNCTUATION, c) {
            ' '
        } else {
            c
        };
        if is_space(c) {
            pending_space = !out.is_empty();
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(c);
        }
    }
    out
}

/// The canonical combining class of a non-starter that is not a nonspacing mark.
fn spacing_class(c: char) -> Option<u8> {
    let code = c as u32;
    SPACING_NON_STARTER
        .binary_search_by_key(&code, |&(k, _)| k)
        .ok()
        .map(|i| SPACING_NON_STARTER[i].1)
}

/// Canonical ordering of what stays of one run of non-starters.
fn flush(run: &mut Vec<(u8, char)>, out: &mut String) {
    run.sort_by_key(|&(class, _)| class);
    out.extend(run.drain(..).map(|(_, c)| c));
}

fn place(c: char, run: &mut Vec<(u8, char)>, out: &mut String) {
    if in_ranges(NONSPACING, c) {
        // A mark of class 0 ends the run that canonical ordering sorts.
        if !in_ranges(NON_STARTER, c) {
            flush(run, out);
        }
    } else if let Some(class) = spacing_class(c) {
        run.push((class, c));
    } else {
        flush(run, out);
        out.push(c);
    }
}

/// The value in `DECOMPOSE` where a left-out mark of class 0 ends a run.
const RUN_BREAK: u32 = 0x11_0000;

/// NFD with the general category Mn left out.
fn decompose_without_marks(chars: &[char]) -> String {
    const HANGUL: u32 = 0xAC00;
    let mut out = String::with_capacity(chars.len());
    let mut run = Vec::new();
    for &c in chars {
        if c.is_ascii() {
            flush(&mut run, &mut out);
            out.push(c);
            continue;
        }
        let code = c as u32;
        if let Some(s) = code.checked_sub(HANGUL).filter(|&s| s < 11_172) {
            flush(&mut run, &mut out);
            let jamo = [0x1100 + s / 588, 0x1161 + (s % 588) / 28, 0x11A7 + s % 28];
            let count = if s % 28 == 0 { 2 } else { 3 };
            out.extend(jamo[..count].iter().filter_map(|&j| char::from_u32(j)));
            continue;
        }
        match DECOMPOSE.binary_search_by_key(&code, |&(k, _)| k) {
            // The table keeps no mark, but a run break where a mark of class 0 was; the
            // generator checks that this orders as the whole decomposition does.
            Ok(i) => {
                let packed = DECOMPOSE[i].1;
                for shift in [0, 21, 42] {
                    let part = ((packed >> shift) & 0x1F_FFFF) as u32;
                    if part == RUN_BREAK {
                        flush(&mut run, &mut out);
                    } else if let Some(d) = char::from_u32(part).filter(|_| part != 0) {
                        place(d, &mut run, &mut out);
                    }
                }
            }
            Err(_) => place(c, &mut run, &mut out),
        }
    }
    flush(&mut run, &mut out);
    out
}

/// Which of DataTrove's normalisation steps run.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Norm {
    /// Whitespace only: `TextNormConfig(lowercase=False, remove_punctuation=False,
    /// norm_unicode_diacritics=False, norm_numbers=False)`.
    Rows,
    /// `TextNormConfig(norm_numbers=False)`.
    Documents,
}

/// DataTrove 0.11.0's `simplify_text(text, config)` with the config of `norm`.
pub(crate) fn simplify(text: &str, norm: Norm) -> String {
    let chars: Vec<char> = text.chars().collect();
    match norm {
        Norm::Rows => collapse_space(&chars, false).into_iter().collect(),
        Norm::Documents => {
            let out = decompose_without_marks(&collapse_space(&lower(&chars), true));
            out.trim_matches(is_space).to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{simplify, Norm};

    #[test]
    fn follows_datatrove_on_its_steps() {
        // Each expected value is DataTrove 0.11.0's simplify_text on Python 3.14.11 with
        // TextNormConfig(norm_numbers=False), and for rows also lowercase,
        // remove_punctuation and norm_unicode_diacritics False.
        let cases = [
            ("  Hello,   WORLD!\n", "hello world", "Hello, WORLD!"),
            (
                "Sum of 8+5 is 1,234.5",
                "sum of 8 5 is 1 234 5",
                "Sum of 8+5 is 1,234.5",
            ),
            ("Ünïcödé café", "unicode cafe", "Ünïcödé café"),
            ("ΟΔΟΣ Σ", "οδος σ", "ΟΔΟΣ Σ"),
            ("İstanbul", "istanbul", "İstanbul"),
            ("a \u{301} b", "a  b", "a \u{301} b"),
            (
                "tab\there\u{3000}and\u{1c}fs",
                "tab here and fs",
                "tab here and fs",
            ),
            ("‘quoted’ x<y", "‘quoted x y", "‘quoted’ x<y"),
        ];
        for (text, document, row) in cases {
            assert_eq!(simplify(text, Norm::Documents), document, "{text:?}");
            assert_eq!(simplify(text, Norm::Rows), row, "{text:?}");
        }
        assert_eq!(
            simplify("한국어", Norm::Documents),
            "\u{1112}\u{1161}\u{11ab}\u{1100}\u{116e}\u{11a8}\u{110b}\u{1165}"
        );
    }
}
