//! DataTrove 0.11.0's `simplify_text` with its default `TextNormConfig`: the text that exact
//! duplicates are hashed on and MinHash shingles are cut from.
//!
//! The steps run in DataTrove's order: Python's `str.lower`, numbers to `0`, punctuation to
//! spaces, whitespace stripped and collapsed, NFD with the nonspacing marks left out, and a last
//! strip. The Unicode data comes from the Python and `regex` that DataTrove runs on
//! (`tables.rs`), so a character lowers, splits and decomposes as it does there.

use super::tables::{
    CASED, CASE_IGNORABLE, DECIMAL, DECOMPOSE, LOWER, NONSPACING, NON_STARTER, PUNCTUATION,
    SPACING_NON_STARTER, WHITESPACE,
};

fn in_ranges(table: &[(u32, u32)], c: char) -> bool {
    let code = c as u32;
    let i = table.partition_point(|&(first, _)| first <= code);
    i > 0 && code <= table[i - 1].1
}

fn is_space(c: char) -> bool {
    in_ranges(WHITESPACE, c)
}

fn is_decimal(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        in_ranges(DECIMAL, c)
    }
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

/// `\p{Nd}+([.,،٫⎖⎗⎘]\p{Nd}+)?` to `0`.
fn numbers(chars: &[char]) -> Vec<char> {
    const SEPARATORS: [char; 7] = [
        '.', ',', '\u{60c}', '\u{66b}', '\u{2396}', '\u{2397}', '\u{2398}',
    ];
    let digits_from = |mut j: usize| {
        while j < chars.len() && is_decimal(chars[j]) {
            j += 1;
        }
        j
    };
    let mut out = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        if !is_decimal(chars[i]) {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        let mut j = digits_from(i);
        if j + 1 < chars.len() && SEPARATORS.contains(&chars[j]) && is_decimal(chars[j + 1]) {
            j = digits_from(j + 1);
        }
        out.push('0');
        i = j;
    }
    out
}

/// Punctuation to spaces, then `\s+` to one space with the ends stripped.
fn punctuation_and_space(chars: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(chars.len());
    let mut pending_space = false;
    for &c in chars {
        let c = if in_ranges(PUNCTUATION, c) { ' ' } else { c };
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

/// `simplify_text(text)` of DataTrove 0.11.0 with the default `TextNormConfig`.
pub(crate) fn simplify(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let chars = punctuation_and_space(&numbers(&lower(&chars)));
    let out = decompose_without_marks(&chars);
    out.trim_matches(is_space).to_string()
}

#[cfg(test)]
mod tests {
    use super::simplify;

    #[test]
    fn follows_datatrove_on_its_steps() {
        // Each expected value is DataTrove 0.11.0's simplify_text on Python 3.14.11.
        assert_eq!(simplify("  Hello,   WORLD!\n"), "hello world");
        assert_eq!(simplify("Price: 1,234.50 or 3.14.15"), "price 0 0 or 0 0");
        assert_eq!(simplify("Ünïcödé café"), "unicode cafe");
        assert_eq!(simplify("ΟΔΟΣ Σ"), "οδος σ");
        assert_eq!(simplify("İstanbul"), "istanbul");
        assert_eq!(
            simplify("한국어"),
            "\u{1112}\u{1161}\u{11ab}\u{1100}\u{116e}\u{11a8}\u{110b}\u{1165}"
        );
        assert_eq!(simplify("a \u{301} b"), "a  b");
        assert_eq!(simplify("\u{663}\u{664}\u{66b}\u{665} x"), "0 x");
        assert_eq!(simplify("tab\there\u{3000}and\u{1c}fs"), "tab here and fs");
        assert_eq!(simplify("‘quoted’"), "‘quoted");
    }
}
