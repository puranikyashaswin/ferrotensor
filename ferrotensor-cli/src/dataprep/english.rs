//! English word splitting as DataTrove 0.11.0 does it for MinHash: spaCy 3.8.21's blank English
//! tokenizer (`spacy.blank("en")`), then DataTrove's `strip_strings`.
//!
//! The steps are spaCy's: text is cut at whitespace, each piece loses prefixes and suffixes
//! until none is left or the rest is a special case, the middle is kept whole when it is a URL
//! and else cut at infixes, and at the end special cases that the affixes had split are put
//! together again. The rules themselves are spaCy's data (`english_tables.rs`).

use super::english_tables::{
    ALPHA, ALPHA_LOWER, ALPHA_UPPER, BEFORE_DOT, CURRENCY, DIGIT, HYPHENS, ICONS, LOWER_OR_QUOTE,
    MATCHED_CASES, PREFIXES, SPECIAL_CASES, SUFFIX_LITERALS, UNITS, UPPER_OR_QUOTE, WORD,
};
use super::normalize::{in_ranges, is_space};
use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// One prefix rule.
#[derive(Copy, Clone, Debug)]
pub(crate) enum Affix {
    /// This string.
    Lit(&'static str),
    /// Two dots or more.
    Dots,
    /// `+` not before an ASCII digit.
    PlusNotDigit,
    /// One of spaCy's other symbols.
    Icon,
}

/// spaCy's English rules, ready to look up.
pub(crate) struct English {
    special: HashMap<&'static str, &'static [&'static str]>,
    /// The special cases that affixes split, by their first token.
    matched: HashMap<&'static str, Vec<&'static [&'static str]>>,
    suffix_literals: HashSet<&'static str>,
    currency: HashSet<&'static str>,
    units: HashSet<&'static str>,
    /// The most characters a suffix other than dots has.
    longest_suffix: usize,
    /// The longest byte length of any entry in `SPECIAL_CASES`.
    max_special_len: usize,
}

fn first_char(s: &str) -> Option<char> {
    s.chars().next()
}

fn last_char(s: &str) -> Option<char> {
    s.chars().next_back()
}

fn is_ascii_digit(c: Option<char>) -> bool {
    c.is_some_and(|c| c.is_ascii_digit())
}

fn class(table: &[(u32, u32)], c: Option<char>) -> bool {
    c.is_some_and(|c| in_ranges(table, c))
}

/// The length of the run of `.` at the start of `s`, when it is two or more.
fn leading_dots(s: &str) -> Option<usize> {
    let n = s.bytes().take_while(|&b| b == b'.').count();
    (n >= 2).then_some(n)
}

impl English {
    /// The rules of the tables.
    pub(crate) fn new() -> Self {
        let special: HashMap<_, _> = SPECIAL_CASES.iter().copied().collect();
        let mut matched: HashMap<&'static str, Vec<&'static [&'static str]>> = HashMap::new();
        for &(_, parts) in MATCHED_CASES {
            if let Some(first) = parts.first() {
                matched.entry(*first).or_default().push(parts);
            }
        }
        let longest_suffix = SUFFIX_LITERALS
            .iter()
            .chain(CURRENCY)
            .chain(UNITS)
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0);
        let max_special_len = SPECIAL_CASES
            .iter()
            .map(|(k, _)| k.len())
            .max()
            .unwrap_or(0);
        Self {
            special,
            matched,
            suffix_literals: SUFFIX_LITERALS.iter().copied().collect(),
            currency: CURRENCY.iter().copied().collect(),
            units: UNITS.iter().copied().collect(),
            longest_suffix,
            max_special_len,
        }
    }

    /// The words of `text`, as `WordTokenizer.word_tokenize` returns them for English.
    pub(crate) fn words<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut tokens = Vec::new();
        self.tokenize_affixes(text, &mut tokens);
        self.apply_matched_cases(text, &mut tokens);
        tokens
            .into_iter()
            .map(|r| text[r].trim_matches(is_space))
            .filter(|w| !w.is_empty())
            .collect()
    }

    fn is_special(&self, s: &str) -> bool {
        s.len() <= self.max_special_len && self.special.contains_key(s)
    }

    /// Pushes the tokens of the special case `range` of `text`, if it is one.
    fn push_special(&self, text: &str, range: Range<usize>, out: &mut Vec<Range<usize>>) -> bool {
        let s = &text[range.clone()];
        if s.len() > self.max_special_len {
            return false;
        }
        let Some(parts) = self.special.get(s) else {
            return false;
        };
        let mut at = range.start;
        for part in *parts {
            out.push(at..at + part.len());
            at += part.len();
        }
        true
    }

    /// `Tokenizer._tokenize_affixes`: pieces between whitespace, a single space dropped.
    fn tokenize_affixes(&self, text: &str, out: &mut Vec<Range<usize>>) {
        let Some(first) = first_char(text) else {
            return;
        };
        let mut in_ws = is_space(first);
        let mut start = 0;
        for (i, c) in text.char_indices() {
            if is_space(c) != in_ws {
                if start < i {
                    self.piece(text, start..i, out);
                }
                start = if c == ' ' { i + 1 } else { i };
                in_ws = !in_ws;
            }
        }
        if start < text.len() {
            self.piece(text, start..text.len(), out);
        }
    }

    fn piece(&self, text: &str, range: Range<usize>, out: &mut Vec<Range<usize>>) {
        if self.push_special(text, range.clone(), out) {
            return;
        }
        let mut prefixes = Vec::new();
        let mut suffixes = Vec::new();
        let middle = self.split_affixes(text, range, &mut prefixes, &mut suffixes);
        out.extend(prefixes);
        if !middle.is_empty() && !self.push_special(text, middle.clone(), out) {
            let s = &text[middle.clone()];
            if url_match(s) {
                out.push(middle);
            } else {
                self.push_infixed(middle.start, s, out);
            }
        }
        out.extend(suffixes.into_iter().rev());
    }

    /// `Tokenizer._split_affixes`: the middle that is left.
    fn split_affixes(
        &self,
        text: &str,
        range: Range<usize>,
        prefixes: &mut Vec<Range<usize>>,
        suffixes: &mut Vec<Range<usize>>,
    ) -> Range<usize> {
        let (mut a, mut b) = (range.start, range.end);
        let mut last_size = 0;
        while a < b && b - a != last_size {
            if self.is_special(&text[a..b]) {
                break;
            }
            last_size = b - a;
            let pre = self.find_prefix(&text[a..b]);
            if pre != 0 && a + pre < b && self.is_special(&text[a + pre..b]) {
                prefixes.push(a..a + pre);
                a += pre;
                break;
            }
            let suf = self.find_suffix(&text[a + pre..b]);
            if suf != 0 && a < b - suf && self.is_special(&text[a..b - suf]) {
                suffixes.push(b - suf..b);
                b -= suf;
                break;
            }
            if pre != 0 && suf != 0 && pre + suf <= b - a {
                prefixes.push(a..a + pre);
                suffixes.push(b - suf..b);
                a += pre;
                b -= suf;
            } else if pre != 0 {
                prefixes.push(a..a + pre);
                a += pre;
            } else if suf != 0 {
                suffixes.push(b - suf..b);
                b -= suf;
            }
        }
        a..b
    }

    /// The bytes of the first prefix rule that fits at the start of `s`, or 0.
    fn find_prefix(&self, s: &str) -> usize {
        for rule in PREFIXES {
            let len = match *rule {
                Affix::Lit(lit) => s.starts_with(lit).then_some(lit.len()),
                Affix::Dots => leading_dots(s),
                Affix::PlusNotDigit => {
                    (s.starts_with('+') && !is_ascii_digit(first_char(&s[1..]))).then_some(1)
                }
                Affix::Icon => first_char(s)
                    .filter(|&c| in_ranges(ICONS, c))
                    .map(char::len_utf8),
            };
            if let Some(len) = len {
                return len;
            }
        }
        0
    }

    /// Whether a suffix rule matches all of `s[i..]`, looking back only within `s`.
    fn suffix_at(&self, s: &str, i: usize) -> bool {
        let (before, rest) = s.split_at(i);
        let back = last_char(before);
        if self.suffix_literals.contains(rest) {
            return true;
        }
        let mut chars = rest.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            if in_ranges(ICONS, c) {
                return true;
            }
        }
        match rest {
            "+" if is_ascii_digit(back) => true,
            "." => {
                let mut prior = before.chars().rev();
                let (one, two) = (prior.next(), prior.next());
                (one.is_some_and(|c| "FfCcKk".contains(c)) && two == Some('°'))
                    || class(BEFORE_DOT, one)
                    || (class(ALPHA_UPPER, one) && class(ALPHA_UPPER, two))
            }
            _ => {
                (self.currency.contains(rest) || self.units.contains(rest)) && is_ascii_digit(back)
            }
        }
    }

    /// The bytes of the suffix that a regex search finds: the one that starts first.
    fn find_suffix(&self, s: &str) -> usize {
        let trailing_dots = s.bytes().rev().take_while(|&b| b == b'.').count();
        let dots_at = (trailing_dots >= 2).then(|| s.len() - trailing_dots);
        let window_start = if self.longest_suffix == 0 {
            s.len()
        } else {
            s.char_indices()
                .rev()
                .nth(self.longest_suffix - 1)
                .map_or(0, |(i, _)| i)
        };
        let other = s[window_start..]
            .char_indices()
            .map(|(off, _)| window_start + off)
            .find(|&i| self.suffix_at(s, i));
        let start = match (dots_at, other) {
            (Some(d), Some(o)) => Some(d.min(o)),
            (d, o) => d.or(o),
        };
        start.map_or(0, |i| s.len() - i)
    }

    /// The end of the infix rule that matches first at `j`, if any.
    fn infix_at(&self, s: &str, j: usize) -> Option<usize> {
        let rest = &s[j..];
        let c = first_char(rest)?;
        let back = last_char(&s[..j]);
        let next = first_char(&rest[c.len_utf8()..]);
        if let Some(n) = leading_dots(rest) {
            return Some(j + n);
        }
        if c == '…' || in_ranges(ICONS, c) {
            return Some(j + c.len_utf8());
        }
        let one = Some(j + c.len_utf8());
        if is_ascii_digit(back) && "+-*^".contains(c) && (is_ascii_digit(next) || next == Some('-'))
        {
            return one;
        }
        if c == '.' && class(LOWER_OR_QUOTE, back) && class(UPPER_OR_QUOTE, next) {
            return one;
        }
        if c == ',' && class(ALPHA, back) && class(ALPHA, next) {
            return one;
        }
        let alpha_or_digit = class(ALPHA, back) || is_ascii_digit(back);
        if alpha_or_digit {
            for hyphen in HYPHENS {
                if rest.starts_with(hyphen) && class(ALPHA, first_char(&rest[hyphen.len()..])) {
                    return Some(j + hyphen.len());
                }
            }
            if ":<>=/".contains(c) && class(ALPHA, next) {
                return one;
            }
        }
        None
    }

    /// `Tokenizer._attach_tokens` for a middle that is no special case and no URL.
    fn push_infixed(&self, base: usize, s: &str, out: &mut Vec<Range<usize>>) {
        let mut start = 0;
        let mut j = 0;
        while j < s.len() {
            let Some(end) = self.infix_at(s, j) else {
                j += first_char(&s[j..]).map_or(1, char::len_utf8);
                continue;
            };
            // spaCy skips an infix at the very start and keeps it in the next token.
            if j != 0 {
                if j != start {
                    out.push(base + start..base + j);
                }
                out.push(base + j..base + end);
                start = end;
            }
            j = end;
        }
        if start < s.len() {
            out.push(base + start..base + s.len());
        }
    }

    /// `Tokenizer._apply_special_cases`: special cases that the affixes split are joined again
    /// where the tokens, with what lies between them, spell the case.
    fn apply_matched_cases(&self, text: &str, tokens: &mut Vec<Range<usize>>) {
        let mut spans = Vec::new();
        for (t, token) in tokens.iter().enumerate() {
            let Some(patterns) = self.matched.get(&text[token.clone()]) else {
                continue;
            };
            for parts in patterns {
                let n = parts.len();
                let fits = tokens.len() >= t + n
                    && parts
                        .iter()
                        .zip(&tokens[t..t + n])
                        .all(|(p, r)| text[r.clone()] == **p);
                if fits {
                    spans.push(t..t + n);
                }
            }
        }
        if spans.is_empty() {
            return;
        }
        // Longest first, then the first to start; a span whose ends were taken is left out,
        // and every span marks its tokens as taken.
        spans.sort_by(|a, b| b.len().cmp(&a.len()).then(a.start.cmp(&b.start)));
        let mut taken = HashSet::new();
        let mut kept = Vec::new();
        for span in spans {
            if !taken.contains(&span.start) && !taken.contains(&(span.end - 1)) {
                kept.push(span.clone());
            }
            taken.extend(span);
        }
        kept.sort_by_key(|s| s.start);
        let mut out = Vec::with_capacity(tokens.len());
        let mut t = 0;
        for span in kept {
            out.extend(tokens[t..span.start].iter().cloned());
            let chars = tokens[span.start].start..tokens[span.end - 1].end;
            if !self.push_special(text, chars, &mut out) {
                out.extend(tokens[span.clone()].iter().cloned());
            }
            t = span.end;
        }
        out.extend(tokens[t..].iter().cloned());
        *tokens = out;
    }
}

fn is_host_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || ('\u{a1}'..='\u{ffff}').contains(&c)
}

fn is_digit(c: char) -> bool {
    in_ranges(DIGIT, c)
}

/// The ends of `(?:\.\d{1,3}){n}` from `i`, as positions in `s`.
fn dotted(s: &[char], i: usize, n: usize) -> bool {
    let mut at = i;
    for k in 0..n {
        if s.get(at) != Some(&'.') {
            return false;
        }
        let run = s[at + 1..].iter().take_while(|&&c| is_digit(c)).count();
        if run == 0 || (k + 1 < n && run > 3) {
            return false;
        }
        at += 1 + run.min(3);
    }
    true
}

fn starts(s: &[char], i: usize, lit: &str) -> bool {
    let lit: Vec<char> = lit.chars().collect();
    s.len() >= i + lit.len() && s[i..i + lit.len()] == lit[..]
}

/// The ends of one octet alternative of the URL pattern from `i`.
fn octet(s: &[char], i: usize, first: bool, last: bool) -> Vec<usize> {
    let d = |k: usize| s.get(i + k).is_some_and(|&c| is_digit(c));
    let a = |k: usize, set: &str| s.get(i + k).is_some_and(|&c| set.contains(c));
    let mut ends = Vec::new();
    if first || last {
        // [1-9]\d? | 1\d\d | 2[01]\d | 22[0-3]   (last: 2[0-4]\d | 25[0-4])
        if a(0, "123456789") {
            ends.push(i + 1);
            if d(1) {
                ends.push(i + 2);
            }
        }
        if a(0, "1") && d(1) && d(2) {
            ends.push(i + 3);
        }
        if first {
            if a(0, "2") && a(1, "01") && d(2) {
                ends.push(i + 3);
            }
            if a(0, "2") && a(1, "2") && a(2, "0123") {
                ends.push(i + 3);
            }
        } else {
            if a(0, "2") && a(1, "01234") && d(2) {
                ends.push(i + 3);
            }
            if a(0, "2") && a(1, "5") && a(2, "01234") {
                ends.push(i + 3);
            }
        }
    } else {
        // 1?\d{1,2} | 2[0-4]\d | 25[0-5]
        let one = usize::from(a(0, "1"));
        for skip in 0..=one {
            if d(skip) {
                ends.push(i + skip + 1);
                if d(skip + 1) {
                    ends.push(i + skip + 2);
                }
            }
        }
        if a(0, "2") && a(1, "01234") && d(2) {
            ends.push(i + 3);
        }
        if a(0, "2") && a(1, "5") && a(2, "012345") {
            ends.push(i + 3);
        }
    }
    ends
}

/// The ends of the IPv4 alternative from `i`, after its three exclusions.
fn ipv4(s: &[char], i: usize) -> Vec<usize> {
    let excluded = ((starts(s, i, "10") && dotted(s, i + 2, 3))
        || (starts(s, i, "127") && dotted(s, i + 3, 3)))
        || ((starts(s, i, "169.254") || starts(s, i, "192.168")) && dotted(s, i + 7, 2))
        || (starts(s, i, "172.") && {
            let two = |set: &str| s.get(i + 5).is_some_and(|&c| set.contains(c));
            let ok = (s.get(i + 4) == Some(&'1') && two("6789"))
                || (s.get(i + 4) == Some(&'2') && s.get(i + 5).is_some_and(|&c| is_digit(c)))
                || (s.get(i + 4) == Some(&'3') && two("01"));
            ok && dotted(s, i + 6, 2)
        });
    if excluded {
        return Vec::new();
    }
    let mut ends = octet(s, i, true, false);
    for k in 0..3 {
        let mut next = Vec::new();
        for e in ends {
            if s.get(e) == Some(&'.') {
                next.extend(octet(s, e + 1, false, k == 2));
            }
        }
        ends = next;
    }
    ends
}

/// The ends of `(?:(?:X Y{0,62})? X \.)+ [ALPHA_LOWER]{2,63}` from `i`.
fn domain(s: &[char], i: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut at = i;
    loop {
        let len = s[at..].iter().take_while(|&&c| c != '.').count();
        let label = &s[at..at + len];
        let valid = (1..=64).contains(&len)
            && label.first().is_some_and(|&c| is_host_char(c))
            && label.last().is_some_and(|&c| is_host_char(c))
            && label
                .iter()
                .all(|&c| is_host_char(c) || c == '_' || c == '-');
        if !valid || s.get(at + len) != Some(&'.') {
            return ends;
        }
        at += len + 1;
        let tld = s[at..]
            .iter()
            .take_while(|&&c| in_ranges(ALPHA_LOWER, c))
            .count()
            .min(63);
        ends.extend((2..=tld).map(|n| at + n));
    }
}

/// Whether `(?::\d{2,5})?(?:[/?#]\S*)?$` matches from `e` (the text has no whitespace).
fn port_and_path(s: &[char], e: usize) -> bool {
    let tail = |at: usize| at == s.len() || s.get(at).is_some_and(|c| "/?#".contains(*c));
    if tail(e) {
        return true;
    }
    if s.get(e) != Some(&':') {
        return false;
    }
    let run = s[e + 1..].iter().take_while(|&&c| is_digit(c)).count();
    (2..=run.min(5)).any(|n| tail(e + 1 + n))
}

/// spaCy's `URL_MATCH` on a piece without whitespace.
pub(crate) fn url_match(text: &str) -> bool {
    // Every form of the pattern holds a dot.
    if !text.contains('.') {
        return false;
    }
    let s: Vec<char> = text.chars().collect();
    let mut schemes = vec![0];
    let scheme_len = s
        .iter()
        .take_while(|&&c| in_ranges(WORD, c) || "+-.".contains(c))
        .count();
    if scheme_len >= 2 && starts(&s, scheme_len, "://") {
        schemes.push(scheme_len + 3);
    }
    for start in schemes {
        let mut hosts = vec![start];
        hosts.extend((start + 1..s.len()).filter(|&k| s[k] == '@').map(|k| k + 1));
        for host in hosts {
            let mut ends = ipv4(&s, host);
            ends.extend(domain(&s, host));
            if ends.into_iter().any(|e| port_and_path(&s, e)) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::{url_match, English};

    #[test]
    fn splits_as_spacy_does() {
        // Each expected list is spaCy 3.8.21's spacy.blank("en") with DataTrove's strip_strings.
        let english = English::new();
        let cases: &[(&str, &[&str])] = &[
            (
                "Don't stop, it's 5km away!",
                &["Do", "n't", "stop", ",", "it", "'s", "5", "km", "away", "!"],
            ),
            (
                "e.g. (U.S.) dyn-o-mite 3+4",
                &[
                    "e.g.", "(", "U.S.", ")", "dyn", "-", "o", "-", "mite", "3", "+", "4",
                ],
            ),
            (
                "visit https://example.com/a?b=1, now",
                &["visit", "https://example.com/a?b=1", ",", "now"],
            ),
            ("a  b\tc", &["a", "b", "c"]),
        ];
        for (text, words) in cases {
            assert_eq!(english.words(text), *words, "{text:?}");
        }
        assert!(url_match("www.example.com"));
        assert!(!url_match("lower.Upper"));
    }

    #[test]
    fn long_runs_of_punctuation_stay_linear() {
        let english = English::new();
        let bangs = "!".repeat(100_000);
        let words = english.words(&bangs);
        assert_eq!(words.len(), 100_000);
        assert!(words.iter().all(|&w| w == "!"));

        let brackets = "\"('".repeat(40_000);
        let bwords = english.words(&brackets);
        assert_eq!(bwords.len(), 120_000);

        let dots = ".".repeat(100_000);
        assert_eq!(english.words(&dots), [dots.as_str()]);
    }

    #[test]
    #[ignore = "needs FERROTENSOR_WORDS_FIXTURE, a file of scripts/data_vs_datatrove.py words"]
    fn splits_as_spacy_does_on_a_corpus() {
        let Some(path) = std::env::var_os("FERROTENSOR_WORDS_FIXTURE") else {
            assert!(
                std::env::var("FERROTENSOR_REQUIRE_FIXTURES")
                    .ok()
                    .as_deref()
                    != Some("1"),
                "FERROTENSOR_WORDS_FIXTURE is required when FERROTENSOR_REQUIRE_FIXTURES=1"
            );
            eprintln!("skipped: FERROTENSOR_WORDS_FIXTURE is not set");
            return;
        };
        let english = English::new();
        let text = std::fs::read_to_string(&path).expect("read the fixture");
        let mut lines = 0;
        let mut differ = Vec::new();
        for line in text.lines() {
            let row: serde_json::Value = serde_json::from_str(line).expect("a JSON line");
            let words: Vec<&str> = row["words"]
                .as_array()
                .expect("words")
                .iter()
                .map(|w| w.as_str().expect("a word"))
                .collect();
            let text = row["text"].as_str().expect("text");
            lines += 1;
            let ours = english.words(text);
            if ours != words {
                let at = ours
                    .iter()
                    .zip(&words)
                    .position(|(a, b)| a != b)
                    .unwrap_or(ours.len().min(words.len()));
                let from = at.saturating_sub(3);
                differ.push(format!(
                    "line {lines}: ours {:?} spaCy {:?}",
                    &ours[from..(at + 3).min(ours.len())],
                    &words[from..(at + 3).min(words.len())]
                ));
            }
        }
        for d in differ.iter().take(40) {
            println!("{d}");
        }
        assert!(
            differ.is_empty(),
            "{} of {lines} texts split otherwise",
            differ.len()
        );
    }
}
