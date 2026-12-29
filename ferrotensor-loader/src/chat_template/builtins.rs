//! The filters, tests, functions and methods a template can use: those of
//! Jinja2, of Hugging Face's chat templates and of Python's strings, lists and
//! dicts that chat templates call. An unknown one is an error, so that no prompt
//! is silently wrong.

use super::eval::{
    alloc_work, binary, compare, fail, lookup_dict, order, scan_work, upsert_dict, Given, Machine,
    Result, MAX_COLLECTION, MAX_OUTPUT, STEP,
};
use super::parse::{Binary, Compare};
use super::value::{JsonStyle, Pairs, Value};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::Arc;

/// The most numbers `range` gives, as in Jinja2's sandbox.
const MAX_RANGE: i64 = 100_000;

fn text(value: Value, what: &str) -> Result<Arc<str>> {
    match &value {
        Value::Str(s) => Ok(s.clone()),
        other => fail(format!("{what} takes a string, not {}", other.kind())),
    }
}

/// The whole number of an argument, or `default` when it is missing or none.
fn whole(value: Option<Value>, default: i64, what: &str) -> Result<i64> {
    match value {
        None | Some(Value::None) => Ok(default),
        Some(value) => match value.integer() {
            Some(n) => Ok(n),
            None => fail(format!("{what} takes a number, not {}", value.kind())),
        },
    }
}

fn is_true(value: Option<Value>) -> bool {
    value.is_some_and(|value| value.truthy())
}

fn count(n: usize) -> Value {
    Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
}

// ---------------------------------------------------------------------------
// Functions

/// The function of the environment called `name`.
pub(super) fn function(name: &str) -> Option<&'static str> {
    [
        "raise_exception",
        "strftime_now",
        "namespace",
        "range",
        "dict",
    ]
    .into_iter()
    .find(|f| *f == name)
}

pub(super) fn call(machine: &mut Machine<'_>, name: &str, args: Given) -> Result<Value> {
    machine.enter_op(&[], Some(&args))?;
    let out = call_inner(machine, name, args)?;
    machine.leave_op(&out)?;
    if name == "range" {
        machine.set_clean_height(&out, 1);
    }
    Ok(out)
}

fn call_inner(machine: &mut Machine<'_>, name: &str, args: Given) -> Result<Value> {
    match name {
        "raise_exception" => {
            let [message] = args.bind(name, ["message"])?;
            let text = message
                .unwrap_or_default()
                .display_bounded(8192, &mut machine.steps)
                .unwrap_or_else(|_| "exception message too long".into());
            fail(text)
        }
        "strftime_now" => {
            let [format] = args.bind(name, ["format"])?;
            let format = text(format.unwrap_or_default(), name)?;
            Ok(Value::str(strftime(machine, &format, machine.now())?))
        }
        "namespace" | "dict" => {
            let mut pairs = Pairs::new();
            let mut bytes = 0usize;
            for value in args.positional {
                match &value {
                    Value::Dict(given) => {
                        for (k, v) in given.iter() {
                            upsert_dict(machine, &mut pairs, &mut bytes, k.clone(), v.clone())?;
                        }
                    }
                    other => return fail(format!("{name} takes a mapping, not {}", other.kind())),
                }
            }
            for (key, value) in args.named {
                upsert_dict(machine, &mut pairs, &mut bytes, key, value)?;
            }
            let built = if name == "dict" {
                let d = Value::Dict(Arc::new(pairs));
                machine.track_value(&d)?;
                d
            } else {
                machine.new_namespace(pairs)?
            };
            machine.record_nesting(&built)?;
            Ok(built)
        }
        "range" => {
            let [a, b, step] = args.bind(name, ["start", "stop", "step"])?;
            let (start, stop) = match b {
                Some(b) => (whole(a, 0, name)?, whole(Some(b), 0, name)?),
                None => (0, whole(a, 0, name)?),
            };
            let step = whole(step, 1, name)?;
            if step == 0 {
                return fail("the step of a range cannot be zero");
            }
            let mut out = Vec::new();
            let mut at = start;
            while (step > 0 && at < stop) || (step < 0 && at > stop) {
                if count(out.len()).integer() >= Some(MAX_RANGE) {
                    return fail("the range is too long");
                }
                out.push(Value::Int(at));
                at = at.saturating_add(step);
            }
            Ok(Value::list(out))
        }
        other => fail(format!("the function {other} is not supported")),
    }
}

/// The date of `seconds` since 1970 in UTC, as `strftime` writes `format`.
fn strftime(machine: &mut Machine<'_>, format: &str, seconds: u64) -> Result<String> {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
    ];
    let days = seconds / 86_400;
    let weekday = DAYS[(days % 7) as usize];
    let (hour, minute, second) = (seconds / 3600 % 24, seconds / 60 % 60, seconds % 60);
    let leap = |year: u64| {
        year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400))
    };
    let (mut year, mut left) = (1970, days);
    while left >= 365 + u64::from(leap(year)) {
        left -= 365 + u64::from(leap(year));
        year += 1;
    }
    let day_of_year = left + 1;
    let lengths = [
        31,
        28 + u64::from(leap(year)),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    let mut month = 0;
    while left >= lengths[month] {
        left -= lengths[month];
        month += 1;
    }
    let (day, name) = (left + 1, MONTHS[month]);
    let month = month + 1;
    let twelve = (hour + 11) % 12 + 1;
    let mut out = String::new();
    let mut chars = format.chars();
    let push_piece = |machine: &mut Machine<'_>, out: &mut String, piece: &str| -> Result<()> {
        let next = out.len().saturating_add(piece.len());
        if next > MAX_OUTPUT {
            return fail("a text is too long");
        }
        if next > out.capacity() {
            machine.check_live_budget(next)?;
        }
        out.push_str(piece);
        Ok(())
    };
    while let Some(c) = chars.next() {
        machine.steps.charge(16)?;
        if c != '%' {
            let mut one = [0_u8; 4];
            push_piece(machine, &mut out, c.encode_utf8(&mut one))?;
            continue;
        }
        let mut code = chars.next().unwrap_or('%');
        // `%-d` is `%d` without the zero in front.
        let bare = code == '-';
        if bare {
            code = chars.next().unwrap_or('-');
        }
        let two = |n: u64| {
            if bare {
                n.to_string()
            } else {
                format!("{n:02}")
            }
        };
        let piece: Cow<'_, str> = match code {
            'Y' => Cow::Owned(year.to_string()),
            'y' => Cow::Owned(two(year % 100)),
            'm' => Cow::Owned(two(month as u64)),
            'd' => Cow::Owned(two(day)),
            'e' => Cow::Owned(format!("{day:2}")),
            'B' => Cow::Borrowed(name),
            'b' | 'h' => Cow::Borrowed(&name[..3]),
            'A' => Cow::Borrowed(weekday),
            'a' => Cow::Borrowed(&weekday[..3]),
            'H' => Cow::Owned(two(hour)),
            'I' => Cow::Owned(two(twelve)),
            'M' => Cow::Owned(two(minute)),
            'S' => Cow::Owned(two(second)),
            'p' => Cow::Borrowed(if hour < 12 { "AM" } else { "PM" }),
            'j' if bare => Cow::Owned(day_of_year.to_string()),
            'j' => Cow::Owned(format!("{day_of_year:03}")),
            'F' => Cow::Owned(format!("{year}-{month:02}-{day:02}")),
            'T' => Cow::Owned(format!("{hour:02}:{minute:02}:{second:02}")),
            'Z' => Cow::Borrowed("UTC"),
            'z' => Cow::Borrowed("+0000"),
            '%' => Cow::Borrowed("%"),
            other => return fail(format!("strftime_now does not know %{other}")),
        };
        push_piece(machine, &mut out, &piece)?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Methods

/// Whether Python's object for `value` has the method `name`, among those a chat
/// template calls.
pub(super) fn has_method(value: &Value, name: &str) -> bool {
    match value {
        Value::Str(_) => matches!(
            name,
            "strip"
                | "lstrip"
                | "rstrip"
                | "split"
                | "rsplit"
                | "splitlines"
                | "partition"
                | "rpartition"
                | "startswith"
                | "endswith"
                | "replace"
                | "upper"
                | "lower"
                | "title"
                | "capitalize"
                | "find"
                | "rfind"
                | "index"
                | "count"
                | "join"
                | "removeprefix"
                | "removesuffix"
                | "isdigit"
                | "isalpha"
                | "isalnum"
                | "isspace"
                | "isupper"
                | "islower"
        ),
        Value::Dict(_) => {
            matches!(name, "items" | "keys" | "values" | "get")
                || (name == "cycle" && value.get("revindex0").is_some())
        }
        Value::List(_) | Value::Tuple(_) => matches!(name, "index" | "count"),
        _ => false,
    }
}

pub(super) fn method(
    machine: &mut Machine<'_>,
    value: &Value,
    name: &str,
    args: Given,
) -> Result<Value> {
    machine.enter_op(&[value], Some(&args))?;
    let out = method_inner(machine, value, name, args)?;
    machine.leave_op(&out)?;
    if matches!(name, "split" | "rsplit" | "splitlines" | "keys") {
        machine.set_clean_height(&out, 1);
    }
    Ok(out)
}

fn method_inner(
    machine: &mut Machine<'_>,
    value: &Value,
    name: &str,
    args: Given,
) -> Result<Value> {
    match value {
        Value::Str(s) => string_method(machine, s, name, args),
        Value::Dict(pairs) => match name {
            "items" => {
                let [] = args.bind(name, [])?;
                items(machine, pairs)
            }
            "keys" => Ok(Value::list(machine.items_of(value)?)),
            "values" => Ok(Value::list(pairs.iter().map(|(_, v)| v.clone()).collect())),
            "get" => {
                let [key, default] = args.bind(name, ["key", "default"])?;
                let key = key.unwrap_or_default();
                let found = match key.as_str() {
                    Some(key) => lookup_dict(pairs, key, &mut machine.steps)?.cloned(),
                    None => None,
                };
                Ok(found.or(default).unwrap_or(Value::None))
            }
            // `loop.cycle(a, b)`
            _ => {
                let round = value
                    .get("index0")
                    .and_then(Value::integer)
                    .and_then(|i| usize::try_from(i).ok());
                match round {
                    Some(i) if !args.positional.is_empty() => {
                        Ok(args.positional[i % args.positional.len()].clone())
                    }
                    _ => fail("loop.cycle takes the values to go round"),
                }
            }
        },
        Value::List(list) | Value::Tuple(list) => {
            let [wanted] = args.bind(name, ["value"])?;
            let wanted = wanted.unwrap_or_default();
            if name == "count" {
                let mut found = 0_usize;
                for v in list.iter() {
                    if v.equals_checked(&wanted, &mut machine.steps)? {
                        found += 1;
                    }
                }
                return Ok(count(found));
            }
            for (i, v) in list.iter().enumerate() {
                if v.equals_checked(&wanted, &mut machine.steps)? {
                    return Ok(count(i));
                }
            }
            let shown = wanted
                .display_bounded(256, &mut machine.steps)
                .unwrap_or_else(|_| "a value".into());
            fail(format!("{shown} is not in the list"))
        }
        other => fail(format!("{} has no method {name}", other.kind())),
    }
}

fn items(machine: &mut Machine<'_>, pairs: &[(Arc<str>, Value)]) -> Result<Value> {
    machine.check_live_budget(pairs.len().saturating_mul(std::mem::size_of::<Value>() * 3))?;
    let built = Value::list(
        pairs
            .iter()
            .map(|(k, v)| Value::tuple(vec![Value::Str(k.clone()), v.clone()]))
            .collect(),
    );
    machine.track_value(&built)?;
    machine.record_nesting(&built)?;
    Ok(built)
}

/// `text` without the characters `chars` (whitespace by default) at the chosen ends.
fn strip(
    machine: &mut Machine<'_>,
    s: &str,
    chars: Option<Value>,
    (start, end): (bool, bool),
) -> Result<Value> {
    machine.steps.charge(scan_work(s.len()))?;
    let set = match chars {
        None | Some(Value::None) => None,
        Some(chars) => {
            let chars = text(chars, "strip")?;
            machine.steps.charge(scan_work(chars.len()))?;
            let mut ascii = [0_u64; 2];
            let mut extra: Option<HashSet<char>> = None;
            if chars.is_ascii() {
                for &b in chars.as_bytes() {
                    ascii[usize::from(b) >> 6] |= 1_u64 << (b & 63);
                }
            } else {
                for c in chars.chars() {
                    if c.is_ascii() {
                        ascii[(c as usize) >> 6] |= 1_u64 << ((c as usize) & 63);
                    } else {
                        extra.get_or_insert_with(HashSet::new).insert(c);
                    }
                }
            }
            Some((ascii, extra))
        }
    };
    let drop = |c: char| match &set {
        Some((ascii, extra)) => {
            if c.is_ascii() {
                (ascii[(c as usize) >> 6] & (1_u64 << ((c as usize) & 63))) != 0
            } else {
                extra.as_ref().is_some_and(|set| set.contains(&c))
            }
        }
        None => is_space(c),
    };
    let s = if start { s.trim_start_matches(drop) } else { s };
    let s = if end { s.trim_end_matches(drop) } else { s };
    machine.check_live_budget(s.len())?;
    Ok(Value::str(s))
}

/// Allocates a sequence of newly created string pieces while tracking both
/// large individual strings and aggregate small-string bytes against the live
/// memory budget.
fn tracked_string_seq(machine: &mut Machine<'_>, pieces: &[&str], tuple: bool) -> Result<Value> {
    const INDIVIDUAL_THRESHOLD: usize = 256;
    const ARC_OVERHEAD: usize = 16;
    let total_str_bytes: usize = pieces.iter().fold(0usize, |acc, p| {
        acc.saturating_add(p.len().saturating_add(ARC_OVERHEAD))
    });
    machine.check_live_budget(
        pieces
            .len()
            .saturating_mul(std::mem::size_of::<Value>())
            .saturating_add(total_str_bytes),
    )?;
    let mut out = Vec::with_capacity(pieces.len());
    let mut small_bytes = 0usize;
    for &piece in pieces {
        let v = Value::str(piece);
        if piece.len() >= INDIVIDUAL_THRESHOLD {
            machine.track_value(&v)?;
        } else {
            small_bytes = small_bytes.saturating_add(piece.len().saturating_add(ARC_OVERHEAD));
        }
        out.push(v);
    }
    let built = if tuple {
        Value::tuple(out)
    } else {
        Value::list(out)
    };
    machine.track_value(&built)?;
    machine.add_tracked_bytes(&built, small_bytes)?;
    Ok(built)
}

/// What Python's `str.isspace` takes for whitespace: Unicode's, and the four
/// separators of ASCII.
fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// The pieces of `s` around `separator`, or its words when that is none; at most
/// `most` cuts are made, from the end when `last`.
fn split(
    machine: &mut Machine<'_>,
    s: &str,
    separator: Option<Value>,
    most: i64,
    last: bool,
) -> Result<Value> {
    machine.steps.charge(scan_work(s.len()))?;
    let most = usize::try_from(most).unwrap_or(usize::MAX);
    let pieces: Vec<&str> = match separator {
        None | Some(Value::None) => {
            let mut words = Vec::new();
            let mut rest = if last {
                s.trim_end_matches(is_space)
            } else {
                s.trim_start_matches(is_space)
            };
            while !rest.is_empty() && words.len() < most {
                let cut = if last {
                    rest.rfind(is_space)
                        .map(|i| (&rest[..i], rest[i..].trim_start_matches(is_space)))
                        .map(|(before, word)| (word, before.trim_end_matches(is_space)))
                } else {
                    rest.find(is_space)
                        .map(|i| (&rest[..i], rest[i..].trim_start_matches(is_space)))
                };
                let (word, others) = cut.unwrap_or((rest, ""));
                if words.len() >= MAX_COLLECTION {
                    return fail("a list is too long");
                }
                words.push(word);
                rest = others;
            }
            if !rest.is_empty() {
                if words.len() >= MAX_COLLECTION {
                    return fail("a list is too long");
                }
                words.push(rest);
            }
            if last {
                words.reverse();
            }
            words
        }
        Some(separator) => {
            let separator = text(separator, "split")?;
            if separator.is_empty() {
                return fail("split takes no empty separator");
            }
            machine.steps.charge(scan_work(separator.len()))?;
            if separator.len() > s.len() {
                vec![s]
            } else {
                let parts = most.saturating_add(1);
                let limit = MAX_COLLECTION + 1;
                if last {
                    let mut pieces: Vec<&str> = s.rsplitn(parts, &*separator).take(limit).collect();
                    if pieces.len() > MAX_COLLECTION {
                        return fail("a list is too long");
                    }
                    pieces.reverse();
                    pieces
                } else {
                    let pieces: Vec<&str> = s.splitn(parts, &*separator).take(limit).collect();
                    if pieces.len() > MAX_COLLECTION {
                        return fail("a list is too long");
                    }
                    pieces
                }
            }
        }
    };
    tracked_string_seq(machine, &pieces, false)
}

fn replace(machine: &mut Machine<'_>, s: &str, old: &str, new: &str, most: i64) -> Result<Value> {
    machine.steps.charge(
        alloc_work(s.len())
            .saturating_add(scan_work(old.len()))
            .saturating_add(alloc_work(new.len())),
    )?;
    if !old.is_empty() && old.len() > s.len() {
        machine.check_live_budget(s.len())?;
        return Ok(Value::str(s));
    }
    let limit = usize::try_from(most).ok();
    let expected = if new.len() > old.len() {
        let hits = if old.is_empty() {
            s.chars().count() + 1
        } else {
            s.matches(old).count()
        };
        let hits = limit.map_or(hits, |max| hits.min(max));
        let grown = s
            .len()
            .saturating_add(hits.saturating_mul(new.len() - old.len()));
        if grown > MAX_OUTPUT {
            return fail("a text is too long");
        }
        grown
    } else {
        s.len()
    };
    machine.steps.check_additional(alloc_work(expected))?;
    machine.check_live_budget(expected)?;
    Ok(match limit {
        Some(most) => Value::str(s.replacen(old, new, most)),
        None => Value::str(s.replace(old, new)),
    })
}

fn push_char_bounded(machine: &mut Machine<'_>, out: &mut String, c: char) -> Result<()> {
    let next = out.len().saturating_add(c.len_utf8());
    if next > MAX_OUTPUT {
        return fail("a text is too long");
    }
    if next > out.capacity() {
        let doubled = out.capacity().saturating_mul(2);
        let projected = doubled.max(next).min(MAX_OUTPUT);
        machine.check_live_budget(projected)?;
        if doubled > MAX_OUTPUT {
            out.reserve_exact(projected.saturating_sub(out.len()));
        }
    }
    out.push(c);
    Ok(())
}

fn upper_bounded(machine: &mut Machine<'_>, s: &str) -> Result<Value> {
    machine.steps.charge(alloc_work(s.len()))?;
    machine.check_live_budget(s.len())?;
    if s.is_ascii() {
        return Ok(Value::str(s.to_ascii_uppercase()));
    }
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        for u in c.to_uppercase() {
            push_char_bounded(machine, &mut out, u)?;
        }
    }
    Ok(Value::str(out))
}

fn lower_bounded(machine: &mut Machine<'_>, s: &str) -> Result<Value> {
    machine.steps.charge(alloc_work(s.len()))?;
    machine.check_live_budget(s.len())?;
    if s.is_ascii() {
        return Ok(Value::str(s.to_ascii_lowercase()));
    }
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        for l in c.to_lowercase() {
            push_char_bounded(machine, &mut out, l)?;
        }
    }
    Ok(Value::str(out))
}

/// The first letter in upper case and the others in lower case.
fn capitalize_bounded(machine: &mut Machine<'_>, s: &str) -> Result<Value> {
    machine.steps.charge(alloc_work(s.len()))?;
    machine.check_live_budget(s.len())?;
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return Ok(Value::str(""));
    };
    let mut out = String::with_capacity(s.len());
    for u in first.to_uppercase() {
        push_char_bounded(machine, &mut out, u)?;
    }
    for c in chars {
        for l in c.to_lowercase() {
            push_char_bounded(machine, &mut out, l)?;
        }
    }
    Ok(Value::str(out))
}

/// Every letter in lower case but those that `starts` a word after the character
/// before them.
fn title_bounded(
    machine: &mut Machine<'_>,
    s: &str,
    starts: impl Fn(char) -> bool,
) -> Result<Value> {
    machine.steps.charge(alloc_work(s.len()))?;
    machine.check_live_budget(s.len())?;
    let mut out = String::with_capacity(s.len());
    let mut before = None;
    for c in s.chars() {
        if before.is_none_or(&starts) {
            for u in c.to_uppercase() {
                push_char_bounded(machine, &mut out, u)?;
            }
        } else {
            for l in c.to_lowercase() {
                push_char_bounded(machine, &mut out, l)?;
            }
        }
        before = Some(c);
    }
    Ok(Value::str(out))
}

fn join_values(
    machine: &mut Machine<'_>,
    value: &Value,
    separator: &str,
    segments: Option<&[Segment]>,
    strings_only: bool,
) -> Result<Value> {
    let owned;
    let slice: &[Value] = match value {
        Value::List(items) | Value::Tuple(items) => {
            if items.len() > MAX_COLLECTION {
                return fail("a list is too long");
            }
            items
        }
        _ => {
            owned = machine.items_of(value)?;
            &owned
        }
    };
    let sep_bytes = separator
        .len()
        .saturating_mul(slice.len().saturating_sub(1));
    if sep_bytes > MAX_OUTPUT {
        return fail("a text is too long");
    }
    let mut out = String::new();
    for (i, item) in slice.iter().enumerate() {
        let owned_piece;
        let piece: &str = if strings_only {
            match item {
                Value::Str(s) => s,
                other => return fail(format!("join takes a string, not {}", other.kind())),
            }
        } else {
            match (segments, item) {
                (None, Value::Str(s)) => s,
                (Some(segments), _) => {
                    owned_piece = by_segments(machine, item, segments)?
                        .display_bounded(MAX_OUTPUT, &mut machine.steps)?;
                    &owned_piece
                }
                (None, other) => {
                    owned_piece = other.display_bounded(MAX_OUTPUT, &mut machine.steps)?;
                    &owned_piece
                }
            }
        };
        let next_len = out
            .len()
            .saturating_add(usize::from(i > 0).saturating_mul(separator.len()))
            .saturating_add(piece.len());
        if next_len > MAX_OUTPUT {
            return fail("a text is too long");
        }
        if next_len > out.capacity() {
            let doubled = out.capacity().saturating_mul(2);
            let projected = doubled.max(next_len).min(MAX_OUTPUT);
            machine.check_live_budget(projected)?;
            if doubled > MAX_OUTPUT {
                out.reserve_exact(projected.saturating_sub(out.len()));
            }
        }
        if i > 0 {
            out.push_str(separator);
        }
        out.push_str(piece);
    }
    Ok(Value::str(out))
}

fn short_preview(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars();
    for c in chars.by_ref().take(128) {
        out.push(c);
    }
    if chars.next().is_some() {
        out.push_str("...");
    }
    out
}

fn string_method(machine: &mut Machine<'_>, s: &str, name: &str, args: Given) -> Result<Value> {
    // The place of a character, for a byte index of `find`.
    let place = |at: Option<usize>| at.map(|i| count(s[..i].chars().count()));
    let all = |test: fn(char) -> bool| Value::Bool(!s.is_empty() && s.chars().all(test));
    match name {
        "strip" | "lstrip" | "rstrip" => {
            let [chars] = args.bind(name, ["chars"])?;
            strip(machine, s, chars, (name != "rstrip", name != "lstrip"))
        }
        "split" | "rsplit" => {
            let [separator, most] = args.bind(name, ["sep", "maxsplit"])?;
            let most = whole(most, -1, name)?;
            split(machine, s, separator, most, name == "rsplit")
        }
        "splitlines" => {
            let [] = args.bind(name, [])?;
            machine.steps.charge(scan_work(s.len()))?;
            if s.is_empty() {
                return Ok(Value::list(Vec::new()));
            }
            let bytes = s.as_bytes();
            let mut breaks = 0usize;
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i] == b'\r' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                        i += 2;
                    } else {
                        i += 1;
                    }
                    if i < bytes.len() {
                        breaks += 1;
                        if breaks >= MAX_COLLECTION {
                            return fail("a list is too long");
                        }
                    }
                } else if bytes[i] == b'\n' {
                    i += 1;
                    if i < bytes.len() {
                        breaks += 1;
                        if breaks >= MAX_COLLECTION {
                            return fail("a list is too long");
                        }
                    }
                } else {
                    i += 1;
                }
            }
            machine.check_live_budget(
                breaks
                    .saturating_add(1)
                    .saturating_mul(std::mem::size_of::<Value>())
                    .saturating_add(s.len().saturating_mul(2)),
            )?;
            let normal = s.replace("\r\n", "\n").replace('\r', "\n");
            let lines = normal.strip_suffix('\n').unwrap_or(&normal);
            let pieces: Vec<&str> = lines.split('\n').collect();
            tracked_string_seq(machine, &pieces, false)
        }
        "partition" | "rpartition" => {
            let [separator] = args.bind(name, ["sep"])?;
            let separator = text(separator.unwrap_or_default(), name)?;
            machine
                .steps
                .charge(scan_work(s.len()).saturating_add(scan_work(separator.len())))?;
            let last = name == "rpartition";
            let cut = if !separator.is_empty() && separator.len() > s.len() {
                None
            } else if last {
                s.rsplit_once(&*separator)
            } else {
                s.split_once(&*separator)
            };
            let parts = match cut {
                Some((before, after)) => [before, &*separator, after],
                None if last => ["", "", s],
                None => [s, "", ""],
            };
            tracked_string_seq(machine, &parts, true)
        }
        "startswith" | "endswith" => {
            let [wanted] = args.bind(name, ["prefix"])?;
            let wanted_val = wanted.unwrap_or_default();
            let wanted = match &wanted_val {
                Value::Tuple(several) => several.to_vec(),
                _ => vec![wanted_val],
            };
            for one in wanted {
                let one = text(one, name)?;
                machine.steps.charge(alloc_work(s.len().min(one.len())))?;
                let found = if name == "startswith" {
                    s.starts_with(&*one)
                } else {
                    s.ends_with(&*one)
                };
                if found {
                    return Ok(Value::Bool(true));
                }
            }
            Ok(Value::Bool(false))
        }
        "removeprefix" | "removesuffix" => {
            let [part] = args.bind(name, ["part"])?;
            let part = text(part.unwrap_or_default(), name)?;
            machine.steps.charge(alloc_work(s.len().min(part.len())))?;
            let left = if name == "removeprefix" {
                s.strip_prefix(&*part)
            } else {
                s.strip_suffix(&*part)
            };
            let kept = left.unwrap_or(s);
            machine.check_live_budget(kept.len())?;
            Ok(Value::str(kept))
        }
        "replace" => {
            let [old, new, most] = args.bind(name, ["old", "new", "count"])?;
            let old = text(old.unwrap_or_default(), name)?;
            let new = text(new.unwrap_or_default(), name)?;
            replace(machine, s, &old, &new, whole(most, -1, name)?)
        }
        "upper" => upper_bounded(machine, s),
        "lower" => lower_bounded(machine, s),
        "title" => title_bounded(machine, s, |c| !c.is_alphabetic()),
        "capitalize" => capitalize_bounded(machine, s),
        "find" | "rfind" | "index" => {
            let [part] = args.bind(name, ["sub"])?;
            let part = text(part.unwrap_or_default(), name)?;
            machine
                .steps
                .charge(scan_work(s.len()).saturating_add(scan_work(part.len())))?;
            let at = if part.len() > s.len() {
                None
            } else if name == "rfind" {
                s.rfind(&*part)
            } else {
                s.find(&*part)
            };
            match place(at) {
                Some(at) => Ok(at),
                None if name == "index" => {
                    fail(format!("{:?} is not in the text", short_preview(&part)))
                }
                None => Ok(Value::Int(-1)),
            }
        }
        "count" => {
            let [part] = args.bind(name, ["sub"])?;
            let part = text(part.unwrap_or_default(), name)?;
            machine
                .steps
                .charge(scan_work(s.len()).saturating_add(scan_work(part.len())))?;
            if part.len() > s.len() {
                return Ok(count(0));
            }
            Ok(count(s.matches(&*part).count()))
        }
        "join" => {
            let [list] = args.bind(name, ["iterable"])?;
            let list = list.unwrap_or_default();
            join_values(machine, &list, s, None, true)
        }
        "isdigit" => {
            machine.steps.charge(scan_work(s.len()))?;
            Ok(all(char::is_numeric))
        }
        "isalpha" => {
            machine.steps.charge(scan_work(s.len()))?;
            Ok(all(char::is_alphabetic))
        }
        "isalnum" => {
            machine.steps.charge(scan_work(s.len()))?;
            Ok(all(char::is_alphanumeric))
        }
        "isspace" => {
            machine.steps.charge(scan_work(s.len()))?;
            Ok(all(is_space))
        }
        "isupper" => {
            machine.steps.charge(scan_work(s.len()))?;
            let ok = if s.is_ascii() {
                let mut upper = false;
                let mut lower = false;
                for &b in s.as_bytes() {
                    upper |= b.is_ascii_uppercase();
                    lower |= b.is_ascii_lowercase();
                }
                upper && !lower
            } else {
                s.chars().any(char::is_uppercase) && !s.chars().any(char::is_lowercase)
            };
            Ok(Value::Bool(ok))
        }
        "islower" => {
            machine.steps.charge(scan_work(s.len()))?;
            let ok = if s.is_ascii() {
                let mut lower = false;
                let mut upper = false;
                for &b in s.as_bytes() {
                    lower |= b.is_ascii_lowercase();
                    upper |= b.is_ascii_uppercase();
                }
                lower && !upper
            } else {
                s.chars().any(char::is_lowercase) && !s.chars().any(char::is_uppercase)
            };
            Ok(Value::Bool(ok))
        }
        other => fail(format!("a string has no method {other}")),
    }
}

// ---------------------------------------------------------------------------
// Tests

/// Whether `value is name(args)`.
pub(super) fn test(
    machine: &mut Machine<'_>,
    name: &str,
    value: &Value,
    args: &[Value],
) -> Result<bool> {
    machine.charge_value(value)?;
    for arg in args {
        machine.charge_arg(arg)?;
    }
    let argument = || match args.first() {
        Some(arg) => Ok(arg),
        None => fail(format!("the test {name} needs an argument")),
    };
    let divided = |by: i64, left: i64| match value.integer() {
        Some(n) if by != 0 => Ok(n.checked_rem_euclid(by).unwrap_or(0) == left),
        _ => fail(format!("the test {name} takes a whole number")),
    };
    Ok(match name {
        "defined" => !matches!(value, Value::Undefined),
        "undefined" => matches!(value, Value::Undefined),
        "none" => matches!(value, Value::None),
        "boolean" => matches!(value, Value::Bool(_)),
        "true" => matches!(value, Value::Bool(true)),
        "false" => matches!(value, Value::Bool(false)),
        "integer" => matches!(value, Value::Int(_)),
        "float" => matches!(value, Value::Float(_)),
        "number" => value.number().is_some(),
        "string" => matches!(value, Value::Str(_)),
        "mapping" => matches!(value, Value::Dict(_)),
        "iterable" | "sequence" => matches!(
            value,
            Value::Undefined | Value::Str(_) | Value::List(_) | Value::Tuple(_) | Value::Dict(_)
        ),
        "callable" => matches!(value, Value::Callable(_)),
        "sameas" => match (value, argument()?) {
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Bool(_), _) | (_, Value::Bool(_)) => false,
            (Value::Int(_), Value::Float(_)) | (Value::Float(_), Value::Int(_)) => false,
            (a, b) => a.equals_checked(b, &mut machine.steps)?,
        },
        "eq" | "equalto" => value.equals_checked(argument()?, &mut machine.steps)?,
        "ne" => !value.equals_checked(argument()?, &mut machine.steps)?,
        "lt" | "lessthan" => compare(machine, Compare::Lt, value, argument()?)?,
        "le" => compare(machine, Compare::Le, value, argument()?)?,
        "gt" | "greaterthan" => compare(machine, Compare::Gt, value, argument()?)?,
        "ge" => compare(machine, Compare::Ge, value, argument()?)?,
        "in" => compare(machine, Compare::In, value, argument()?)?,
        "odd" => divided(2, 1)?,
        "even" => divided(2, 0)?,
        "divisibleby" => divided(whole(args.first().cloned(), 0, name)?, 0)?,
        "lower" => {
            let shown = machine.display_value(value)?;
            machine.steps.charge(scan_work(shown.len()))?;
            if shown.is_ascii() {
                !shown.bytes().any(|b| b.is_ascii_uppercase())
            } else {
                shown.chars().all(|c| {
                    let mut it = c.to_lowercase();
                    it.next() == Some(c) && it.next().is_none()
                })
            }
        }
        "upper" => {
            let shown = machine.display_value(value)?;
            machine.steps.charge(scan_work(shown.len()))?;
            if shown.is_ascii() {
                !shown.bytes().any(|b| b.is_ascii_lowercase())
            } else {
                shown.chars().all(|c| {
                    let mut it = c.to_uppercase();
                    it.next() == Some(c) && it.next().is_none()
                })
            }
        }
        other => return fail(format!("the test {other} is not supported")),
    })
}

// ---------------------------------------------------------------------------
// Filters

struct Segment {
    name: String,
    index: Option<usize>,
}

/// Splits an `attribute` path once via bounded display so loops never
/// re-render or re-parse `path` on every element.
fn parse_path(machine: &mut Machine<'_>, path: &Value) -> Result<Vec<Segment>> {
    let text = machine.display_value(path)?;
    machine.steps.charge(scan_work(text.len()))?;
    let slices: Vec<&str> = text.split('.').take(MAX_COLLECTION + 1).collect();
    if slices.len() > MAX_COLLECTION {
        return fail("an attribute path is too long");
    }
    machine.steps.charge(slices.len().saturating_mul(STEP))?;
    machine.check_live_budget(
        slices
            .len()
            .saturating_mul(std::mem::size_of::<Segment>())
            .saturating_add(text.len()),
    )?;
    Ok(slices
        .into_iter()
        .map(|part| Segment {
            index: part.parse::<usize>().ok(),
            name: part.to_owned(),
        })
        .collect())
}

/// The attribute `segments` of `value`, as `a.b.0` names it.
fn by_segments(machine: &mut Machine<'_>, value: &Value, segments: &[Segment]) -> Result<Value> {
    let mut at = value.clone();
    for (i, part) in segments.iter().enumerate() {
        machine
            .steps
            .charge((if i == 0 { 16 } else { STEP }).saturating_add(alloc_work(part.name.len())))?;
        at = match &at {
            Value::List(items) | Value::Tuple(items) => part
                .index
                .and_then(|idx| items.get(idx))
                .cloned()
                .unwrap_or_default(),
            Value::Dict(pairs) => lookup_dict(pairs, &part.name, &mut machine.steps)?
                .cloned()
                .unwrap_or_default(),
            _ => return Ok(Value::Undefined),
        };
    }
    Ok(at)
}

/// What `sort`, `unique` and `dictsort` compare: a string without its case,
/// unless `cased`.
fn key(
    machine: &mut Machine<'_>,
    value: &Value,
    segments: Option<&[Segment]>,
    cased: bool,
) -> Result<Value> {
    let value = match segments {
        Some(segments) => by_segments(machine, value, segments)?,
        None => value.clone(),
    };
    match &value {
        Value::Str(s) if !cased => {
            let lower = lower_bounded(machine, s)?;
            machine.track_value(&lower)?;
            Ok(lower)
        }
        _ => Ok(value),
    }
}

/// `items` in the order of their keys, by a stable fallible merge sort.
fn sorted(
    machine: &mut Machine<'_>,
    items: Vec<Value>,
    attribute: Option<&Value>,
    cased: bool,
    reverse: bool,
) -> Result<Value> {
    let segments = match attribute {
        Some(path) if !matches!(path, Value::None) => Some(parse_path(machine, path)?),
        _ => None,
    };
    machine.check_live_budget(items.len().saturating_mul(std::mem::size_of::<Value>() * 4))?;
    let mut keyed = Vec::with_capacity(items.len());
    for v in items {
        let k = key(machine, &v, segments.as_deref(), cased)?;
        keyed.push((k, v));
    }
    let mut scratch = Vec::with_capacity(keyed.len());
    merge_sort_fallible(machine, &mut keyed, &mut scratch, reverse)?;
    Ok(Value::list(keyed.into_iter().map(|(_, v)| v).collect()))
}

fn merge_sort_fallible(
    machine: &mut Machine<'_>,
    items: &mut [(Value, Value)],
    scratch: &mut Vec<(Value, Value)>,
    reverse: bool,
) -> Result<()> {
    let len = items.len();
    if len <= 1 {
        return Ok(());
    }
    let mid = len / 2;
    merge_sort_fallible(machine, &mut items[..mid], scratch, reverse)?;
    merge_sort_fallible(machine, &mut items[mid..], scratch, reverse)?;
    scratch.clear();
    let (mut i, mut j) = (0, mid);
    while i < mid && j < len {
        let cmp = if reverse {
            order(&items[j].0, &items[i].0, &mut machine.steps)?
        } else {
            order(&items[i].0, &items[j].0, &mut machine.steps)?
        };
        if cmp != Ordering::Greater {
            scratch.push(items[i].clone());
            i += 1;
        } else {
            scratch.push(items[j].clone());
            j += 1;
        }
    }
    scratch.extend_from_slice(&items[i..mid]);
    scratch.extend_from_slice(&items[j..len]);
    items.clone_from_slice(scratch);
    Ok(())
}

/// The arguments of `json.dumps` in the order Hugging Face's `tojson` has them.
fn json_style(args: Given) -> Result<JsonStyle> {
    let names = ["ensure_ascii", "indent", "separators", "sort_keys"];
    let [ascii, indent, separators, sort_keys] = args.bind("tojson", names)?;
    let mut style = JsonStyle {
        ascii: is_true(ascii),
        sort_keys: is_true(sort_keys),
        ..JsonStyle::default()
    };
    style.indent = match indent {
        None | Some(Value::None) => None,
        Some(Value::Str(ref s)) => {
            if s.len() > 64 {
                return fail("tojson indent is too long");
            }
            Some(s.to_string())
        }
        Some(n) => {
            let n = whole(Some(n), 0, "tojson")?;
            Some(" ".repeat(usize::try_from(n).unwrap_or(0).min(64)))
        }
    };
    if style.indent.is_some() {
        style.item = ",".into();
    }
    if let Some(Value::List(ref pair) | Value::Tuple(ref pair)) = separators {
        let [item, key] = &pair[..] else {
            return fail("tojson takes two separators");
        };
        let checked_sep = |v: &Value| -> Result<String> {
            match v {
                Value::Str(s) => {
                    if s.len() > 64 {
                        return fail("tojson separator is too long");
                    }
                    Ok(s.to_string())
                }
                other => fail(format!(
                    "tojson separator takes a string, not {}",
                    other.kind()
                )),
            }
        };
        style.item = checked_sep(item)?;
        style.key = checked_sep(key)?;
    }
    Ok(style)
}

/// The items of `value` that a test keeps, or drops when `reject`. The test is
/// that of the first argument after the `attribute`, or whether the item is true.
fn select(
    machine: &mut Machine<'_>,
    value: &Value,
    mut args: Given,
    attribute: bool,
    reject: bool,
) -> Result<Value> {
    let segments = match (attribute, args.positional.is_empty()) {
        (true, true) => return fail("selectattr needs an attribute"),
        (true, false) => {
            let path = args.positional.remove(0);
            Some(parse_path(machine, &path)?)
        }
        (false, _) => None,
    };
    let name = if args.positional.is_empty() {
        None
    } else {
        Some(text(args.positional.remove(0), "select")?)
    };
    let mut out = Vec::new();
    for item in machine.items_of(value)? {
        machine.tick()?;
        let subject = match &segments {
            Some(segments) => by_segments(machine, &item, segments)?,
            None => item.clone(),
        };
        let kept = match &name {
            Some(name) => test(machine, operator_test(name), &subject, &args.positional)?,
            None => subject.truthy(),
        };
        if kept != reject {
            out.push(item);
        }
    }
    Ok(Value::list(out))
}

/// The name of the test that an operator such as `==` stands for.
fn operator_test(name: &str) -> &str {
    match name {
        "==" => "eq",
        "!=" => "ne",
        "<" => "lt",
        "<=" => "le",
        ">" => "gt",
        ">=" => "ge",
        other => other,
    }
}

fn map(machine: &mut Machine<'_>, value: &Value, mut args: Given) -> Result<Value> {
    let named = |args: &mut Given, name: &str| {
        let at = args.named.iter().position(|(k, _)| &**k == name)?;
        Some(args.named.remove(at).1)
    };
    let mut out = Vec::new();
    if let Some(path) = named(&mut args, "attribute") {
        let segments = parse_path(machine, &path)?;
        let default = named(&mut args, "default");
        for item in machine.items_of(value)? {
            machine.tick()?;
            let found = by_segments(machine, &item, &segments)?;
            out.push(match (&found, &default) {
                (Value::Undefined, Some(default)) => default.clone(),
                _ => found,
            });
        }
        return Ok(Value::list(out));
    }
    if args.positional.is_empty() {
        return fail("map needs a filter or an attribute");
    }
    let name = text(args.positional.remove(0), "map")?;
    for item in machine.items_of(value)? {
        machine.tick()?;
        let given = Given {
            positional: args.positional.clone(),
            named: args.named.clone(),
        };
        out.push(filter(machine, &name, item, given)?);
    }
    Ok(Value::list(out))
}

/// The largest item, or the smallest.
fn extreme(
    machine: &mut Machine<'_>,
    value: &Value,
    args: Given,
    want: Ordering,
    what: &str,
) -> Result<Value> {
    let [cased, attribute] = args.bind(what, ["case_sensitive", "attribute"])?;
    let cased = is_true(cased);
    let segments = match attribute {
        Some(ref path) if !matches!(path, Value::None) => Some(parse_path(machine, path)?),
        _ => None,
    };
    let mut best: Option<(Value, Value)> = None;
    for item in machine.items_of(value)? {
        let item_key = key(machine, &item, segments.as_deref(), cased)?;
        let better = match &best {
            None => true,
            Some((_, best_key)) => order(&item_key, best_key, &mut machine.steps)? == want,
        };
        if better {
            best = Some((item, item_key));
        }
    }
    Ok(best.map_or_else(Value::default, |(v, _)| v))
}

fn number_of(value: &Value) -> Option<f64> {
    match value {
        Value::Str(s) => s.trim().parse().ok(),
        other => other.number(),
    }
}

fn edge(value: &Value, first: bool) -> Result<Value> {
    match value {
        Value::Undefined => Ok(Value::Undefined),
        Value::List(items) | Value::Tuple(items) => {
            Ok(if first { items.first() } else { items.last() }
                .cloned()
                .unwrap_or_default())
        }
        Value::Dict(pairs) => Ok(if first { pairs.first() } else { pairs.last() }
            .map(|(k, _)| Value::Str(k.clone()))
            .unwrap_or_default()),
        Value::Str(s) => Ok(if first {
            s.chars().next()
        } else {
            s.chars().next_back()
        }
        .map(|c| {
            let mut one = [0_u8; 4];
            Value::str(c.encode_utf8(&mut one))
        })
        .unwrap_or_default()),
        other => fail(format!("{} cannot be iterated over", other.kind())),
    }
}

pub(super) fn filter(
    machine: &mut Machine<'_>,
    name: &str,
    value: Value,
    args: Given,
) -> Result<Value> {
    machine.enter_op(&[&value], Some(&args))?;
    let clean = match (name, &value) {
        ("list", Value::Str(_) | Value::Dict(_) | Value::Undefined)
        | ("reverse", Value::Dict(_) | Value::Undefined) => Some(1),
        ("list" | "reverse", _) => machine.clean_height_of(&value),
        _ => None,
    };
    let is_str_list = name == "list" && matches!(value, Value::Str(_));
    machine.enter_call("filters nest too deeply")?;
    let res = filter_inner(machine, name, value, args);
    machine.leave_call();
    let out = res?;
    machine.leave_op(&out)?;
    if is_str_list {
        if let Some(items) = out.as_list() {
            machine.add_tracked_bytes(&out, items.len().saturating_mul(24))?;
        }
    }
    if let Some(h) = clean {
        machine.set_clean_height(&out, h);
    } else if name == "map" {
        machine.record_nesting(&out)?;
    }
    Ok(out)
}

fn filter_inner(machine: &mut Machine<'_>, name: &str, value: Value, args: Given) -> Result<Value> {
    match name {
        "tojson" => Ok(Value::str(value.to_json_bounded(
            &json_style(args)?,
            MAX_OUTPUT,
            &mut machine.steps,
        )?)),
        "trim" => {
            let [chars] = args.bind(name, ["chars"])?;
            let shown = machine.display_value(&value)?;
            strip(machine, &shown, chars, (true, true))
        }
        "string" => Ok(Value::Str(machine.display_value(&value)?)),
        "upper" => {
            let shown = machine.display_value(&value)?;
            upper_bounded(machine, &shown)
        }
        "lower" => {
            let shown = machine.display_value(&value)?;
            lower_bounded(machine, &shown)
        }
        "capitalize" => {
            let shown = machine.display_value(&value)?;
            capitalize_bounded(machine, &shown)
        }
        "title" => {
            let shown = machine.display_value(&value)?;
            let starts = |c: char| is_space(c) || matches!(c, '-' | '(' | '{' | '[' | '<');
            title_bounded(machine, &shown, starts)
        }
        "safe" => Ok(value),
        "escape" | "e" => {
            let s = machine.display_value(&value)?;
            machine.steps.charge(alloc_work(s.len()))?;
            let mut total = 0usize;
            for c in s.chars() {
                let add = match c {
                    '&' => 5,
                    '>' | '<' => 4,
                    '\'' | '"' => 5,
                    _ => c.len_utf8(),
                };
                total = total.saturating_add(add);
                if total > MAX_OUTPUT {
                    return fail("a text is too long");
                }
            }
            machine.check_live_budget(total)?;
            let mut out = String::with_capacity(total);
            for c in s.chars() {
                match c {
                    '&' => out.push_str("&amp;"),
                    '>' => out.push_str("&gt;"),
                    '<' => out.push_str("&lt;"),
                    '\'' => out.push_str("&#39;"),
                    '"' => out.push_str("&#34;"),
                    _ => out.push(c),
                }
            }
            Ok(Value::str(out))
        }
        "replace" => {
            let [old, new, most] = args.bind(name, ["old", "new", "count"])?;
            let (old, new) = (old.unwrap_or_default(), new.unwrap_or_default());
            let most = whole(most, -1, name)?;
            let s = machine.display_value(&value)?;
            let old = machine.display_value(&old)?;
            let new = machine.display_value(&new)?;
            replace(machine, &s, &old, &new, most)
        }
        "indent" => {
            let [width, first, blank] = args.bind(name, ["width", "first", "blank"])?;
            let pad = match width {
                Some(Value::Str(ref s)) => s.to_string(),
                other => " ".repeat(
                    usize::try_from(whole(other, 4, name)?)
                        .unwrap_or(0)
                        .min(256),
                ),
            };
            let (first, blank) = (is_true(first), is_true(blank));
            let text = machine.display_value(&value)?;
            machine.check_live_budget(text.len())?;
            let mut out = String::with_capacity(text.len());
            for (i, line) in text.split('\n').enumerate() {
                machine.tick()?;
                let padded = if i == 0 {
                    first
                } else {
                    blank || !line.is_empty()
                };
                let next_len = out
                    .len()
                    .saturating_add(usize::from(i > 0))
                    .saturating_add(if padded { pad.len() } else { 0 })
                    .saturating_add(line.len());
                if next_len > MAX_OUTPUT {
                    return fail("a text is too long");
                }
                if next_len > out.capacity() {
                    machine.check_live_budget(next_len)?;
                }
                if i > 0 {
                    out.push('\n');
                }
                if padded {
                    out.push_str(&pad);
                }
                out.push_str(line);
            }
            Ok(Value::str(out))
        }
        "length" | "count" => match &value {
            Value::Undefined => Ok(Value::Int(0)),
            Value::Str(s) => {
                machine.steps.charge(scan_work(s.len()))?;
                Ok(count(s.chars().count()))
            }
            Value::List(items) | Value::Tuple(items) => Ok(count(items.len())),
            Value::Dict(pairs) => Ok(count(pairs.len())),
            other => fail(format!("{} has no length", other.kind())),
        },
        "wordcount" => {
            let shown = machine.display_value(&value)?;
            machine.steps.charge(scan_work(shown.len()))?;
            Ok(count(shown.split_whitespace().count()))
        }
        "default" | "d" => {
            let [default, falsy] = args.bind(name, ["default_value", "boolean"])?;
            let missing = matches!(value, Value::Undefined) || (is_true(falsy) && !value.truthy());
            Ok(if missing {
                default.unwrap_or_else(|| Value::str(""))
            } else {
                value
            })
        }
        "first" => edge(&value, true),
        "last" => edge(&value, false),
        "list" => Ok(Value::list(machine.items_of(&value)?)),
        "reverse" => {
            if let Value::Str(ref s) = value {
                machine.steps.charge(alloc_work(s.len()))?;
                machine.check_live_budget(s.len())?;
                return Ok(Value::str(s.chars().rev().collect::<String>()));
            }
            let mut items = machine.items_of(&value)?;
            items.reverse();
            Ok(Value::list(items))
        }
        "join" => {
            let [separator, attribute] = args.bind(name, ["d", "attribute"])?;
            let separator = match separator {
                Some(s) => machine.display_value(&s)?,
                None => Arc::from(""),
            };
            let segments = match attribute {
                Some(ref path) => Some(parse_path(machine, path)?),
                None => None,
            };
            join_values(machine, &value, &separator, segments.as_deref(), false)
        }
        "items" => match &value {
            Value::Undefined => Ok(Value::list(Vec::new())),
            Value::Dict(pairs) => items(machine, pairs),
            other => fail(format!("items takes a mapping, not {}", other.kind())),
        },
        "dictsort" => {
            let [cased, by, reverse] = args.bind(name, ["case_sensitive", "by", "reverse"])?;
            let Value::Dict(pairs) = &value else {
                return fail(format!("dictsort takes a mapping, not {}", value.kind()));
            };
            let at = i64::from(by.is_some_and(|by| by.as_str() == Some("value")));
            let cased = is_true(cased);
            let pair_list = items(machine, pairs)?;
            let all = machine.items_of(&pair_list)?;
            let part = Value::Int(at);
            sorted(machine, all, Some(&part), cased, is_true(reverse))
        }
        "sort" => {
            let names = ["reverse", "case_sensitive", "attribute"];
            let [reverse, cased, attribute] = args.bind(name, names)?;
            let cased = is_true(cased);
            let all = machine.items_of(&value)?;
            sorted(machine, all, attribute.as_ref(), cased, is_true(reverse))
        }
        "unique" => {
            let [cased, attribute] = args.bind(name, ["case_sensitive", "attribute"])?;
            let cased = is_true(cased);
            let segments = match attribute {
                Some(ref path) if !matches!(path, Value::None) => Some(parse_path(machine, path)?),
                _ => None,
            };
            let (mut seen, mut out): (Vec<Value>, Vec<Value>) = (Vec::new(), Vec::new());
            for item in machine.items_of(&value)? {
                let k = key(machine, &item, segments.as_deref(), cased)?;
                let mut duplicate = false;
                for s in &seen {
                    if s.equals_checked(&k, &mut machine.steps)? {
                        duplicate = true;
                        break;
                    }
                }
                if !duplicate {
                    seen.push(k);
                    out.push(item);
                }
            }
            Ok(Value::list(out))
        }
        "map" => map(machine, &value, args),
        "select" => select(machine, &value, args, false, false),
        "reject" => select(machine, &value, args, false, true),
        "selectattr" => select(machine, &value, args, true, false),
        "rejectattr" => select(machine, &value, args, true, true),
        "max" => extreme(machine, &value, args, Ordering::Greater, name),
        "min" => extreme(machine, &value, args, Ordering::Less, name),
        "sum" => {
            let [attribute, start] = args.bind(name, ["attribute", "start"])?;
            let segments = match attribute {
                Some(ref path) if !matches!(path, Value::None) => Some(parse_path(machine, path)?),
                _ => None,
            };
            let mut total = start.unwrap_or(Value::Int(0));
            for item in machine.items_of(&value)? {
                let item = match &segments {
                    Some(segments) => by_segments(machine, &item, segments)?,
                    None => item,
                };
                total = binary(machine, Binary::Add, &total, &item)?;
            }
            Ok(total)
        }
        "abs" => match &value {
            Value::Float(x) => Ok(Value::Float(x.abs())),
            other => match other.integer().and_then(i64::checked_abs) {
                Some(n) => Ok(Value::Int(n)),
                None => fail(format!("abs takes a number, not {}", other.kind())),
            },
        },
        "int" => {
            let [default] = args.bind(name, ["default"])?;
            if let Value::Str(s) = &value {
                machine.steps.charge(scan_work(s.len()))?;
            }
            let whole = value.integer().or_else(|| match &value {
                Value::Str(s) => s.trim().parse().ok(),
                _ => None,
            });
            let cut = || {
                number_of(&value)
                    .filter(|x| x.abs() < 9.0e18)
                    .map(|x| x as i64)
            };
            Ok(match whole.or_else(cut) {
                Some(n) => Value::Int(n),
                None => default.unwrap_or(Value::Int(0)),
            })
        }
        "float" => {
            let [default] = args.bind(name, ["default"])?;
            if let Value::Str(s) = &value {
                machine.steps.charge(scan_work(s.len()))?;
            }
            Ok(match number_of(&value) {
                Some(x) => Value::Float(x),
                None => default.unwrap_or(Value::Float(0.0)),
            })
        }
        "round" => {
            let [digits, how] = args.bind(name, ["precision", "method"])?;
            let digits = usize::try_from(whole(digits, 0, name)?)
                .unwrap_or(0)
                .min(300);
            let Some(x) = value.number() else {
                return fail(format!("round takes a number, not {}", value.kind()));
            };
            let scale = 10_f64.powi(digits as i32);
            match how.as_ref().and_then(Value::as_str) {
                Some("ceil") => Ok(Value::Float((x * scale).ceil() / scale)),
                Some("floor") => Ok(Value::Float((x * scale).floor() / scale)),
                _ if value.integer().is_some() => Ok(value),
                // By the exact decimal digits, as Python rounds.
                _ => Ok(Value::Float(format!("{x:.digits$}").parse().unwrap_or(x))),
            }
        }
        other => fail(format!("the filter {other} is not supported")),
    }
}
