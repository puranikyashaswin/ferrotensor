//! The filters, tests, functions and methods a template can use: those of
//! Jinja2, of Hugging Face's chat templates and of Python's strings, lists and
//! dicts that chat templates call. An unknown one is an error, so that no prompt
//! is silently wrong.

use super::eval::{
    binary, compare, fail, order, Given, Machine, Result, MAX_COLLECTION, MAX_OUTPUT,
};
use super::parse::{Binary, Compare};
use super::value::{JsonStyle, Pairs, Value};
use std::cmp::Ordering;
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
    match name {
        "raise_exception" => {
            let [message] = args.bind(name, ["message"])?;
            let message = message.unwrap_or_default();
            fail(message.display_within(&mut machine.walk_steps)?)
        }
        "strftime_now" => {
            let [format] = args.bind(name, ["format"])?;
            let format = text(format.unwrap_or_default(), name)?;
            Ok(Value::str(strftime(&format, machine.now())?))
        }
        "namespace" | "dict" => {
            let mut pairs = Pairs::new();
            for value in args.positional {
                match &value {
                    Value::Dict(given) => pairs.extend(given.iter().cloned()),
                    other => return fail(format!("{name} takes a mapping, not {}", other.kind())),
                }
            }
            for (key, value) in args.named {
                match pairs.iter_mut().find(|(k, _)| *k == key) {
                    Some(slot) => slot.1 = value,
                    None => pairs.push((key, value)),
                }
            }
            let built = if name == "dict" {
                Value::dict(pairs)
            } else {
                machine.new_namespace(pairs)
            };
            built.check_nesting(None)?;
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
fn strftime(format: &str, seconds: u64) -> Result<String> {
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
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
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
        out.push_str(&match code {
            'Y' => year.to_string(),
            'y' => two(year % 100),
            'm' => two(month as u64),
            'd' => two(day),
            'e' => format!("{day:2}"),
            'B' => name.to_string(),
            'b' | 'h' => name[..3].to_string(),
            'A' => weekday.to_string(),
            'a' => weekday[..3].to_string(),
            'H' => two(hour),
            'I' => two(twelve),
            'M' => two(minute),
            'S' => two(second),
            'p' => if hour < 12 { "AM" } else { "PM" }.to_string(),
            'j' if bare => day_of_year.to_string(),
            'j' => format!("{day_of_year:03}"),
            'F' => format!("{year}-{month:02}-{day:02}"),
            'T' => format!("{hour:02}:{minute:02}:{second:02}"),
            'Z' => "UTC".to_string(),
            'z' => "+0000".to_string(),
            '%' => "%".to_string(),
            other => return fail(format!("strftime_now does not know %{other}")),
        });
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

pub(super) fn method(value: &Value, name: &str, args: Given, steps: &mut usize) -> Result<Value> {
    match value {
        Value::Str(s) => string_method(s, name, args),
        Value::Dict(pairs) => match name {
            "items" => {
                let [] = args.bind(name, [])?;
                items(pairs)
            }
            "keys" => Ok(Value::list(value.items()?)),
            "values" => Ok(Value::list(pairs.iter().map(|(_, v)| v.clone()).collect())),
            "get" => {
                let [key, default] = args.bind(name, ["key", "default"])?;
                let key = key.unwrap_or_default();
                let found = key.as_str().and_then(|key| value.get(key)).cloned();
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
                    if v.equals_checked(&wanted, steps)? {
                        found += 1;
                    }
                }
                return Ok(count(found));
            }
            for (i, v) in list.iter().enumerate() {
                if v.equals_checked(&wanted, steps)? {
                    return Ok(count(i));
                }
            }
            let wanted = wanted.display_within(steps)?;
            fail(format!("{wanted} is not in the list"))
        }
        other => fail(format!("{} has no method {name}", other.kind())),
    }
}

fn items(pairs: &[(Arc<str>, Value)]) -> Result<Value> {
    let built = Value::list(
        pairs
            .iter()
            .map(|(k, v)| Value::tuple(vec![Value::Str(k.clone()), v.clone()]))
            .collect(),
    );
    built.check_nesting(None)?;
    Ok(built)
}

/// `text` without the characters `chars` (whitespace by default) at the chosen ends.
fn strip(s: &str, chars: Option<Value>, (start, end): (bool, bool)) -> Result<Value> {
    let set: Option<Vec<char>> = match chars {
        None | Some(Value::None) => None,
        Some(chars) => Some(text(chars, "strip")?.chars().collect()),
    };
    let drop = |c: char| match &set {
        Some(set) => set.contains(&c),
        None => is_space(c),
    };
    let s = if start { s.trim_start_matches(drop) } else { s };
    Ok(Value::str(if end { s.trim_end_matches(drop) } else { s }))
}

/// What Python's `str.isspace` takes for whitespace: Unicode's, and the four
/// separators of ASCII.
fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// The pieces of `s` around `separator`, or its words when that is none; at most
/// `most` cuts are made, from the end when `last`.
fn split(s: &str, separator: Option<Value>, most: i64, last: bool) -> Result<Vec<Value>> {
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
            let parts = most.saturating_add(1);
            let limit = MAX_COLLECTION + 1;
            let pieces: Vec<&str> = if last {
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
            };
            pieces
        }
    };
    Ok(pieces.into_iter().map(Value::str).collect())
}

fn replace(s: &str, old: &str, new: &str, most: i64) -> Result<Value> {
    let limit = usize::try_from(most).ok();
    if new.len() > old.len() {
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
    }
    Ok(match limit {
        Some(most) => Value::str(s.replacen(old, new, most)),
        None => Value::str(s.replace(old, new)),
    })
}

fn join_bounded<S: AsRef<str>>(parts: &[S], sep: &str) -> Result<Value> {
    let sep_bytes = sep.len().saturating_mul(parts.len().saturating_sub(1));
    let total = parts.iter().fold(sep_bytes, |acc, part| {
        acc.saturating_add(part.as_ref().len())
    });
    if total > MAX_OUTPUT {
        return fail("a text is too long");
    }
    let mut out = String::with_capacity(total);
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            out.push_str(sep);
        }
        out.push_str(part.as_ref());
    }
    Ok(Value::str(out))
}

/// The first letter in upper case and the others in lower case.
fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first
            .to_uppercase()
            .chain(chars.as_str().to_lowercase().chars())
            .collect(),
        None => String::new(),
    }
}

/// Every letter in lower case but those that `starts` a word after the character
/// before them.
fn title(s: &str, starts: impl Fn(char) -> bool) -> String {
    let mut out = String::with_capacity(s.len());
    let mut before = None;
    for c in s.chars() {
        if before.is_none_or(&starts) {
            out.extend(c.to_uppercase());
        } else {
            out.extend(c.to_lowercase());
        }
        before = Some(c);
    }
    out
}

fn string_method(s: &str, name: &str, args: Given) -> Result<Value> {
    // The place of a character, for a byte index of `find`.
    let place = |at: Option<usize>| at.map(|i| count(s[..i].chars().count()));
    let all = |test: fn(char) -> bool| Value::Bool(!s.is_empty() && s.chars().all(test));
    match name {
        "strip" | "lstrip" | "rstrip" => {
            let [chars] = args.bind(name, ["chars"])?;
            strip(s, chars, (name != "rstrip", name != "lstrip"))
        }
        "split" | "rsplit" => {
            let [separator, most] = args.bind(name, ["sep", "maxsplit"])?;
            let most = whole(most, -1, name)?;
            Ok(Value::list(split(s, separator, most, name == "rsplit")?))
        }
        "splitlines" => {
            let [] = args.bind(name, [])?;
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
            let normal = s.replace("\r\n", "\n").replace('\r', "\n");
            let lines = normal.strip_suffix('\n').unwrap_or(&normal);
            Ok(Value::list(lines.split('\n').map(Value::str).collect()))
        }
        "partition" | "rpartition" => {
            let [separator] = args.bind(name, ["sep"])?;
            let separator = text(separator.unwrap_or_default(), name)?;
            let last = name == "rpartition";
            let cut = if last {
                s.rsplit_once(&*separator)
            } else {
                s.split_once(&*separator)
            };
            let parts = match cut {
                Some((before, after)) => [before, &*separator, after],
                None if last => ["", "", s],
                None => [s, "", ""],
            };
            Ok(Value::tuple(parts.into_iter().map(Value::str).collect()))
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
            let left = if name == "removeprefix" {
                s.strip_prefix(&*part)
            } else {
                s.strip_suffix(&*part)
            };
            Ok(Value::str(left.unwrap_or(s)))
        }
        "replace" => {
            let [old, new, most] = args.bind(name, ["old", "new", "count"])?;
            let old = text(old.unwrap_or_default(), name)?;
            let new = text(new.unwrap_or_default(), name)?;
            replace(s, &old, &new, whole(most, -1, name)?)
        }
        "upper" => Ok(Value::str(s.to_uppercase())),
        "lower" => Ok(Value::str(s.to_lowercase())),
        "title" => Ok(Value::str(title(s, |c| !c.is_alphabetic()))),
        "capitalize" => Ok(Value::str(capitalize(s))),
        "find" | "rfind" | "index" => {
            let [part] = args.bind(name, ["sub"])?;
            let part = text(part.unwrap_or_default(), name)?;
            let at = if name == "rfind" {
                s.rfind(&*part)
            } else {
                s.find(&*part)
            };
            match place(at) {
                Some(at) => Ok(at),
                None if name == "index" => fail(format!("{part:?} is not in the text")),
                None => Ok(Value::Int(-1)),
            }
        }
        "count" => {
            let [part] = args.bind(name, ["sub"])?;
            let part = text(part.unwrap_or_default(), name)?;
            Ok(count(s.matches(&*part).count()))
        }
        "join" => {
            let [list] = args.bind(name, ["iterable"])?;
            let parts = list.unwrap_or_default().items()?;
            let parts = parts
                .into_iter()
                .map(|part| text(part, name))
                .collect::<Result<Vec<_>>>()?;
            join_bounded(&parts, s)
        }
        "isdigit" => Ok(all(char::is_numeric)),
        "isalpha" => Ok(all(char::is_alphabetic)),
        "isalnum" => Ok(all(char::is_alphanumeric)),
        "isspace" => Ok(all(is_space)),
        "isupper" => Ok(Value::Bool(
            s.chars().any(char::is_uppercase) && !s.chars().any(char::is_lowercase),
        )),
        "islower" => Ok(Value::Bool(
            s.chars().any(char::is_lowercase) && !s.chars().any(char::is_uppercase),
        )),
        other => fail(format!("a string has no method {other}")),
    }
}

// ---------------------------------------------------------------------------
// Tests

/// Whether `value is name(args)`.
pub(super) fn test(name: &str, value: &Value, args: &[Value], steps: &mut usize) -> Result<bool> {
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
            (a, b) => a.equals_checked(b, steps)?,
        },
        "eq" | "equalto" => value.equals_checked(argument()?, steps)?,
        "ne" => !value.equals_checked(argument()?, steps)?,
        "lt" | "lessthan" => compare(Compare::Lt, value, argument()?, steps)?,
        "le" => compare(Compare::Le, value, argument()?, steps)?,
        "gt" | "greaterthan" => compare(Compare::Gt, value, argument()?, steps)?,
        "ge" => compare(Compare::Ge, value, argument()?, steps)?,
        "in" => compare(Compare::In, value, argument()?, steps)?,
        "odd" => divided(2, 1)?,
        "even" => divided(2, 0)?,
        "divisibleby" => divided(whole(args.first().cloned(), 0, name)?, 0)?,
        "lower" => {
            let text = value.display_within(steps)?;
            text.to_lowercase() == text
        }
        "upper" => {
            let text = value.display_within(steps)?;
            text.to_uppercase() == text
        }
        other => return fail(format!("the test {other} is not supported")),
    })
}

// ---------------------------------------------------------------------------
// Filters

/// The attribute `path` of `value`, as `a.b.0` names it.
fn by_path(value: &Value, path: &Value) -> Value {
    // A list or a mapping names nothing, and may be too large to print.
    if matches!(path, Value::List(_) | Value::Tuple(_) | Value::Dict(_)) {
        return Value::Undefined;
    }
    let mut at = value.clone();
    for part in path.display().split('.') {
        at = match (&at, part.parse::<usize>()) {
            (Value::List(items) | Value::Tuple(items), Ok(i)) => {
                items.get(i).cloned().unwrap_or_default()
            }
            _ => at.get(part).cloned().unwrap_or_default(),
        };
    }
    at
}

/// What `sort`, `unique` and `dictsort` compare: a string without its case,
/// unless `cased`.
fn key(value: &Value, attribute: Option<&Value>, cased: bool) -> Value {
    let value = match attribute {
        Some(path) if !matches!(path, Value::None) => by_path(value, path),
        _ => value.clone(),
    };
    match &value {
        Value::Str(s) if !cased => Value::str(s.to_lowercase()),
        _ => value,
    }
}

/// `items` in the order of their keys, by a stable fallible merge sort.
fn sorted(
    items: Vec<Value>,
    by: impl Fn(&Value) -> Value,
    reverse: bool,
    steps: &mut usize,
) -> Result<Value> {
    let mut keyed: Vec<(Value, Value)> = items.into_iter().map(|v| (by(&v), v)).collect();
    let mut scratch = Vec::with_capacity(keyed.len());
    merge_sort_fallible(&mut keyed, &mut scratch, reverse, steps)?;
    Ok(Value::list(keyed.into_iter().map(|(_, v)| v).collect()))
}

fn merge_sort_fallible(
    items: &mut [(Value, Value)],
    scratch: &mut Vec<(Value, Value)>,
    reverse: bool,
    steps: &mut usize,
) -> Result<()> {
    let len = items.len();
    if len <= 1 {
        return Ok(());
    }
    let mid = len / 2;
    merge_sort_fallible(&mut items[..mid], scratch, reverse, steps)?;
    merge_sort_fallible(&mut items[mid..], scratch, reverse, steps)?;
    scratch.clear();
    let (mut i, mut j) = (0, mid);
    while i < mid && j < len {
        let cmp = if reverse {
            order(&items[j].0, &items[i].0, steps)?
        } else {
            order(&items[i].0, &items[j].0, steps)?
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
    value: &Value,
    mut args: Given,
    attribute: bool,
    reject: bool,
    steps: &mut usize,
) -> Result<Value> {
    let path = match (attribute, args.positional.is_empty()) {
        (true, true) => return fail("selectattr needs an attribute"),
        (true, false) => Some(args.positional.remove(0)),
        (false, _) => None,
    };
    let name = if args.positional.is_empty() {
        None
    } else {
        Some(text(args.positional.remove(0), "select")?)
    };
    let mut out = Vec::new();
    for item in value.items()? {
        let subject = path
            .as_ref()
            .map_or_else(|| item.clone(), |path| by_path(&item, path));
        let kept = match &name {
            Some(name) => test(operator_test(name), &subject, &args.positional, steps)?,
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
        let default = named(&mut args, "default");
        for item in value.items()? {
            let found = by_path(&item, &path);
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
    for item in value.items()? {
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
    value: &Value,
    args: Given,
    want: Ordering,
    what: &str,
    steps: &mut usize,
) -> Result<Value> {
    let [cased, attribute] = args.bind(what, ["case_sensitive", "attribute"])?;
    let cased = is_true(cased);
    let mut best: Option<Value> = None;
    for item in value.items()? {
        let better = match &best {
            None => true,
            Some(best) => {
                let by = |v: &Value| key(v, attribute.as_ref(), cased);
                order(&by(&item), &by(best), steps)? == want
            }
        };
        if better {
            best = Some(item);
        }
    }
    Ok(best.unwrap_or_default())
}

fn number_of(value: &Value) -> Option<f64> {
    match value {
        Value::Str(s) => s.trim().parse().ok(),
        other => other.number(),
    }
}

enum JoinPiece<'a> {
    Borrowed(&'a str),
    Shared(Arc<str>),
    Owned(String),
}

impl AsRef<str> for JoinPiece<'_> {
    fn as_ref(&self) -> &str {
        match self {
            Self::Borrowed(s) => s,
            Self::Shared(s) => s,
            Self::Owned(s) => s,
        }
    }
}

pub(super) fn filter(
    machine: &mut Machine<'_>,
    name: &str,
    value: Value,
    args: Given,
) -> Result<Value> {
    machine.enter_call("filters nest too deeply")?;
    let res = filter_inner(machine, name, value, args);
    machine.leave_call();
    res
}

fn filter_inner(machine: &mut Machine<'_>, name: &str, value: Value, args: Given) -> Result<Value> {
    // A filter that reads a string takes the text of any other value.
    let shown = |value: &Value, steps: &mut usize| -> Result<Arc<str>> {
        Ok(match value {
            Value::Str(s) => s.clone(),
            other => other.display_within(steps)?.into(),
        })
    };
    match name {
        "tojson" => Ok(Value::str(
            value.to_json_within(&json_style(args)?, &mut machine.walk_steps)?,
        )),
        "trim" => {
            let [chars] = args.bind(name, ["chars"])?;
            strip(
                &shown(&value, &mut machine.walk_steps)?,
                chars,
                (true, true),
            )
        }
        "string" => Ok(Value::Str(shown(&value, &mut machine.walk_steps)?)),
        "upper" => Ok(Value::str(
            shown(&value, &mut machine.walk_steps)?.to_uppercase(),
        )),
        "lower" => Ok(Value::str(
            shown(&value, &mut machine.walk_steps)?.to_lowercase(),
        )),
        "capitalize" => Ok(Value::str(capitalize(&shown(
            &value,
            &mut machine.walk_steps,
        )?))),
        "title" => {
            let starts = |c: char| is_space(c) || matches!(c, '-' | '(' | '{' | '[' | '<');
            Ok(Value::str(title(
                &shown(&value, &mut machine.walk_steps)?,
                starts,
            )))
        }
        "safe" => Ok(value),
        "escape" | "e" => {
            let s = shown(&value, &mut machine.walk_steps)?;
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
            replace(
                &shown(&value, &mut machine.walk_steps)?,
                &shown(&old, &mut machine.walk_steps)?,
                &shown(&new, &mut machine.walk_steps)?,
                most,
            )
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
            let text = shown(&value, &mut machine.walk_steps)?;
            let mut total = text.len();
            let mut lines = Vec::new();
            for (i, line) in text.split('\n').enumerate() {
                let padded = if i == 0 {
                    first
                } else {
                    blank || !line.is_empty()
                };
                if padded {
                    total = total.saturating_add(pad.len());
                    if total > MAX_OUTPUT {
                        return fail("a text is too long");
                    }
                    lines.push(format!("{pad}{line}"));
                } else {
                    lines.push(line.to_string());
                }
            }
            Ok(Value::str(lines.join("\n")))
        }
        "length" | "count" => match &value {
            Value::Undefined => Ok(Value::Int(0)),
            Value::Str(s) => Ok(count(s.chars().count())),
            Value::List(items) | Value::Tuple(items) => Ok(count(items.len())),
            Value::Dict(pairs) => Ok(count(pairs.len())),
            other => fail(format!("{} has no length", other.kind())),
        },
        "wordcount" => Ok(count(
            shown(&value, &mut machine.walk_steps)?
                .split_whitespace()
                .count(),
        )),
        "default" | "d" => {
            let [default, falsy] = args.bind(name, ["default_value", "boolean"])?;
            let missing = matches!(value, Value::Undefined) || (is_true(falsy) && !value.truthy());
            Ok(if missing {
                default.unwrap_or_else(|| Value::str(""))
            } else {
                value
            })
        }
        "first" => Ok(value.items()?.into_iter().next().unwrap_or_default()),
        "last" => Ok(value.items()?.pop().unwrap_or_default()),
        "list" => Ok(Value::list(value.items()?)),
        "reverse" => {
            let mut items = value.items()?;
            items.reverse();
            Ok(match value {
                Value::Str(_) => Value::str(items.iter().map(Value::display).collect::<String>()),
                _ => Value::list(items),
            })
        }
        "join" => {
            let [separator, attribute] = args.bind(name, ["d", "attribute"])?;
            let separator = separator
                .map(|s| s.display_within(&mut machine.walk_steps))
                .transpose()?
                .unwrap_or_default();
            let items = value.items()?;
            let mut total = separator
                .len()
                .saturating_mul(items.len().saturating_sub(1));
            if total > MAX_OUTPUT {
                return fail("a text is too long");
            }
            let mut parts: Vec<JoinPiece<'_>> = Vec::with_capacity(items.len());
            for item in &items {
                let piece = match (&attribute, item) {
                    (None, Value::Str(s)) => JoinPiece::Borrowed(s),
                    (Some(path), _) => match by_path(item, path) {
                        Value::Str(ref s) => JoinPiece::Shared(s.clone()),
                        other => JoinPiece::Owned(other.display_within(&mut machine.walk_steps)?),
                    },
                    (None, other) => {
                        JoinPiece::Owned(other.display_within(&mut machine.walk_steps)?)
                    }
                };
                total = total.saturating_add(piece.as_ref().len());
                if total > MAX_OUTPUT {
                    return fail("a text is too long");
                }
                parts.push(piece);
            }
            join_bounded(&parts, &separator)
        }
        "items" => match &value {
            Value::Undefined => Ok(Value::list(Vec::new())),
            Value::Dict(pairs) => items(pairs),
            other => fail(format!("items takes a mapping, not {}", other.kind())),
        },
        "dictsort" => {
            let [cased, by, reverse] = args.bind(name, ["case_sensitive", "by", "reverse"])?;
            let Value::Dict(pairs) = &value else {
                return fail(format!("dictsort takes a mapping, not {}", value.kind()));
            };
            let at = i64::from(by.is_some_and(|by| by.as_str() == Some("value")));
            let cased = is_true(cased);
            let all = items(pairs)?.items()?;
            let part = Value::Int(at);
            let by = |pair: &Value| key(pair, Some(&part), cased);
            sorted(all, by, is_true(reverse), &mut machine.walk_steps)
        }
        "sort" => {
            let names = ["reverse", "case_sensitive", "attribute"];
            let [reverse, cased, attribute] = args.bind(name, names)?;
            let cased = is_true(cased);
            sorted(
                value.items()?,
                |item| key(item, attribute.as_ref(), cased),
                is_true(reverse),
                &mut machine.walk_steps,
            )
        }
        "unique" => {
            let [cased, attribute] = args.bind(name, ["case_sensitive", "attribute"])?;
            let cased = is_true(cased);
            let (mut seen, mut out): (Vec<Value>, Vec<Value>) = (Vec::new(), Vec::new());
            for item in value.items()? {
                let k = key(&item, attribute.as_ref(), cased);
                let mut duplicate = false;
                for s in &seen {
                    if s.equals_checked(&k, &mut machine.walk_steps)? {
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
        "select" => select(&value, args, false, false, &mut machine.walk_steps),
        "reject" => select(&value, args, false, true, &mut machine.walk_steps),
        "selectattr" => select(&value, args, true, false, &mut machine.walk_steps),
        "rejectattr" => select(&value, args, true, true, &mut machine.walk_steps),
        "max" => extreme(
            &value,
            args,
            Ordering::Greater,
            name,
            &mut machine.walk_steps,
        ),
        "min" => extreme(&value, args, Ordering::Less, name, &mut machine.walk_steps),
        "sum" => {
            let [attribute, start] = args.bind(name, ["attribute", "start"])?;
            let mut total = start.unwrap_or(Value::Int(0));
            for item in value.items()? {
                let item = match &attribute {
                    Some(path) if !matches!(path, Value::None) => by_path(&item, path),
                    _ => item,
                };
                total = binary(Binary::Add, &total, &item, &mut machine.walk_steps)?;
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
