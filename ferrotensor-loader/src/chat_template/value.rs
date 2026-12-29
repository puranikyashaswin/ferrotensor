//! The values a chat template works with, and how Python prints them.

use super::eval::{
    compared_text, copied_text, passed_names, step, take, written_text, MADE_STEPS, MAX_COLLECTION,
};
use super::parse::Macro;
use super::TemplateError;
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::sync::{Arc, Mutex, PoisonError};

/// Maximum nesting depth when comparing, formatting, or serializing values.
pub(super) const MAX_VALUE_DEPTH: usize = 64;

/// Maximum runtime container nesting depth when building values in templates.
pub(super) const MAX_NESTING: usize = 256;

/// Maximum byte length of a single rendered `repr` or JSON string.
pub(super) const MAX_VALUE_TEXT: usize = 256 << 20;

/// A value of a template: what a request or a configuration gives it, or what
/// the template computes.
///
/// Objects keep the order of their keys, as Python dicts do, because templates
/// print tool specifications in that order. A request is read into it with
/// `serde`, which keeps the order of the text.
#[derive(Clone, Default)]
pub enum Value {
    /// A name or a key that does not exist. It prints as nothing.
    #[default]
    Undefined,
    /// `none`
    None,
    /// `true` or `false`
    Bool(bool),
    /// A whole number.
    Int(i64),
    /// A number with a fraction, or one beyond 64 bits.
    Float(f64),
    /// Text.
    Str(Arc<str>),
    /// A list.
    List(Arc<Vec<Value>>),
    /// A tuple, a list that prints with round brackets.
    Tuple(Arc<Vec<Value>>),
    /// An object, in the order of its keys.
    Dict(Arc<Pairs>),
    /// A `namespace(...)`, whose attributes a template sets.
    #[doc(hidden)]
    Namespace(Namespace),
    /// A macro, or a function of the environment.
    #[doc(hidden)]
    Callable(Callable),
}

/// Values by name, in the order they were added.
pub(super) type Pairs = Vec<(Arc<str>, Value)>;

/// Puts each of `new` at the end of `out`, or in the place of the first pair of
/// its key.
pub(super) fn put_pairs(out: &mut Pairs, new: Pairs) {
    // A few keys are searched for, more are looked up in a map.
    let mapped = new.len() > 4;
    let mut places = HashMap::new();
    if mapped {
        for (at, (key, _)) in out.iter().enumerate() {
            places.entry(key.clone()).or_insert(at);
        }
    }
    for (key, value) in new {
        let found = if mapped {
            places.get(&key).copied()
        } else {
            out.iter().position(|(k, _)| *k == key)
        };
        match found {
            Some(at) => out[at].1 = value,
            None => {
                if mapped {
                    places.insert(key.clone(), out.len());
                }
                out.push((key, value));
            }
        }
    }
}

/// The attributes of a `namespace(...)`, shared by every copy of the value.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Namespace(pub(super) Arc<Mutex<Pairs>>);

/// What a template can call.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum Callable {
    /// A macro of the template.
    Macro(Arc<Macro>),
    /// A function of the environment, by name.
    Function(&'static str),
    /// A method of a value, such as `items` of an object.
    Method(Arc<Value>, Arc<str>),
}

fn drain_unique_children(value: &mut Value, stack: &mut Vec<Value>) {
    match value {
        Value::List(arc) | Value::Tuple(arc) => {
            if let Some(items) = Arc::get_mut(arc) {
                stack.append(items);
            }
        }
        Value::Dict(arc) => {
            if let Some(pairs) = Arc::get_mut(arc) {
                stack.extend(pairs.drain(..).map(|(_, v)| v));
            }
        }
        Value::Namespace(ns) => {
            if let Some(mutex) = Arc::get_mut(&mut ns.0) {
                let pairs = mutex.get_mut().unwrap_or_else(PoisonError::into_inner);
                stack.extend(pairs.drain(..).map(|(_, v)| v));
            }
        }
        Value::Callable(Callable::Method(arc, _)) => {
            if let Some(inner) = Arc::get_mut(arc) {
                stack.push(std::mem::take(inner));
            }
        }
        _ => {}
    }
}

impl Drop for Value {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        drain_unique_children(self, &mut stack);
        while let Some(mut child) = stack.pop() {
            drain_unique_children(&mut child, &mut stack);
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_debug(f, 0)
    }
}

impl Value {
    fn fmt_debug(&self, f: &mut fmt::Formatter<'_>, depth: usize) -> fmt::Result {
        if depth > MAX_VALUE_DEPTH {
            return f.write_str("...");
        }
        match self {
            Self::Undefined => f.write_str("Undefined"),
            Self::None => f.write_str("None"),
            Self::Bool(b) => f.debug_tuple("Bool").field(b).finish(),
            Self::Int(n) => f.debug_tuple("Int").field(n).finish(),
            Self::Float(x) => f.debug_tuple("Float").field(x).finish(),
            Self::Str(s) => f.debug_tuple("Str").field(s).finish(),
            Self::List(items) => {
                f.write_str("List([")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    item.fmt_debug(f, depth + 1)?;
                }
                f.write_str("])")
            }
            Self::Tuple(items) => {
                f.write_str("Tuple([")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    item.fmt_debug(f, depth + 1)?;
                }
                f.write_str("])")
            }
            Self::Dict(pairs) => {
                f.write_str("Dict({")?;
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    fmt::Debug::fmt(k, f)?;
                    f.write_str(": ")?;
                    v.fmt_debug(f, depth + 1)?;
                }
                f.write_str("})")
            }
            Self::Namespace(_) => f.write_str("Namespace(..)"),
            Self::Callable(Callable::Macro(m)) => f.debug_tuple("Macro").field(&m.name).finish(),
            Self::Callable(Callable::Function(name)) => {
                f.debug_tuple("Function").field(name).finish()
            }
            Self::Callable(Callable::Method(inner, name)) => {
                f.write_str("Method(")?;
                inner.fmt_debug(f, depth + 1)?;
                f.write_str(", ")?;
                fmt::Debug::fmt(name, f)?;
                f.write_str(")")
            }
        }
    }
}

/// The value of `name` among `pairs`, taking the steps for those passed over.
pub(super) fn find<'a>(
    pairs: &'a [(Arc<str>, Value)],
    name: &str,
    steps: &mut usize,
) -> super::eval::Result<Option<&'a Value>> {
    let at = pairs.iter().position(|(k, _)| &**k == name);
    passed_names(steps, at.unwrap_or(pairs.len()), name)?;
    Ok(at.map(|at| &pairs[at].1))
}

/// Whether a walk has something to look for inside `value`.
fn holds_values(value: &Value) -> bool {
    matches!(
        value,
        Value::List(_)
            | Value::Tuple(_)
            | Value::Dict(_)
            | Value::Namespace(_)
            | Value::Callable(Callable::Method(..))
    )
}

fn subtree_height(
    value: &Value,
    depth: usize,
    ancestors: &mut HashSet<usize>,
    memo: &mut HashMap<usize, (usize, bool)>,
    steps: &mut usize,
) -> Result<(usize, bool), TemplateError> {
    if depth > MAX_NESTING {
        return Err(TemplateError::new("a value nests too deeply"));
    }
    let ptr = match value {
        Value::List(arc) | Value::Tuple(arc) => Arc::as_ptr(arc) as usize,
        Value::Dict(arc) => Arc::as_ptr(arc) as usize,
        Value::Namespace(ns) => Arc::as_ptr(&ns.0) as usize,
        Value::Callable(Callable::Method(arc, _)) => Arc::as_ptr(arc) as usize,
        _ => return Ok((0, false)),
    };
    if ancestors.contains(&ptr) {
        return Err(TemplateError::new("a value nests too deeply"));
    }
    if let Some(&(cached, has_ns)) = memo.get(&ptr) {
        step(steps)?;
        if depth.saturating_add(cached) > MAX_NESTING {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        return Ok((cached, has_ns));
    }
    // A step for the container and one for each 8 values in it, as most are
    // passed over at once.
    let len = match value {
        Value::List(arc) | Value::Tuple(arc) => arc.len(),
        Value::Dict(arc) => arc.len(),
        Value::Namespace(ns) => ns.0.lock().unwrap_or_else(PoisonError::into_inner).len(),
        _ => 1,
    };
    take(steps, 1 + len / 8)?;
    // A few values with none inside are one level high, and quicker to look at
    // again than to remember.
    let flat = len <= 8
        && match value {
            Value::List(arc) | Value::Tuple(arc) => !arc.iter().any(holds_values),
            Value::Dict(arc) => !arc.iter().any(|(_, v)| holds_values(v)),
            _ => false,
        };
    if flat {
        if depth >= MAX_NESTING {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        return Ok((1, false));
    }
    ancestors.insert(ptr);
    let res = (|| -> Result<(usize, bool), TemplateError> {
        let mut max_child = 0usize;
        let mut has_ns = matches!(value, Value::Namespace(_));
        match value {
            Value::List(arc) | Value::Tuple(arc) => {
                for item in arc.iter().filter(|v| holds_values(v)) {
                    let (h, ns) = subtree_height(item, depth + 1, ancestors, memo, steps)?;
                    max_child = max_child.max(h);
                    has_ns |= ns;
                }
            }
            Value::Dict(arc) => {
                for (_, item) in arc.iter().filter(|(_, v)| holds_values(v)) {
                    let (h, ns) = subtree_height(item, depth + 1, ancestors, memo, steps)?;
                    max_child = max_child.max(h);
                    has_ns |= ns;
                }
            }
            Value::Namespace(ns) => {
                let values: Vec<Value> = {
                    let guard = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                    guard.iter().map(|(_, v)| v.clone()).collect()
                };
                for item in &values {
                    let (h, child_ns) = subtree_height(item, depth + 1, ancestors, memo, steps)?;
                    max_child = max_child.max(h);
                    has_ns |= child_ns;
                }
            }
            Value::Callable(Callable::Method(arc, _)) => {
                let (h, child_ns) = subtree_height(arc, depth + 1, ancestors, memo, steps)?;
                max_child = max_child.max(h);
                has_ns |= child_ns;
            }
            _ => {}
        }
        let height = 1 + max_child;
        if depth.saturating_add(height) > MAX_NESTING {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        Ok((height, has_ns))
    })();
    ancestors.remove(&ptr);
    let result = res?;
    memo.insert(ptr, result);
    Ok(result)
}

impl Value {
    /// Text.
    #[must_use]
    pub fn str(text: impl AsRef<str>) -> Self {
        Self::Str(Arc::from(text.as_ref()))
    }

    /// A list.
    #[must_use]
    pub fn list(items: Vec<Value>) -> Self {
        Self::List(Arc::new(items))
    }

    /// An object with `pairs` in their order; a later value of a key replaces an
    /// earlier one, in the earlier one's place.
    #[must_use]
    pub fn dict<K: AsRef<str>>(pairs: impl IntoIterator<Item = (K, Value)>) -> Self {
        let new = pairs
            .into_iter()
            .map(|(key, value)| (Arc::from(key.as_ref()), value));
        let mut out = Pairs::new();
        put_pairs(&mut out, new.collect());
        Self::Dict(Arc::new(out))
    }

    /// [`Self::get`], taking the steps for the pairs it passes over.
    pub(super) fn get_within(
        &self,
        key: &str,
        steps: &mut usize,
    ) -> super::eval::Result<Option<&Value>> {
        match self {
            Self::Dict(pairs) => find(pairs, key, steps),
            _ => Ok(None),
        }
    }

    /// The value of `key` when this is an object that has it.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Dict(pairs) => pairs.iter().find(|(k, _)| &**k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The text of a string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    /// A tuple.
    pub(super) fn tuple(items: Vec<Value>) -> Self {
        Self::Tuple(Arc::new(items))
    }

    /// The items of a list or a tuple.
    #[must_use]
    pub fn as_list(&self) -> Option<&[Value]> {
        match self {
            Self::List(items) | Self::Tuple(items) => Some(items),
            _ => None,
        }
    }

    /// Whether an `if` takes the value for true.
    #[must_use]
    pub fn truthy(&self) -> bool {
        match self {
            Self::Undefined | Self::None => false,
            Self::Bool(b) => *b,
            Self::Int(n) => *n != 0,
            Self::Float(x) => *x != 0.0,
            Self::Str(s) => !s.is_empty(),
            Self::List(items) | Self::Tuple(items) => !items.is_empty(),
            Self::Dict(pairs) => !pairs.is_empty(),
            Self::Namespace(_) | Self::Callable(_) => true,
        }
    }

    /// The name of the value's type in a message.
    pub(super) fn kind(&self) -> &'static str {
        match self {
            Self::Undefined => "an undefined value",
            Self::None => "none",
            Self::Bool(_) => "a boolean",
            Self::Int(_) | Self::Float(_) => "a number",
            Self::Str(_) => "a string",
            Self::List(_) => "a list",
            Self::Tuple(_) => "a tuple",
            Self::Dict(_) => "a mapping",
            Self::Namespace(_) => "a namespace",
            Self::Callable(_) => "a function",
        }
    }

    /// The number of a value, with a boolean as 0 or 1.
    pub(super) fn number(&self) -> Option<f64> {
        match self {
            Self::Bool(b) => Some(f64::from(u8::from(*b))),
            Self::Int(n) => Some(*n as f64),
            Self::Float(x) => Some(*x),
            _ => None,
        }
    }

    /// The whole number of a value, with a boolean as 0 or 1.
    pub(super) fn integer(&self) -> Option<i64> {
        match self {
            Self::Bool(b) => Some(i64::from(*b)),
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    /// Whether the two are equal, failing if container nesting exceeds
    /// [`MAX_VALUE_DEPTH`]. Each pair of values it visits takes one of `steps`,
    /// and long text takes more: shared lists make a walk exponential in the
    /// size of the value.
    pub(super) fn equals_checked(
        &self,
        other: &Value,
        steps: &mut usize,
    ) -> Result<bool, TemplateError> {
        self.equals_at(other, 0, steps)
    }

    fn equals_at(
        &self,
        other: &Value,
        depth: usize,
        steps: &mut usize,
    ) -> Result<bool, TemplateError> {
        step(steps)?;
        if depth > MAX_VALUE_DEPTH {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        Ok(match (self, other) {
            (Self::Undefined, Self::Undefined) | (Self::None, Self::None) => true,
            (Self::Str(a), Self::Str(b)) => {
                // Only two texts of one length are read, and not one with itself.
                if a.len() == b.len() && !Arc::ptr_eq(a, b) {
                    compared_text(steps, a.len());
                }
                a == b
            }
            (Self::List(a), Self::List(b)) | (Self::Tuple(a), Self::Tuple(b)) => {
                if a.len() != b.len() {
                    return Ok(false);
                }
                for (a, b) in a.iter().zip(&**b) {
                    if !a.equals_at(b, depth + 1, steps)? {
                        return Ok(false);
                    }
                }
                true
            }
            (Self::Dict(a), Self::Dict(b)) => {
                if a.len() != b.len() {
                    return Ok(false);
                }
                for (i, (k, v)) in a.iter().enumerate() {
                    compared_text(steps, k.len());
                    // Keys in one order need no search, and a search costs what
                    // it passes over.
                    let w = match b.get(i) {
                        Some((key, w)) if key == k => w,
                        _ => {
                            let Some(at) = b.iter().position(|(key, _)| key == k) else {
                                return Ok(false);
                            };
                            *steps = steps.saturating_sub(at);
                            compared_text(steps, k.len().saturating_mul(at));
                            &b[at].1
                        }
                    };
                    if !v.equals_at(w, depth + 1, steps)? {
                        return Ok(false);
                    }
                }
                true
            }
            (Self::Namespace(a), Self::Namespace(b)) => Arc::ptr_eq(&a.0, &b.0),
            _ => match (self.integer(), other.integer()) {
                (Some(a), Some(b)) => a == b,
                _ => matches!((self.number(), other.number()), (Some(a), Some(b)) if a == b),
            },
        })
    }

    /// Checks that container nesting stays within [`MAX_NESTING`] and holds no
    /// namespace cycle (optionally treating `forbid_ns` as an enclosing
    /// namespace being assigned into). Returns whether the subtree contains
    /// any namespace. The walk takes `steps` for what it passes.
    pub(super) fn check_nesting(
        &self,
        forbid_ns: Option<usize>,
        steps: &mut usize,
    ) -> Result<bool, TemplateError> {
        let mut ancestors = HashSet::new();
        let mut memo = HashMap::new();
        let base_depth = if let Some(ptr) = forbid_ns {
            ancestors.insert(ptr);
            1
        } else {
            0
        };
        let (height, has_ns) = subtree_height(self, base_depth, &mut ancestors, &mut memo, steps)?;
        if base_depth.saturating_add(height) > MAX_NESTING {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        Ok(has_ns)
    }

    /// Checks all tracked namespaces with one shared memo table so bottom-up
    /// namespace chaining cannot exceed [`MAX_NESTING`] or form cycles.
    pub(super) fn check_namespaces(
        namespaces: &[Namespace],
        steps: &mut usize,
    ) -> Result<(), TemplateError> {
        let mut ancestors = HashSet::new();
        let mut memo = HashMap::new();
        for ns in namespaces {
            let ptr = Arc::as_ptr(&ns.0) as usize;
            if memo.contains_key(&ptr) {
                continue;
            }
            let ns = Self::Namespace(ns.clone());
            let (height, _) = subtree_height(&ns, 0, &mut ancestors, &mut memo, steps)?;
            if height > MAX_NESTING {
                return Err(TemplateError::new("a value nests too deeply"));
            }
        }
        Ok(())
    }

    /// The items a loop runs over: those of a list, the keys of an object, the
    /// characters of a string, and none of an undefined value. Those of a list
    /// are shared; the others are made, and take `steps`.
    pub(super) fn items(&self, steps: &mut usize) -> Result<Arc<Vec<Value>>, TemplateError> {
        match self {
            Self::Undefined => Ok(Arc::default()),
            Self::List(items) | Self::Tuple(items) => {
                if items.len() > MAX_COLLECTION {
                    return Err(TemplateError::new("a list is too long"));
                }
                Ok(items.clone())
            }
            Self::Dict(pairs) => {
                if pairs.len() > MAX_COLLECTION {
                    return Err(TemplateError::new("a mapping is too long"));
                }
                take(steps, pairs.len())?;
                Ok(Arc::new(
                    pairs.iter().map(|(k, _)| Self::Str(k.clone())).collect(),
                ))
            }
            Self::Str(s) => {
                if s.len() / 4 > MAX_COLLECTION
                    || s.chars().take(MAX_COLLECTION + 1).count() > MAX_COLLECTION
                {
                    return Err(TemplateError::new("a text is too long to iterate over"));
                }
                take(steps, s.chars().count() * MADE_STEPS)?;
                let mut one = [0_u8; 4];
                Ok(Arc::new(
                    s.chars()
                        .map(|c| Self::str(c.encode_utf8(&mut one)))
                        .collect(),
                ))
            }
            other => Err(TemplateError::new(format!(
                "{} cannot be iterated over",
                other.kind()
            ))),
        }
    }

    /// The text of `{{ value }}`, which is Python's `str(value)`.
    #[must_use]
    pub fn display(&self) -> String {
        // Outside a render there is no step limit, so this cannot fail.
        self.display_within(&mut { usize::MAX }).unwrap_or_default()
    }

    /// [`display`](Self::display), taking one of `steps` for each value printed
    /// and more for long text.
    pub(super) fn display_within(&self, steps: &mut usize) -> Result<String, TemplateError> {
        Ok(match self {
            Self::Str(s) => {
                copied_text(steps, s.len())?;
                s.to_string()
            }
            other => {
                let mut out = String::new();
                other.repr(&mut out, 0, steps)?;
                out
            }
        })
    }

    /// Appends what Python's `repr` gives, bounded by [`MAX_VALUE_DEPTH`] and
    /// [`MAX_VALUE_TEXT`].
    fn repr(&self, out: &mut String, depth: usize, steps: &mut usize) -> Result<(), TemplateError> {
        step(steps)?;
        if out.len() > MAX_VALUE_TEXT {
            return Err(TemplateError::new("the template prints too much text"));
        }
        if depth > MAX_VALUE_DEPTH {
            out.push_str("...");
            return Ok(());
        }
        match self {
            Self::Undefined => {}
            Self::None => out.push_str("None"),
            Self::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Float(x) => out.push_str(&python_float(*x)),
            Self::Str(s) => {
                let start = out.len();
                repr_str(s, out);
                written_text(steps, out.len() - start);
            }
            Self::List(items) | Self::Tuple(items) => {
                let tuple = matches!(self, Self::Tuple(_));
                out.push(if tuple { '(' } else { '[' });
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.repr(out, depth + 1, steps)?;
                }
                out.push_str(match (tuple, items.len()) {
                    (true, 1) => ",)",
                    (true, _) => ")",
                    (false, _) => "]",
                });
            }
            Self::Dict(pairs) => {
                out.push('{');
                for (i, (key, value)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let start = out.len();
                    repr_str(key, out);
                    out.push_str(": ");
                    written_text(steps, out.len() - start);
                    value.repr(out, depth + 1, steps)?;
                }
                out.push('}');
            }
            Self::Namespace(_) => out.push_str("<Namespace>"),
            Self::Callable(_) => out.push_str("<function>"),
        }
        Ok(())
    }

    /// The JSON text of the value, as `json.dumps` of Python writes it.
    ///
    /// # Errors
    /// A [`TemplateError`] for a value JSON does not have, such as an undefined
    /// one.
    pub fn to_json(&self, style: &JsonStyle) -> Result<String, TemplateError> {
        self.to_json_within(style, &mut { usize::MAX })
    }

    /// [`to_json`](Self::to_json), taking one of `steps` for each value written
    /// and more for long text.
    pub(super) fn to_json_within(
        &self,
        style: &JsonStyle,
        steps: &mut usize,
    ) -> Result<String, TemplateError> {
        let mut out = String::new();
        self.write_json(style, 0, &mut out, steps)?;
        Ok(out)
    }

    fn write_json(
        &self,
        style: &JsonStyle,
        depth: usize,
        out: &mut String,
        steps: &mut usize,
    ) -> Result<(), TemplateError> {
        step(steps)?;
        if depth > MAX_VALUE_DEPTH {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        if out.len() > MAX_VALUE_TEXT {
            return Err(TemplateError::new("the JSON text is too long"));
        }
        let line = |out: &mut String, depth: usize, steps: &mut usize| {
            if let Some(indent) = &style.indent {
                out.push('\n');
                for _ in 0..depth {
                    out.push_str(indent);
                }
                written_text(steps, indent.len() * depth);
            }
        };
        match self {
            Self::None => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Float(x) if x.is_nan() => out.push_str("NaN"),
            Self::Float(x) if x.is_infinite() => {
                out.push_str(if *x > 0.0 { "Infinity" } else { "-Infinity" });
            }
            Self::Float(x) => out.push_str(&python_float(*x)),
            Self::Str(s) => {
                let start = out.len();
                write_json_str(s, style.ascii, out)?;
                written_text(steps, out.len() - start);
            }
            Self::List(items) | Self::Tuple(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(&style.item);
                    }
                    line(out, depth + 1, steps);
                    item.write_json(style, depth + 1, out, steps)?;
                }
                if !items.is_empty() {
                    line(out, depth, steps);
                }
                out.push(']');
            }
            Self::Dict(pairs) => {
                out.push('{');
                let mut order: Vec<&(Arc<str>, Value)> = pairs.iter().collect();
                if style.sort_keys {
                    order.sort_by(|a, b| a.0.cmp(&b.0));
                }
                for (i, (key, value)) in order.into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(&style.item);
                    }
                    line(out, depth + 1, steps);
                    let start = out.len();
                    write_json_str(key, style.ascii, out)?;
                    written_text(steps, out.len() - start);
                    out.push_str(&style.key);
                    value.write_json(style, depth + 1, out, steps)?;
                }
                if !pairs.is_empty() {
                    line(out, depth, steps);
                }
                out.push('}');
            }
            Self::Undefined | Self::Namespace(_) | Self::Callable(_) => {
                return Err(TemplateError::new(format!(
                    "{} has no JSON form",
                    self.kind()
                )))
            }
        }
        Ok(())
    }
}

impl From<&str> for Value {
    fn from(text: &str) -> Self {
        Self::str(text)
    }
}

impl From<bool> for Value {
    fn from(b: bool) -> Self {
        Self::Bool(b)
    }
}

/// How [`Value::to_json`] writes: the arguments of `json.dumps`.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonStyle {
    /// Between two items.
    pub item: String,
    /// Between a key and its value.
    pub key: String,
    /// What a level of depth is indented by, on lines of their own; `None` for
    /// one line.
    pub indent: Option<String>,
    /// Whether the keys of an object are sorted.
    pub sort_keys: bool,
    /// Whether characters beyond ASCII are escaped.
    pub ascii: bool,
}

impl Default for JsonStyle {
    /// `json.dumps(value, ensure_ascii=False)`.
    fn default() -> Self {
        Self {
            item: ", ".into(),
            key: ": ".into(),
            indent: None,
            sort_keys: false,
            ascii: false,
        }
    }
}

fn write_json_str(text: &str, ascii: bool, out: &mut String) -> Result<(), TemplateError> {
    out.push('"');
    for c in text.chars() {
        if out.len() > MAX_VALUE_TEXT {
            return Err(TemplateError::new("the JSON text is too long"));
        }
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if u32::from(c) < 0x20 || (ascii && !c.is_ascii()) => {
                let mut units = [0_u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    if out.len() > MAX_VALUE_TEXT {
        return Err(TemplateError::new("the JSON text is too long"));
    }
    Ok(())
}

/// Python's `repr` of a string: single quotes, or double ones around a text that
/// has single quotes and no double ones.
fn repr_str(text: &str, out: &mut String) {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in text.chars() {
        if out.len() > MAX_VALUE_TEXT {
            break;
        }
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if u32::from(c) < 0x20 || c == '\u{7f}' => {
                let _ = write!(out, "\\x{:02x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
}

/// A float as Python's `repr` writes it: the shortest digits that read back as
/// the same number, with an exponent below 1e-4 and from 1e16 on.
pub(super) fn python_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let scientific = format!("{x:e}");
    let (digits, power) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let power: i32 = power.parse().unwrap_or(0);
    if (-4..16).contains(&power) || x == 0.0 {
        let text = format!("{x}");
        return if text.contains('.') {
            text
        } else {
            text + ".0"
        };
    }
    let sign = if power < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", power.abs())
}

struct ValueVisitor;

impl<'de> Visitor<'de> for ValueVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::None)
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Int(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Value, E> {
        Ok(i64::try_from(v).map_or(Value::Float(v as f64), Value::Int))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        Ok(Value::Float(v))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
        Ok(Value::str(v))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(Value::list(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut pairs: Vec<(String, Value)> = Vec::new();
        while let Some(pair) = map.next_entry()? {
            pairs.push(pair);
        }
        Ok(Value::dict(pairs))
    }
}

impl<'de> Deserialize<'de> for Value {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ValueVisitor)
    }
}
