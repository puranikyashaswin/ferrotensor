//! The values a chat template works with, and how Python prints them.

use super::eval::{alloc_work, Steps, MAX_COLLECTION, STEP};
use super::parse::Macro;
use super::TemplateError;
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, Weak};

/// Work units charged per node visited during container nesting walks.
const VISIT_WORK: usize = 8;

pub(super) const VALUE_TAG_SEQ: u8 = 1;
pub(super) const VALUE_TAG_DICT: u8 = 2;
pub(super) const VALUE_TAG_STR: u8 = 3;
pub(super) const VALUE_TAG_NS: u8 = 4;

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

static EMPTY_SEQ: LazyLock<Arc<Vec<Value>>> = LazyLock::new(|| Arc::new(Vec::new()));
static EMPTY_PAIRS: LazyLock<Arc<Pairs>> = LazyLock::new(|| Arc::new(Pairs::new()));
static EMPTY_NS: LazyLock<Arc<Mutex<Pairs>>> = LazyLock::new(|| Arc::new(Mutex::new(Pairs::new())));
static EMPTY_VAL: LazyLock<Arc<Value>> = LazyLock::new(|| Arc::new(Value::Undefined));

thread_local! {
    static VALUE_DROPPING: Cell<bool> = const { Cell::new(false) };
    static VALUE_DROP_QUEUE: RefCell<Vec<Value>> = const { RefCell::new(Vec::new()) };
}

struct DropGuard;

impl Drop for DropGuard {
    fn drop(&mut self) {
        VALUE_DROPPING.with(|flag| flag.set(false));
    }
}

fn has_unique_children(value: &Value) -> bool {
    match value {
        Value::List(arc) | Value::Tuple(arc) => Arc::strong_count(arc) == 1 && !arc.is_empty(),
        Value::Dict(arc) => Arc::strong_count(arc) == 1 && !arc.is_empty(),
        Value::Namespace(ns) => Arc::strong_count(&ns.0) == 1,
        Value::Callable(Callable::Method(arc, _)) => {
            Arc::strong_count(arc) == 1 && !matches!(&**arc, Value::Undefined)
        }
        _ => false,
    }
}

/// Drains a uniquely owned container's children into `stack`. When a `Weak`
/// reference prevents `Arc::get_mut`, drops the `Arc` directly while
/// `VALUE_DROPPING` is set so nested child `Value::drop` calls enqueue onto
/// `VALUE_DROP_QUEUE` instead of recursing down the call stack.
fn drain_unique_children(value: &mut Value, stack: &mut Vec<Value>) {
    match value {
        Value::List(arc) | Value::Tuple(arc) => {
            if let Some(items) = Arc::get_mut(arc) {
                stack.append(items);
            } else if Arc::strong_count(arc) == 1 && !arc.is_empty() {
                drop(std::mem::replace(arc, Arc::clone(&EMPTY_SEQ)));
            }
        }
        Value::Dict(arc) => {
            if let Some(pairs) = Arc::get_mut(arc) {
                stack.extend(pairs.drain(..).map(|(_, v)| v));
            } else if Arc::strong_count(arc) == 1 && !arc.is_empty() {
                drop(std::mem::replace(arc, Arc::clone(&EMPTY_PAIRS)));
            }
        }
        Value::Namespace(ns) => {
            if let Some(mutex) = Arc::get_mut(&mut ns.0) {
                let pairs = mutex.get_mut().unwrap_or_else(PoisonError::into_inner);
                stack.extend(pairs.drain(..).map(|(_, v)| v));
                drop(std::mem::replace(&mut ns.0, Arc::clone(&EMPTY_NS)));
            } else if Arc::strong_count(&ns.0) == 1 {
                drop(std::mem::replace(&mut ns.0, Arc::clone(&EMPTY_NS)));
            }
        }
        Value::Callable(Callable::Method(arc, _)) => {
            if let Some(inner) = Arc::get_mut(arc) {
                stack.push(std::mem::take(inner));
            } else if Arc::strong_count(arc) == 1 {
                drop(std::mem::replace(arc, Arc::clone(&EMPTY_VAL)));
            }
        }
        _ => {}
    }
}

impl Drop for Value {
    fn drop(&mut self) {
        if !has_unique_children(self) {
            return;
        }
        let already_dropping = VALUE_DROPPING.with(|flag| {
            if flag.get() {
                true
            } else {
                flag.set(true);
                false
            }
        });
        if already_dropping {
            let moved = std::mem::take(self);
            VALUE_DROP_QUEUE.with(|q| q.borrow_mut().push(moved));
            return;
        }
        let _guard = DropGuard;
        let mut stack = Vec::new();
        drain_unique_children(self, &mut stack);
        loop {
            while let Some(mut child) = stack.pop() {
                drain_unique_children(&mut child, &mut stack);
            }
            let more = VALUE_DROP_QUEUE.with(|q| {
                let mut q = q.borrow_mut();
                if q.is_empty() {
                    false
                } else {
                    stack.append(&mut *q);
                    true
                }
            });
            if !more {
                break;
            }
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

fn subtree_height(
    value: &Value,
    depth: usize,
    ancestors: &mut HashSet<usize>,
    memo: &mut HashMap<usize, (usize, bool)>,
    steps: &mut Steps,
    clean_height: &impl Fn(u8, usize) -> Option<u16>,
) -> Result<(usize, bool), TemplateError> {
    steps.charge(VISIT_WORK)?;
    if depth > MAX_NESTING {
        return Err(TemplateError::new("a value nests too deeply"));
    }
    let (tag, ptr) = match value {
        Value::List(arc) | Value::Tuple(arc) => (VALUE_TAG_SEQ, Arc::as_ptr(arc) as usize),
        Value::Dict(arc) => (VALUE_TAG_DICT, Arc::as_ptr(arc) as usize),
        Value::Namespace(ns) => (VALUE_TAG_NS, Arc::as_ptr(&ns.0) as usize),
        Value::Callable(Callable::Method(arc, _)) => (0, Arc::as_ptr(arc) as usize),
        _ => return Ok((0, false)),
    };
    if let Some(h) = clean_height(tag, ptr) {
        let h = usize::from(h);
        if depth.saturating_add(h) > MAX_NESTING {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        return Ok((h, false));
    }
    if ancestors.contains(&ptr) {
        return Err(TemplateError::new("a value nests too deeply"));
    }
    if let Some(&(cached, has_ns)) = memo.get(&ptr) {
        if depth.saturating_add(cached) > MAX_NESTING {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        return Ok((cached, has_ns));
    }
    ancestors.insert(ptr);
    let res = (|| -> Result<(usize, bool), TemplateError> {
        let mut max_child = 0usize;
        let mut has_ns = matches!(value, Value::Namespace(_));
        match value {
            Value::List(arc) | Value::Tuple(arc) => {
                for item in arc.iter() {
                    let (h, ns) =
                        subtree_height(item, depth + 1, ancestors, memo, steps, clean_height)?;
                    max_child = max_child.max(h);
                    has_ns |= ns;
                }
            }
            Value::Dict(arc) => {
                for (_, item) in arc.iter() {
                    let (h, ns) =
                        subtree_height(item, depth + 1, ancestors, memo, steps, clean_height)?;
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
                    let (h, child_ns) =
                        subtree_height(item, depth + 1, ancestors, memo, steps, clean_height)?;
                    max_child = max_child.max(h);
                    has_ns |= child_ns;
                }
            }
            Value::Callable(Callable::Method(arc, _)) => {
                let (h, child_ns) =
                    subtree_height(arc, depth + 1, ancestors, memo, steps, clean_height)?;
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
        let mut out = Pairs::new();
        for (key, value) in pairs {
            let key = key.as_ref();
            match out.iter_mut().find(|(k, _)| &**k == key) {
                Some(slot) => slot.1 = value,
                None => out.push((Arc::from(key), value)),
            }
        }
        Self::Dict(Arc::new(out))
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
    /// [`MAX_VALUE_DEPTH`] or the render's work budget runs out.
    pub(super) fn equals_checked(
        &self,
        other: &Value,
        steps: &mut Steps,
    ) -> Result<bool, TemplateError> {
        self.equals_at(other, 0, steps)
    }

    fn equals_at(
        &self,
        other: &Value,
        depth: usize,
        steps: &mut Steps,
    ) -> Result<bool, TemplateError> {
        steps.charge(STEP)?;
        if depth > MAX_VALUE_DEPTH {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        Ok(match (self, other) {
            (Self::Undefined, Self::Undefined) | (Self::None, Self::None) => true,
            (Self::Str(a), Self::Str(b)) => {
                if Arc::ptr_eq(a, b) {
                    return Ok(true);
                }
                steps.charge(a.len().min(b.len()) / 16)?;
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
                steps.charge(a.len().saturating_mul(b.len()).saturating_mul(STEP))?;
                for (k, v) in a.iter() {
                    let mut found = None;
                    for (bk, bv) in b.iter() {
                        if Arc::ptr_eq(k, bk) {
                            found = Some(bv);
                            break;
                        }
                        steps.charge(k.len().min(bk.len()) / 16)?;
                        if k == bk {
                            found = Some(bv);
                            break;
                        }
                    }
                    let Some(w) = found else {
                        return Ok(false);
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
    /// namespace being assigned into). Returns `(height, has_namespace)`.
    pub(super) fn check_nesting(
        &self,
        forbid_ns: Option<usize>,
        steps: &mut Steps,
        clean_height: impl Fn(u8, usize) -> Option<u16>,
    ) -> Result<(usize, bool), TemplateError> {
        let mut ancestors = HashSet::new();
        let mut memo = HashMap::new();
        let base_depth = if let Some(ptr) = forbid_ns {
            ancestors.insert(ptr);
            1
        } else {
            0
        };
        subtree_height(
            self,
            base_depth,
            &mut ancestors,
            &mut memo,
            steps,
            &clean_height,
        )
    }

    /// Checks every variable in active and saved outer scopes and every live
    /// namespace with one shared memo table so mutations through an alias
    /// cannot exceed [`MAX_NESTING`] or form cycles.
    pub(super) fn check_roots(
        scopes: &[Pairs],
        saved_outer_scopes: &[Vec<Pairs>],
        namespaces: &[Weak<Mutex<Pairs>>],
        steps: &mut Steps,
        clean_height: impl Fn(u8, usize) -> Option<u16>,
    ) -> Result<(), TemplateError> {
        let mut ancestors = HashSet::new();
        let mut memo = HashMap::new();
        for (_, value) in scopes.iter().flatten() {
            subtree_height(value, 0, &mut ancestors, &mut memo, steps, &clean_height)?;
        }
        for saved in saved_outer_scopes {
            for (_, value) in saved.iter().flatten() {
                subtree_height(value, 0, &mut ancestors, &mut memo, steps, &clean_height)?;
            }
        }
        for weak in namespaces {
            let Some(arc) = weak.upgrade() else {
                continue;
            };
            let ptr = Arc::as_ptr(&arc) as usize;
            if memo.contains_key(&ptr) {
                continue;
            }
            subtree_height(
                &Self::Namespace(Namespace(arc)),
                0,
                &mut ancestors,
                &mut memo,
                steps,
                &clean_height,
            )?;
        }
        Ok(())
    }

    /// The items a loop runs over: those of a list, the keys of an object, the
    /// characters of a string, and none of an undefined value.
    pub(super) fn items(&self) -> Result<Vec<Value>, TemplateError> {
        match self {
            Self::Undefined => Ok(Vec::new()),
            Self::List(items) | Self::Tuple(items) => {
                if items.len() > MAX_COLLECTION {
                    return Err(TemplateError::new("a list is too long"));
                }
                Ok(items.to_vec())
            }
            Self::Dict(pairs) => {
                if pairs.len() > MAX_COLLECTION {
                    return Err(TemplateError::new("a mapping is too long"));
                }
                Ok(pairs.iter().map(|(k, _)| Self::Str(k.clone())).collect())
            }
            Self::Str(s) => {
                if s.len() / 4 > MAX_COLLECTION
                    || s.chars().take(MAX_COLLECTION + 1).count() > MAX_COLLECTION
                {
                    return Err(TemplateError::new("a text is too long to iterate over"));
                }
                let mut one = [0_u8; 4];
                Ok(s.chars()
                    .map(|c| Self::str(c.encode_utf8(&mut one)))
                    .collect())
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
        match self {
            Self::Str(s) => s.to_string(),
            other => {
                let mut out = String::new();
                other.repr(&mut out, 0, MAX_VALUE_TEXT, None);
                out
            }
        }
    }

    /// The text of `{{ value }}`, failing when it exceeds `limit` bytes or
    /// exhausts `steps`.
    pub(super) fn display_bounded(
        &self,
        limit: usize,
        steps: &mut Steps,
    ) -> Result<String, TemplateError> {
        match self {
            Self::Str(s) => {
                if s.len() > limit {
                    return Err(TemplateError::new("a text is too long"));
                }
                Ok(s.to_string())
            }
            other => {
                let mut out = String::new();
                match other.repr(&mut out, 0, limit, Some(steps)) {
                    ReprStop::Fit => Ok(out),
                    ReprStop::Limit => Err(TemplateError::new("a text is too long")),
                    ReprStop::Steps(err) => Err(err),
                }
            }
        }
    }

    /// Appends what Python's `repr` gives, bounded by [`MAX_VALUE_DEPTH`],
    /// `limit`, and optional render `steps`.
    fn repr(
        &self,
        out: &mut String,
        depth: usize,
        limit: usize,
        mut steps: Option<&mut Steps>,
    ) -> ReprStop {
        if let Some(s) = steps.as_deref_mut() {
            if let Err(err) = s.charge(STEP) {
                return ReprStop::Steps(err);
            }
        }
        if out.len() > limit {
            return ReprStop::Limit;
        }
        if depth > MAX_VALUE_DEPTH {
            out.push_str("...");
            return if out.len() > limit {
                ReprStop::Limit
            } else {
                ReprStop::Fit
            };
        }
        match self {
            Self::Undefined => {}
            Self::None => out.push_str("None"),
            Self::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
            Self::Int(n) => out.push_str(&n.to_string()),
            Self::Float(x) => out.push_str(&python_float(*x)),
            Self::Str(s) => {
                let stop = repr_str(s, out, limit, steps.as_deref_mut());
                if stop != ReprStop::Fit {
                    return stop;
                }
            }
            Self::List(items) | Self::Tuple(items) => {
                let tuple = matches!(self, Self::Tuple(_));
                out.push(if tuple { '(' } else { '[' });
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let stop = item.repr(out, depth + 1, limit, steps.as_deref_mut());
                    if stop != ReprStop::Fit {
                        return stop;
                    }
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
                    let stop = repr_str(key, out, limit, steps.as_deref_mut());
                    if stop != ReprStop::Fit {
                        return stop;
                    }
                    out.push_str(": ");
                    let stop = value.repr(out, depth + 1, limit, steps.as_deref_mut());
                    if stop != ReprStop::Fit {
                        return stop;
                    }
                }
                out.push('}');
            }
            Self::Namespace(_) => out.push_str("<Namespace>"),
            Self::Callable(_) => out.push_str("<function>"),
        }
        if out.len() > limit {
            ReprStop::Limit
        } else {
            ReprStop::Fit
        }
    }

    /// The JSON text of the value, as `json.dumps` of Python writes it.
    ///
    /// # Errors
    /// A [`TemplateError`] for a value JSON does not have, such as an undefined
    /// one.
    pub fn to_json(&self, style: &JsonStyle) -> Result<String, TemplateError> {
        let mut out = String::new();
        self.write_json(style, 0, MAX_VALUE_TEXT, None, &mut out)?;
        Ok(out)
    }

    /// JSON text bounded by `limit` bytes and the render's `steps`.
    pub(super) fn to_json_bounded(
        &self,
        style: &JsonStyle,
        limit: usize,
        steps: &mut Steps,
    ) -> Result<String, TemplateError> {
        let mut out = String::new();
        self.write_json(style, 0, limit, Some(steps), &mut out)?;
        Ok(out)
    }

    fn write_json(
        &self,
        style: &JsonStyle,
        depth: usize,
        limit: usize,
        mut steps: Option<&mut Steps>,
        out: &mut String,
    ) -> Result<(), TemplateError> {
        if let Some(s) = steps.as_deref_mut() {
            s.charge(STEP)?;
        }
        if depth > MAX_VALUE_DEPTH {
            return Err(TemplateError::new("a value nests too deeply"));
        }
        if out.len() > limit {
            return Err(TemplateError::new("the JSON text is too long"));
        }
        let line = |out: &mut String, depth: usize| {
            if let Some(indent) = &style.indent {
                out.push('\n');
                for _ in 0..depth {
                    out.push_str(indent);
                }
            }
        };
        match self {
            Self::None => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => out.push_str(&n.to_string()),
            Self::Float(x) if x.is_nan() => out.push_str("NaN"),
            Self::Float(x) if x.is_infinite() => {
                out.push_str(if *x > 0.0 { "Infinity" } else { "-Infinity" });
            }
            Self::Float(x) => out.push_str(&python_float(*x)),
            Self::Str(s) => write_json_str(s, style.ascii, limit, steps.as_deref_mut(), out)?,
            Self::List(items) | Self::Tuple(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(&style.item);
                    }
                    line(out, depth + 1);
                    item.write_json(style, depth + 1, limit, steps.as_deref_mut(), out)?;
                }
                if !items.is_empty() {
                    line(out, depth);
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
                    line(out, depth + 1);
                    write_json_str(key, style.ascii, limit, steps.as_deref_mut(), out)?;
                    out.push_str(&style.key);
                    value.write_json(style, depth + 1, limit, steps.as_deref_mut(), out)?;
                }
                if !pairs.is_empty() {
                    line(out, depth);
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
        if out.len() > limit {
            return Err(TemplateError::new("the JSON text is too long"));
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

#[derive(Clone, PartialEq, Eq)]
enum ReprStop {
    Fit,
    Limit,
    Steps(TemplateError),
}

fn write_json_str(
    text: &str,
    ascii: bool,
    limit: usize,
    steps: Option<&mut Steps>,
    out: &mut String,
) -> Result<(), TemplateError> {
    if let Some(s) = steps {
        s.charge(alloc_work(text.len()))?;
    }
    out.reserve(
        text.len()
            .saturating_add(2)
            .min(limit.saturating_sub(out.len())),
    );
    out.push('"');
    for c in text.chars() {
        if out.len() > limit {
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
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    if out.len() >= limit {
        return Err(TemplateError::new("the JSON text is too long"));
    }
    out.push('"');
    Ok(())
}

/// Python's `repr` of a string: single quotes, or double ones around a text that
/// has single quotes and no double ones.
fn repr_str(text: &str, out: &mut String, limit: usize, steps: Option<&mut Steps>) -> ReprStop {
    if let Some(s) = steps {
        if let Err(err) = s.charge(alloc_work(text.len())) {
            return ReprStop::Steps(err);
        }
    }
    out.reserve(
        text.len()
            .saturating_add(2)
            .min(limit.saturating_sub(out.len())),
    );
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in text.chars() {
        if out.len() > limit {
            return ReprStop::Limit;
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
                out.push_str(&format!("\\x{:02x}", u32::from(c)));
            }
            c => out.push(c),
        }
    }
    if out.len() >= limit {
        return ReprStop::Limit;
    }
    out.push(quote);
    ReprStop::Fit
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
