//! Runs the statements of a template.

use super::builtins;
use super::parse::{Args, Binary, Compare, Expr, Macro, Stmt, Target};
use super::value::{
    Callable, Namespace, Pairs, Value, MAX_VALUE_DEPTH, VALUE_TAG_DICT, VALUE_TAG_NS,
    VALUE_TAG_SEQ, VALUE_TAG_STR,
};
use super::TemplateError;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, Weak};

pub(super) type Result<T> = std::result::Result<T, TemplateError>;

/// How deep macros may call each other, which bounds the stack.
const MAX_CALLS: usize = 40;

/// How deep nested expressions and blocks may evaluate across calls, chosen so
/// debug and release builds never overflow a 2 MiB thread stack.
const MAX_EVAL_DEPTH: usize = 128;

/// The most bytes a template or intermediate string may hold.
pub(super) const MAX_OUTPUT: usize = 256 << 20;

/// The most live bytes a single render may hold across tracked values and
/// active output buffers.
const MAX_RENDER_BYTES: usize = 260 << 20;

/// The most elements an intermediate list or tuple concatenation may hold.
pub(super) const MAX_COLLECTION: usize = 1_000_000;

/// Work units per evaluation step, so shallow container work and tree walks
/// share one counter with statement and expression steps.
pub(super) const STEP: usize = 64;

/// Chosen on an AMD EPYC 9R14 release build so an empty loop ends within
/// three seconds while long real conversations (such as 4,001-message agent
/// sessions) finish.
pub(super) const MAX_WORK: usize = 25_000_000 * STEP;

/// Work units charged for newly allocating `bytes` of text or container
/// storage against the render's work budget.
pub(super) fn alloc_work(bytes: usize) -> usize {
    bytes / 2
}

/// Work units charged for scanning `bytes` of text character-by-character or
/// byte-by-byte against the render's work budget.
pub(super) fn scan_work(bytes: usize) -> usize {
    bytes.saturating_mul(4)
}

/// Shared work counter for a single render.
pub(super) struct Steps {
    used: usize,
}

impl Steps {
    pub(super) fn new() -> Self {
        Self { used: 0 }
    }

    pub(super) fn check_additional(&self, work: usize) -> Result<()> {
        if self.used.saturating_add(work) > MAX_WORK {
            return fail("the template runs too many steps");
        }
        Ok(())
    }

    pub(super) fn charge(&mut self, work: usize) -> Result<()> {
        self.used = self.used.saturating_add(work);
        if self.used > MAX_WORK {
            return fail("the template runs too many steps");
        }
        Ok(())
    }
}

enum TrackedWeak {
    Str(Weak<str>),
    Seq(Weak<Vec<Value>>),
    Dict(Weak<Pairs>),
    Ns(Weak<Mutex<Pairs>>),
}

impl TrackedWeak {
    fn is_alive(&self) -> bool {
        match self {
            Self::Str(w) => w.strong_count() > 0,
            Self::Seq(w) => w.strong_count() > 0,
            Self::Dict(w) => w.strong_count() > 0,
            Self::Ns(w) => w.strong_count() > 0,
        }
    }
}

struct TrackedAlloc {
    weak: TrackedWeak,
    bytes: usize,
    clean_height: Option<u16>,
}

fn clean_height_in(
    tracked: &HashMap<(u8, usize), TrackedAlloc>,
    tag: u8,
    ptr: usize,
) -> Option<u16> {
    tracked
        .get(&(tag, ptr))
        .filter(|entry| entry.weak.is_alive())
        .and_then(|entry| entry.clean_height)
}

fn value_has_children(value: &Value) -> bool {
    matches!(
        value,
        Value::List(_)
            | Value::Tuple(_)
            | Value::Dict(_)
            | Value::Namespace(_)
            | Value::Callable(Callable::Method(_, _))
    )
}

fn dict_bytes(pairs: &[(Arc<str>, Value)]) -> usize {
    pairs.iter().fold(0usize, |acc, (k, _)| {
        acc.saturating_add(k.len())
            .saturating_add(std::mem::size_of::<(Arc<str>, Value)>())
    })
}

/// Shallow size of a value in work units, charged at the door of every filter,
/// method, builtin function, and operator.
fn shallow_work(value: &Value) -> usize {
    match value {
        Value::Str(s) => s.len() / 64,
        Value::List(items) | Value::Tuple(items) => items.len().saturating_mul(3),
        Value::Dict(pairs) => pairs.len().saturating_mul(3),
        _ => 0,
    }
}

/// Work units charged for every argument passed to a filter, method, function,
/// or test so huge string arguments cannot trigger unpaid preprocessing.
fn arg_work(value: &Value) -> usize {
    match value {
        Value::Str(s) => s.len().saturating_mul(2),
        Value::List(items) | Value::Tuple(items) => items.len().saturating_mul(3),
        Value::Dict(pairs) => pairs.len().saturating_mul(3),
        _ => 0,
    }
}

pub(super) fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(TemplateError::new(message))
}

/// Variables by name; there are few in a scope.
type Scope = super::value::Pairs;

/// Exclusive `String` buffer backing an `ns.attr` slot while grown in place,
/// with its cached UTF-8 character length and an optional `Arc<str>` snapshot
/// from the most recent full read (dropped on the next append without copying
/// `buf`).
struct PendingString {
    weak_ns: Weak<Mutex<Pairs>>,
    buf: String,
    char_count: usize,
    cached: Option<Arc<str>>,
}

type PendingKey = (usize, Arc<str>);
type PendingStrings = HashMap<PendingKey, PendingString>;

/// Guards an in-progress `ns.attr = ns.attr + ...` statement against a macro on
/// the right-hand side mutating `ns.attr` before the append finishes.
struct ActiveAppend {
    ns_ptr: usize,
    attr: Arc<str>,
    saved: Option<Value>,
}

fn assign(scope: &mut Scope, name: &Arc<str>, value: Value) {
    match scope.iter_mut().find(|(k, _)| k == name) {
        Some(slot) => slot.1 = value,
        None => scope.push((name.clone(), value)),
    }
}

/// The arguments of a call, evaluated.
#[derive(Default)]
pub(super) struct Given {
    pub(super) positional: Vec<Value>,
    pub(super) named: Vec<(Arc<str>, Value)>,
}

impl Given {
    /// The values of the parameters `names` of the function `what`, in order.
    pub(super) fn bind<const N: usize>(
        self,
        what: &str,
        names: [&str; N],
    ) -> Result<[Option<Value>; N]> {
        let mut out = [const { None }; N];
        if self.positional.len() > N {
            return fail(format!("{what} takes at most {N} arguments"));
        }
        for (slot, value) in out.iter_mut().zip(self.positional) {
            *slot = Some(value);
        }
        for (name, value) in self.named {
            let Some(i) = names.iter().position(|n| **n == *name) else {
                return fail(format!("{what} has no parameter {name:?}"));
            };
            if out[i].replace(value).is_some() {
                return fail(format!("{what} got {name:?} twice"));
            }
        }
        Ok(out)
    }
}

/// What a statement does to the loop around it.
enum Flow {
    Next,
    Break,
    Continue,
}

/// A template as it runs.
pub(super) struct Machine<'a> {
    /// The variables the caller gave.
    context: &'a [(String, Value)],
    /// The template's own variables, then those of each block inside.
    scopes: Vec<Scope>,
    /// Outer block scopes temporarily parked during macro calls so nesting
    /// checks still see aliases held outside the macro.
    saved_outer_scopes: Vec<Vec<Scope>>,
    /// Weak references to namespaces created during this render, cleared on
    /// exit if still live and checked on nested namespace mutations.
    namespaces: Vec<Weak<Mutex<Pairs>>>,
    next_ns_prune: usize,
    calls: usize,
    eval_depth: usize,
    pub(super) steps: Steps,
    tracked_allocs: HashMap<(u8, usize), TrackedAlloc>,
    live_estimate: usize,
    next_alloc_prune: usize,
    active_output_bytes: usize,
    active_loop_bytes: usize,
    /// Exclusive `String` buffers backing `ns.attr` slots while grown in place;
    /// materialized into `Value::Str` on any read outside self-append.
    pending_strings: PendingStrings,
    pending_string_bytes: usize,
    active_appends: Vec<ActiveAppend>,
    /// Seconds since 1970, for `strftime_now`.
    now: u64,
}

impl<'a> Machine<'a> {
    pub(super) fn new(context: &'a [(String, Value)], now: u64) -> Self {
        Self {
            context,
            scopes: vec![Scope::new()],
            saved_outer_scopes: Vec::new(),
            namespaces: Vec::new(),
            next_ns_prune: 4096,
            calls: 0,
            eval_depth: 0,
            steps: Steps::new(),
            tracked_allocs: HashMap::new(),
            live_estimate: 0,
            next_alloc_prune: 4096,
            active_output_bytes: 0,
            active_loop_bytes: 0,
            pending_strings: HashMap::new(),
            pending_string_bytes: 0,
            active_appends: Vec::new(),
            now,
        }
    }

    fn compact_live_bytes(&mut self) -> Result<()> {
        let work = self
            .tracked_allocs
            .len()
            .saturating_add(self.pending_strings.len())
            .saturating_mul(16);
        self.steps.charge(work)?;
        let mut live = 0usize;
        self.tracked_allocs.retain(|_, entry| {
            let alive = entry.weak.is_alive();
            if alive {
                live = live.saturating_add(entry.bytes);
            }
            alive
        });
        self.live_estimate = live;
        self.next_alloc_prune = self.tracked_allocs.len().saturating_mul(2).max(4096);
        let mut pending = 0usize;
        self.pending_strings.retain(|_, entry| {
            let alive = entry.weak_ns.strong_count() > 0;
            if alive {
                pending = pending.saturating_add(entry.buf.capacity());
            }
            alive
        });
        self.pending_string_bytes = pending;
        Ok(())
    }

    fn live_now(&self, incoming: usize) -> usize {
        self.live_estimate
            .saturating_add(self.active_output_bytes)
            .saturating_add(self.active_loop_bytes)
            .saturating_add(self.pending_string_bytes)
            .saturating_add(incoming)
    }

    pub(super) fn check_live_budget(&mut self, incoming: usize) -> Result<()> {
        if self.live_now(incoming) <= MAX_RENDER_BYTES {
            return Ok(());
        }
        self.compact_live_bytes()?;
        if self.live_now(incoming) > MAX_RENDER_BYTES {
            return fail("the template uses too much memory");
        }
        Ok(())
    }

    pub(super) fn track_value(&mut self, value: &Value) -> Result<()> {
        let (tag, ptr, weak, bytes) = match value {
            Value::Str(arc) => (
                VALUE_TAG_STR,
                Arc::as_ptr(arc) as *const u8 as usize,
                TrackedWeak::Str(Arc::downgrade(arc)),
                arc.len(),
            ),
            Value::List(arc) | Value::Tuple(arc) => (
                VALUE_TAG_SEQ,
                Arc::as_ptr(arc) as usize,
                TrackedWeak::Seq(Arc::downgrade(arc)),
                arc.len()
                    .saturating_mul(std::mem::size_of::<Value>())
                    .max(std::mem::size_of::<Vec<Value>>()),
            ),
            Value::Dict(arc) => (
                VALUE_TAG_DICT,
                Arc::as_ptr(arc) as usize,
                TrackedWeak::Dict(Arc::downgrade(arc)),
                dict_bytes(arc).max(std::mem::size_of::<Pairs>()),
            ),
            Value::Namespace(ns) => {
                let bytes = dict_bytes(&ns.0.lock().unwrap_or_else(PoisonError::into_inner))
                    .saturating_add(std::mem::size_of::<Mutex<Pairs>>());
                (
                    VALUE_TAG_NS,
                    Arc::as_ptr(&ns.0) as usize,
                    TrackedWeak::Ns(Arc::downgrade(&ns.0)),
                    bytes,
                )
            }
            _ => return Ok(()),
        };
        if self
            .tracked_allocs
            .get(&(tag, ptr))
            .is_some_and(|entry| entry.weak.is_alive())
        {
            return Ok(());
        }
        self.steps.charge(alloc_work(bytes))?;
        self.check_live_budget(bytes)?;
        if self.tracked_allocs.len() >= self.next_alloc_prune {
            self.compact_live_bytes()?;
        }
        if let Some(prev) = self.tracked_allocs.insert(
            (tag, ptr),
            TrackedAlloc {
                weak,
                bytes,
                clean_height: None,
            },
        ) {
            self.live_estimate = self.live_estimate.saturating_sub(prev.bytes);
        }
        self.live_estimate = self.live_estimate.saturating_add(bytes);
        Ok(())
    }

    pub(super) fn add_tracked_bytes(&mut self, value: &Value, extra: usize) -> Result<()> {
        if extra == 0 {
            return Ok(());
        }
        let key = match value {
            Value::List(arc) | Value::Tuple(arc) => (VALUE_TAG_SEQ, Arc::as_ptr(arc) as usize),
            Value::Dict(arc) => (VALUE_TAG_DICT, Arc::as_ptr(arc) as usize),
            _ => return Ok(()),
        };
        self.steps.charge(alloc_work(extra))?;
        self.check_live_budget(extra)?;
        if let Some(entry) = self.tracked_allocs.get_mut(&key) {
            entry.bytes = entry.bytes.saturating_add(extra);
            self.live_estimate = self.live_estimate.saturating_add(extra);
        }
        Ok(())
    }

    fn drop_pending_string(&mut self, ns_ptr: usize, attr: &Arc<str>) {
        if let Some(entry) = self.pending_strings.remove(&(ns_ptr, attr.clone())) {
            self.pending_string_bytes = self
                .pending_string_bytes
                .saturating_sub(entry.buf.capacity());
        }
    }

    fn flush_pending_string(&mut self, ns: &Namespace, attr: &Arc<str>) -> Result<()> {
        let key = (Arc::as_ptr(&ns.0) as usize, attr.clone());
        let Some(entry) = self.pending_strings.remove(&key) else {
            return Ok(());
        };
        self.pending_string_bytes = self
            .pending_string_bytes
            .saturating_sub(entry.buf.capacity());
        if entry.weak_ns.strong_count() > 0 {
            let val = match entry.cached {
                Some(arc) => Value::Str(arc),
                None => {
                    let val = Value::str(entry.buf);
                    self.track_value(&val)?;
                    val
                }
            };
            let mut attributes = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
            assign(&mut attributes, attr, val);
        }
        Ok(())
    }

    /// Returns a `Value::Str` view of a pending `ns.attr` buffer while keeping
    /// the mutable `String` buffer in `pending_strings` whenever both fit in
    /// the live memory budget, so a later append reuses the buffer without
    /// copying the prefix.
    fn read_pending_string(&mut self, ns: &Namespace, attr: &Arc<str>) -> Result<Option<Value>> {
        let key = (Arc::as_ptr(&ns.0) as usize, attr.clone());
        let Some(entry) = self.pending_strings.get(&key) else {
            return Ok(None);
        };
        if entry.weak_ns.strong_count() == 0 {
            self.drop_pending_string(key.0, attr);
            return Ok(None);
        }
        if let Some(ref arc) = entry.cached {
            return Ok(Some(Value::Str(arc.clone())));
        }
        let len = entry.buf.len();
        self.steps.charge(alloc_work(len))?;
        if self.live_now(len) > MAX_RENDER_BYTES {
            self.compact_live_bytes()?;
            if self.live_now(len) > MAX_RENDER_BYTES {
                self.flush_pending_string(ns, attr)?;
                return Ok(None);
            }
        }
        let Some(entry) = self.pending_strings.get(&key) else {
            return Ok(None);
        };
        let arc: Arc<str> = Arc::from(entry.buf.as_str());
        let val = Value::Str(arc.clone());
        self.track_value(&val)?;
        if let Some(entry) = self.pending_strings.get_mut(&key) {
            entry.cached = Some(arc);
        }
        Ok(Some(val))
    }

    /// If `expr` names `ns.attr` and that slot holds a live pending string,
    /// returns `(ns, attr, (ns_ptr, attr))` without flushing the buffer.
    fn pending_str_target(&self, expr: &Expr) -> Option<(Namespace, Arc<str>, PendingKey)> {
        let Expr::Attr(base, field) = expr else {
            return None;
        };
        let Expr::Name(ns_name) = base.as_ref() else {
            return None;
        };
        let Value::Namespace(ref ns) = self.lookup(ns_name) else {
            return None;
        };
        let key = (Arc::as_ptr(&ns.0) as usize, field.clone());
        self.pending_strings
            .get(&key)
            .filter(|e| e.weak_ns.strong_count() > 0)
            .map(|_| (ns.clone(), field.clone(), key))
    }

    pub(super) fn set_clean_height(&mut self, value: &Value, height: u16) {
        let key = match value {
            Value::List(arc) | Value::Tuple(arc) => (VALUE_TAG_SEQ, Arc::as_ptr(arc) as usize),
            Value::Dict(arc) => (VALUE_TAG_DICT, Arc::as_ptr(arc) as usize),
            _ => return,
        };
        if let Some(entry) = self.tracked_allocs.get_mut(&key) {
            entry.clean_height = Some(height);
        }
    }

    fn snapshot_active_append(&mut self, ns: &Namespace, attr: &Arc<str>) -> Result<()> {
        if self.active_appends.is_empty() {
            return Ok(());
        }
        let ns_ptr = Arc::as_ptr(&ns.0) as usize;
        if !self
            .active_appends
            .iter()
            .any(|entry| entry.ns_ptr == ns_ptr && entry.attr == *attr && entry.saved.is_none())
        {
            return Ok(());
        }
        self.flush_pending_string(ns, attr)?;
        let current = {
            let attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
            attrs
                .iter()
                .find(|(k, _)| k == attr)
                .map(|(_, v)| v.clone())
                .unwrap_or_default()
        };
        for entry in &mut self.active_appends {
            if entry.ns_ptr == ns_ptr && entry.attr == *attr && entry.saved.is_none() {
                entry.saved = Some(current.clone());
            }
        }
        Ok(())
    }

    fn check_shared_namespace(&mut self, ns: &Namespace, has_children: bool) -> Result<()> {
        // Held by its variable and `ns` alone (the render list holds only a Weak),
        // it lies inside no other value, so the child check already covers below it.
        if has_children && Arc::strong_count(&ns.0) > 2 {
            self.steps
                .charge(self.namespaces.len().saturating_mul(STEP))?;
            Value::check_roots(
                &self.scopes,
                &self.saved_outer_scopes,
                &self.namespaces,
                &mut self.steps,
                |tag, ptr| clean_height_in(&self.tracked_allocs, tag, ptr),
            )?;
        }
        Ok(())
    }

    pub(super) fn new_namespace(&mut self, attributes: Scope) -> Result<Value> {
        let bytes = dict_bytes(&attributes).saturating_add(std::mem::size_of::<Mutex<Pairs>>());
        self.check_live_budget(bytes)?;
        let ns = Namespace(Arc::new(Mutex::new(attributes)));
        if self.namespaces.len() >= self.next_ns_prune {
            self.steps.charge(self.namespaces.len().saturating_mul(8))?;
            self.namespaces.retain(|w| w.strong_count() > 0);
            self.next_ns_prune = self.namespaces.len().saturating_mul(2).max(4096);
        }
        self.namespaces.push(Arc::downgrade(&ns.0));
        let value = Value::Namespace(ns);
        self.track_value(&value)?;
        Ok(value)
    }

    pub(super) fn clean_height_of(&self, value: &Value) -> Option<u16> {
        let (tag, ptr) = match value {
            Value::List(arc) | Value::Tuple(arc) => (VALUE_TAG_SEQ, Arc::as_ptr(arc) as usize),
            Value::Dict(arc) => (VALUE_TAG_DICT, Arc::as_ptr(arc) as usize),
            _ => return None,
        };
        clean_height_in(&self.tracked_allocs, tag, ptr)
    }

    pub(super) fn record_nesting(&mut self, value: &Value) -> Result<()> {
        let (height, has_ns) = value.check_nesting(None, &mut self.steps, |tag, ptr| {
            clean_height_in(&self.tracked_allocs, tag, ptr)
        })?;
        if !has_ns {
            if let Ok(h) = u16::try_from(height) {
                self.set_clean_height(value, h);
            }
        }
        Ok(())
    }

    pub(super) fn display_value(&mut self, value: &Value) -> Result<Arc<str>> {
        match value {
            Value::Str(s) => Ok(s.clone()),
            other => {
                let arc: Arc<str> = Arc::from(other.display_bounded(MAX_OUTPUT, &mut self.steps)?);
                self.track_value(&Value::Str(arc.clone()))?;
                Ok(arc)
            }
        }
    }

    fn checked_str_char_len(&mut self, s: &str) -> Result<usize> {
        if s.len() / 4 > MAX_COLLECTION {
            return fail("a text is too long to iterate over");
        }
        self.steps.charge(scan_work(s.len()))?;
        let count = if s.is_ascii() {
            s.len()
        } else {
            s.chars().take(MAX_COLLECTION + 1).count()
        };
        if count > MAX_COLLECTION {
            return fail("a text is too long to iterate over");
        }
        Ok(count)
    }

    fn items_of_with_bytes(&mut self, value: &Value) -> Result<(Vec<Value>, usize)> {
        let item_bytes = match value {
            Value::Str(s) => {
                let count = self.checked_str_char_len(s)?;
                let bytes = count.saturating_mul(std::mem::size_of::<Value>() + 32);
                self.steps.charge(alloc_work(bytes))?;
                self.check_live_budget(bytes)?;
                bytes
            }
            Value::List(items) | Value::Tuple(items) => {
                if items.len() > MAX_COLLECTION {
                    return fail("a list is too long");
                }
                let bytes = items.len().saturating_mul(std::mem::size_of::<Value>());
                self.check_live_budget(bytes)?;
                bytes
            }
            Value::Dict(pairs) => {
                if pairs.len() > MAX_COLLECTION {
                    return fail("a mapping is too long");
                }
                let bytes = pairs.len().saturating_mul(std::mem::size_of::<Value>());
                self.steps.charge(alloc_work(bytes))?;
                self.check_live_budget(bytes)?;
                bytes
            }
            _ => 0,
        };
        Ok((value.items()?, item_bytes))
    }

    pub(super) fn items_of(&mut self, value: &Value) -> Result<Vec<Value>> {
        Ok(self.items_of_with_bytes(value)?.0)
    }

    pub(super) fn tick(&mut self) -> Result<()> {
        self.steps.charge(STEP)
    }

    pub(super) fn charge_value(&mut self, value: &Value) -> Result<()> {
        self.steps.charge(shallow_work(value))
    }

    pub(super) fn charge_arg(&mut self, value: &Value) -> Result<()> {
        self.steps.charge(arg_work(value))
    }

    pub(super) fn enter_op(&mut self, inputs: &[&Value], args: Option<&Given>) -> Result<()> {
        for value in inputs {
            self.charge_value(value)?;
        }
        if let Some(args) = args {
            for value in &args.positional {
                self.charge_arg(value)?;
            }
            for (_, value) in &args.named {
                self.charge_arg(value)?;
            }
        }
        Ok(())
    }

    pub(super) fn leave_op(&mut self, out: &Value) -> Result<()> {
        self.charge_value(out)?;
        self.track_value(out)
    }

    fn push_out(&mut self, out: &mut String, text: &str) -> Result<()> {
        if out.len().saturating_add(text.len()) > MAX_OUTPUT {
            return fail("the template prints too much text");
        }
        self.check_live_budget(text.len())?;
        out.push_str(text);
        self.active_output_bytes = self.active_output_bytes.saturating_add(text.len());
        Ok(())
    }

    pub(super) fn enter_call(&mut self, message: &str) -> Result<()> {
        if self.calls >= MAX_CALLS {
            return fail(message);
        }
        self.calls += 1;
        Ok(())
    }

    pub(super) fn leave_call(&mut self) {
        self.calls = self.calls.saturating_sub(1);
    }

    pub(super) fn now(&self) -> u64 {
        self.now
    }

    /// Runs a whole template.
    pub(super) fn run(&mut self, body: &[Stmt]) -> Result<String> {
        let mut out = String::new();
        let res = self.statements(body, &mut out);
        self.active_output_bytes = self.active_output_bytes.saturating_sub(out.len());
        self.active_loop_bytes = 0;
        self.pending_strings.clear();
        self.pending_string_bytes = 0;
        self.active_appends.clear();
        for weak in self.namespaces.drain(..) {
            if let Some(arc) = weak.upgrade() {
                arc.lock().unwrap_or_else(PoisonError::into_inner).clear();
            }
        }
        res?;
        Ok(out)
    }

    fn lookup(&self, name: &str) -> Value {
        let own = self.scopes.iter().rev().flatten();
        if let Some((_, value)) = own.into_iter().find(|(k, _)| &**k == name) {
            return value.clone();
        }
        if let Some((_, value)) = self.context.iter().find(|(k, _)| k == name) {
            return value.clone();
        }
        builtins::function(name)
            .map_or(Value::Undefined, |f| Value::Callable(Callable::Function(f)))
    }

    fn set(&mut self, target: &Target, value: Value) -> Result<()> {
        self.set_at(target, value, 0)
    }

    fn set_at(&mut self, target: &Target, value: Value, depth: usize) -> Result<()> {
        if depth > MAX_VALUE_DEPTH {
            return fail("an assignment target nests too deeply");
        }
        match target {
            Target::Name(name) => {
                let scope_len = self.scopes.last().map_or(0, Vec::len);
                self.steps
                    .charge(STEP.saturating_add(scope_len.saturating_mul(4)))?;
                if let Some(scope) = self.scopes.last_mut() {
                    assign(scope, name, value);
                }
                Ok(())
            }
            Target::Attr(name, attribute) => match self.lookup(name) {
                Value::Namespace(ref ns) => {
                    let ns_ptr = Arc::as_ptr(&ns.0) as usize;
                    self.snapshot_active_append(ns, attribute)?;
                    self.drop_pending_string(ns_ptr, attribute);
                    value.check_nesting(Some(ns_ptr), &mut self.steps, |tag, ptr| {
                        clean_height_in(&self.tracked_allocs, tag, ptr)
                    })?;
                    let has_children = value_has_children(&value);
                    {
                        let mut attributes = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                        assign(&mut attributes, attribute, value);
                    }
                    self.check_shared_namespace(ns, has_children)
                }
                other => fail(format!(
                    "{name}.{attribute} cannot be set: {name} is {}, not a namespace",
                    other.kind()
                )),
            },
            Target::Tuple(targets) => {
                let items = self.items_of(&value)?;
                if items.len() != targets.len() {
                    return fail(format!(
                        "{} values cannot be unpacked into {} names",
                        items.len(),
                        targets.len()
                    ));
                }
                targets
                    .iter()
                    .zip(items)
                    .try_for_each(|(target, item)| self.set_at(target, item, depth + 1))
            }
        }
    }

    /// Runs `body` in a scope of its own that starts with `scope`.
    fn scoped(&mut self, scope: Scope, body: &[Stmt], out: &mut String) -> Result<Flow> {
        self.scopes.push(scope);
        let flow = self.statements(body, out);
        self.scopes.pop();
        flow
    }

    fn statements(&mut self, body: &[Stmt], out: &mut String) -> Result<Flow> {
        if body.is_empty() {
            return Ok(Flow::Next);
        }
        if self.eval_depth >= MAX_EVAL_DEPTH {
            return fail("an expression nests too deeply");
        }
        self.eval_depth += 1;
        let res = self.statements_inner(body, out);
        self.eval_depth -= 1;
        res
    }

    fn statements_inner(&mut self, body: &[Stmt], out: &mut String) -> Result<Flow> {
        for stmt in body {
            match self.statement(stmt, out)? {
                Flow::Next => {}
                other => return Ok(other),
            }
        }
        Ok(Flow::Next)
    }

    fn statement(&mut self, stmt: &Stmt, out: &mut String) -> Result<Flow> {
        self.tick()?;
        match stmt {
            Stmt::Text(text) => self.push_out(out, text)?,
            Stmt::Print(value) => {
                if let Some((_, _, key)) = self.pending_str_target(value) {
                    self.tick()?;
                    let len = self
                        .pending_strings
                        .get(&key)
                        .map_or(0, |entry| entry.buf.len());
                    if out.len().saturating_add(len) > MAX_OUTPUT {
                        return fail("the template prints too much text");
                    }
                    self.check_live_budget(len)?;
                    if let Some(entry) = self.pending_strings.get(&key) {
                        out.push_str(&entry.buf);
                        self.active_output_bytes = self.active_output_bytes.saturating_add(len);
                    }
                } else {
                    match self.eval(value)? {
                        Value::Str(ref s) => self.push_out(out, s)?,
                        other => {
                            let text = other.display_bounded(MAX_OUTPUT, &mut self.steps)?;
                            self.push_out(out, &text)?;
                        }
                    }
                }
            }
            Stmt::If(branches, otherwise) => {
                for (test, body) in branches {
                    if self.eval_truthy(test)? {
                        return self.statements(body, out);
                    }
                }
                return self.statements(otherwise, out);
            }
            Stmt::For {
                target,
                items,
                filter,
                body,
                otherwise,
            } => {
                let iter_val = self.eval(items)?;
                if filter.is_none() {
                    if let Value::List(ref arc) | Value::Tuple(ref arc) = iter_val {
                        if arc.len() > MAX_COLLECTION {
                            return fail("a list is too long");
                        }
                        if arc.is_empty() {
                            return self.scoped(Scope::new(), otherwise, out);
                        }
                        return self.repeat_iter(target, arc.len(), arc.iter().cloned(), body, out);
                    }
                    if let Value::Str(ref text) = iter_val {
                        let count = self.checked_str_char_len(text)?;
                        if count == 0 {
                            return self.scoped(Scope::new(), otherwise, out);
                        }
                        return self.repeat_iter(
                            target,
                            count,
                            text.chars().map(|c| {
                                let mut one = [0_u8; 4];
                                Value::str(c.encode_utf8(&mut one))
                            }),
                            body,
                            out,
                        );
                    }
                }
                self.charge_value(&iter_val)?;
                let (mut items, mut held_bytes) = self.items_of_with_bytes(&iter_val)?;
                let item_size = held_bytes.checked_div(items.len()).unwrap_or(0);
                self.active_loop_bytes = self.active_loop_bytes.saturating_add(held_bytes);
                let res = (|| -> Result<Flow> {
                    if let Some(filter) = filter {
                        let mut kept = Vec::new();
                        for item in items {
                            self.tick()?;
                            self.scopes.push(Scope::new());
                            let keep = self
                                .set(target, item.clone())
                                .and_then(|()| self.eval_truthy(filter));
                            self.scopes.pop();
                            if keep? {
                                kept.push(item);
                            }
                        }
                        items = kept;
                        let new_bytes = items.len().saturating_mul(item_size);
                        self.active_loop_bytes = self
                            .active_loop_bytes
                            .saturating_sub(held_bytes)
                            .saturating_add(new_bytes);
                        held_bytes = new_bytes;
                    }
                    if items.is_empty() {
                        return self.scoped(Scope::new(), otherwise, out);
                    }
                    self.repeat_iter(target, items.len(), items.iter().cloned(), body, out)
                })();
                self.active_loop_bytes = self.active_loop_bytes.saturating_sub(held_bytes);
                return res;
            }
            Stmt::Set(target, value) => {
                if !self.try_append_in_place(target, value)? {
                    let value = self.eval(value)?;
                    self.set(target, value)?;
                }
            }
            Stmt::SetBlock(target, filter, body) => {
                let text = self.captured(filter.as_ref(), body)?;
                self.set(target, text)?;
            }
            Stmt::FilterBlock(filter, body) => {
                let text = self.captured(Some(filter), body)?;
                let shown = text.display_bounded(MAX_OUTPUT, &mut self.steps)?;
                self.push_out(out, &shown)?;
            }
            Stmt::With(sets, body) => {
                // The values are those of the scope outside.
                let values = sets
                    .iter()
                    .map(|(_, value)| self.eval(value))
                    .collect::<Result<Vec<_>>>()?;
                self.scopes.push(Scope::new());
                let flow = sets
                    .iter()
                    .zip(values)
                    .try_for_each(|((target, _), value)| self.set(target, value))
                    .and_then(|()| self.statements(body, out));
                self.scopes.pop();
                return flow;
            }
            Stmt::Macro(m) => {
                let value = Value::Callable(Callable::Macro(m.clone()));
                self.set(&Target::Name(m.name.clone()), value)?;
            }
            Stmt::Break => return Ok(Flow::Break),
            Stmt::Continue => return Ok(Flow::Continue),
        }
        Ok(Flow::Next)
    }

    /// The text `body` prints, through `filter`.
    fn captured(&mut self, filter: Option<&Expr>, body: &[Stmt]) -> Result<Value> {
        let mut text = String::new();
        let res = self.scoped(Scope::new(), body, &mut text);
        self.active_output_bytes = self.active_output_bytes.saturating_sub(text.len());
        res?;
        let text = Value::str(text);
        self.track_value(&text)?;
        match filter {
            Some(filter) => self.block_filter(filter, text),
            None => Ok(text),
        }
    }

    /// The filters of a block, whose innermost one has no value of its own.
    fn block_filter(&mut self, filter: &Expr, text: Value) -> Result<Value> {
        if self.eval_depth >= MAX_EVAL_DEPTH {
            return fail("an expression nests too deeply");
        }
        self.eval_depth += 1;
        let res = self.block_filter_inner(filter, text);
        self.eval_depth -= 1;
        res
    }

    fn block_filter_inner(&mut self, filter: &Expr, text: Value) -> Result<Value> {
        let Expr::Filter(inner, name, args) = filter else {
            return fail("a block can only be filtered");
        };
        let value = match inner {
            Some(inner) => self.block_filter(inner, text)?,
            None => text,
        };
        let args = self.given(args)?;
        builtins::filter(self, name, value, args)
    }

    fn repeat_iter<I>(
        &mut self,
        target: &Target,
        count: usize,
        mut items: I,
        body: &[Stmt],
        out: &mut String,
    ) -> Result<Flow>
    where
        I: Iterator<Item = Value>,
    {
        let int = |n: usize| Value::Int(i64::try_from(n).unwrap_or(i64::MAX));
        let name: Arc<str> = Arc::from("loop");
        let keys: [Arc<str>; 9] = [
            Arc::from("index"),
            Arc::from("index0"),
            Arc::from("first"),
            Arc::from("last"),
            Arc::from("length"),
            Arc::from("revindex"),
            Arc::from("revindex0"),
            Arc::from("previtem"),
            Arc::from("nextitem"),
        ];
        let mut state_arc = Arc::new(
            keys.iter()
                .map(|k| (k.clone(), Value::Undefined))
                .collect::<Pairs>(),
        );
        let mut next_cur = items.next();
        let mut prev = Value::Undefined;
        let mut i = 0usize;
        self.scopes.push(Vec::with_capacity(2));
        while let Some(cur) = next_cur.take() {
            if let Err(e) = self.tick() {
                self.scopes.pop();
                return Err(e);
            }
            next_cur = items.next();
            let next = next_cur.clone().unwrap_or(Value::Undefined);
            let vals = [
                int(i + 1),
                int(i),
                Value::Bool(i == 0),
                Value::Bool(i + 1 == count),
                int(count),
                int(count - i),
                int(count - i - 1),
                prev,
                next,
            ];
            prev = cur.clone();
            if let Some(pairs) = Arc::get_mut(&mut state_arc) {
                for (slot, val) in pairs.iter_mut().zip(vals) {
                    slot.1 = val;
                }
            } else {
                state_arc = Arc::new(keys.iter().cloned().zip(vals).collect());
            }
            if let Some(scope) = self.scopes.last_mut() {
                scope.clear();
                scope.push((name.clone(), Value::Dict(state_arc.clone())));
            }
            let flow = self
                .set(target, cur)
                .and_then(|()| self.statements(body, out));
            if let Some(scope) = self.scopes.last_mut() {
                scope.clear();
            }
            i += 1;
            match flow {
                Ok(Flow::Break) => break,
                Ok(Flow::Next | Flow::Continue) => {}
                Err(e) => {
                    self.scopes.pop();
                    return Err(e);
                }
            }
        }
        self.scopes.pop();
        Ok(Flow::Next)
    }

    fn eval_truthy(&mut self, expr: &Expr) -> Result<bool> {
        if self.eval_depth >= MAX_EVAL_DEPTH {
            return fail("an expression nests too deeply");
        }
        self.eval_depth += 1;
        let res = self.eval_truthy_inner(expr);
        self.eval_depth -= 1;
        res
    }

    fn eval_truthy_inner(&mut self, expr: &Expr) -> Result<bool> {
        let mut flips = false;
        let mut cur = expr;
        while let Expr::Not(inner) = cur {
            self.tick()?;
            flips = !flips;
            cur = inner.as_ref();
        }
        let val = match cur {
            Expr::And(_, _) => {
                let mut parts = Vec::new();
                let mut node = cur;
                while let Expr::And(left, right) = node {
                    parts.push(right.as_ref());
                    node = left.as_ref();
                }
                let mut ok = self.eval_truthy(node)?;
                for right in parts.into_iter().rev() {
                    if !ok {
                        break;
                    }
                    self.tick()?;
                    ok = self.eval_truthy(right)?;
                }
                ok
            }
            Expr::Or(_, _) => {
                let mut parts = Vec::new();
                let mut node = cur;
                while let Expr::Or(left, right) = node {
                    parts.push(right.as_ref());
                    node = left.as_ref();
                }
                let mut ok = self.eval_truthy(node)?;
                for right in parts.into_iter().rev() {
                    if ok {
                        break;
                    }
                    self.tick()?;
                    ok = self.eval_truthy(right)?;
                }
                ok
            }
            _ => {
                if let Some((_, _, key)) = self.pending_str_target(cur) {
                    self.tick()?;
                    self.pending_strings
                        .get(&key)
                        .is_some_and(|entry| !entry.buf.is_empty())
                } else {
                    self.eval(cur)?.truthy()
                }
            }
        };
        Ok(if flips { !val } else { val })
    }

    fn given(&mut self, args: &Args) -> Result<Given> {
        let positional = args
            .positional
            .iter()
            .map(|arg| self.eval(arg))
            .collect::<Result<_>>()?;
        let named = args
            .named
            .iter()
            .map(|(name, arg)| Ok((name.clone(), self.eval(arg)?)))
            .collect::<Result<_>>()?;
        Ok(Given { positional, named })
    }

    /// The value of `expr`.
    pub(super) fn eval(&mut self, expr: &Expr) -> Result<Value> {
        if self.eval_depth >= MAX_EVAL_DEPTH {
            return fail("an expression nests too deeply");
        }
        self.eval_depth += 1;
        let res = self.eval_inner(expr);
        self.eval_depth -= 1;
        res
    }

    fn eval_inner(&mut self, expr: &Expr) -> Result<Value> {
        self.tick()?;
        Ok(match expr {
            Expr::Const(value) => value.clone(),
            Expr::Name(name) => self.lookup(name),
            Expr::List(items) | Expr::Tuple(items) => {
                let values = items
                    .iter()
                    .map(|item| self.eval(item))
                    .collect::<Result<_>>()?;
                let built = match expr {
                    Expr::Tuple(_) => Value::tuple(values),
                    _ => Value::list(values),
                };
                self.track_value(&built)?;
                self.record_nesting(&built)?;
                built
            }
            Expr::Dict(pairs) => {
                let mut out: Pairs = Vec::with_capacity(pairs.len());
                let mut bytes = 0usize;
                for (key, value) in pairs {
                    let key = self.eval(key)?;
                    let key = self.display_value(&key)?;
                    let val = self.eval(value)?;
                    upsert_dict(self, &mut out, &mut bytes, key, val)?;
                }
                let built = Value::Dict(Arc::new(out));
                self.track_value(&built)?;
                self.record_nesting(&built)?;
                built
            }
            Expr::Attr(_, _) => {
                let mut attrs = Vec::new();
                let mut cur = expr;
                while let Expr::Attr(base, name) = cur {
                    attrs.push((base.as_ref(), name));
                    cur = base.as_ref();
                }
                let mut value = self.eval(cur)?;
                for (base, name) in attrs.into_iter().rev() {
                    self.tick()?;
                    defined(&value, base)?;
                    value = attribute(self, &value, name)?;
                }
                value
            }
            Expr::Item(base, key) => {
                if let Some((ns, attr, pkey)) = self.pending_str_target(base) {
                    self.active_appends.push(ActiveAppend {
                        ns_ptr: pkey.0,
                        attr: attr.clone(),
                        saved: None,
                    });
                    let key_res = self.eval(key);
                    let saved = self.active_appends.pop().and_then(|e| e.saved);
                    let key_val = key_res?;
                    if saved.is_none() {
                        if let Some(idx @ (0 | -1)) = key_val.integer() {
                            if let Some(entry) = self
                                .pending_strings
                                .get(&pkey)
                                .filter(|e| e.weak_ns.strong_count() > 0)
                            {
                                let ch = if idx == 0 {
                                    entry.buf.chars().next()
                                } else {
                                    entry.buf.chars().next_back()
                                };
                                return Ok(ch
                                    .map(|c| Value::str(c.to_string()))
                                    .unwrap_or_default());
                            }
                        }
                    }
                    let val = match saved {
                        Some(prev) => prev,
                        None => attribute(self, &Value::Namespace(ns), &attr)?,
                    };
                    return item(self, &val, &key_val);
                }
                let value = self.eval(base)?;
                defined(&value, base)?;
                let key = self.eval(key)?;
                item(self, &value, &key)?
            }
            Expr::Slice(base, parts) => {
                let value = self.eval(base)?;
                defined(&value, base)?;
                let mut bounds = [None; 3];
                for (bound, part) in bounds.iter_mut().zip(parts) {
                    let Some(part) = part else { continue };
                    *bound = match self.eval(part)? {
                        Value::None => None,
                        other => match other.integer() {
                            Some(n) => Some(n),
                            None => {
                                return fail(format!("a slice cannot start at {}", other.kind()))
                            }
                        },
                    };
                }
                slice(self, &value, bounds)?
            }
            Expr::Call(callee, args) => {
                if let Expr::Attr(obj, mname) = callee.as_ref() {
                    if matches!(&**mname, "endswith" | "startswith") {
                        if let Some((ns, attr, pkey)) = self.pending_str_target(obj) {
                            self.active_appends.push(ActiveAppend {
                                ns_ptr: pkey.0,
                                attr: attr.clone(),
                                saved: None,
                            });
                            let args_res = self.given(args);
                            let saved = self.active_appends.pop().and_then(|e| e.saved);
                            let given = args_res?;
                            if saved.is_none()
                                && self
                                    .pending_strings
                                    .get(&pkey)
                                    .is_some_and(|e| e.weak_ns.strong_count() > 0)
                            {
                                self.enter_op(&[], Some(&given))?;
                                let [wanted] = given.bind(mname, ["prefix"])?;
                                let wanted_val = wanted.unwrap_or_default();
                                let items = match &wanted_val {
                                    Value::Tuple(several) => several.to_vec(),
                                    _ => vec![wanted_val],
                                };
                                let mut needles = Vec::with_capacity(items.len());
                                for one in &items {
                                    match one {
                                        Value::Str(s) => {
                                            self.steps.charge(scan_work(s.len()))?;
                                            needles.push(s.clone());
                                        }
                                        other => {
                                            return fail(format!(
                                                "{mname} takes a string, not {}",
                                                other.kind()
                                            ));
                                        }
                                    }
                                }
                                let found = self.pending_strings.get(&pkey).is_some_and(|entry| {
                                    needles.iter().any(|needle| {
                                        if &**mname == "startswith" {
                                            entry.buf.starts_with(&**needle)
                                        } else {
                                            entry.buf.ends_with(&**needle)
                                        }
                                    })
                                });
                                return Ok(Value::Bool(found));
                            }
                            let receiver = match saved {
                                Some(prev) => prev,
                                None => attribute(self, &Value::Namespace(ns), &attr)?,
                            };
                            return builtins::method(self, &receiver, mname, given);
                        }
                    }
                }
                let function = self.eval(callee)?;
                let args = self.given(args)?;
                match &function {
                    Value::Callable(function) => self.call(function, args)?,
                    Value::Undefined => return fail(format!("{} is undefined", name_of(callee))),
                    other => {
                        return fail(format!(
                            "{} is {} and cannot be called",
                            name_of(callee),
                            other.kind()
                        ))
                    }
                }
            }
            Expr::Filter(_, _, _) => {
                let mut stages = Vec::new();
                let mut cur = expr;
                while let Expr::Filter(Some(inner), name, args) = cur {
                    stages.push((name, args));
                    cur = inner.as_ref();
                }
                if let Expr::Filter(None, name, _) = cur {
                    return fail(format!("the filter {name} has no value"));
                }
                let mut acc = if let Some((name, args)) = stages.last() {
                    if matches!(&***name, "length" | "count")
                        && args.positional.is_empty()
                        && args.named.is_empty()
                    {
                        if let Some((_, _, pkey)) = self.pending_str_target(cur) {
                            stages.pop();
                            let len = self
                                .pending_strings
                                .get(&pkey)
                                .map_or(0, |entry| entry.char_count);
                            Value::Int(i64::try_from(len).unwrap_or(i64::MAX))
                        } else {
                            self.eval(cur)?
                        }
                    } else {
                        self.eval(cur)?
                    }
                } else {
                    self.eval(cur)?
                };
                for (name, args) in stages.into_iter().rev() {
                    self.tick()?;
                    let args = self.given(args)?;
                    acc = builtins::filter(self, name, acc, args)?;
                }
                acc
            }
            Expr::Test(value, name, args) => {
                let value = self.eval(value)?;
                let args = args
                    .iter()
                    .map(|arg| self.eval(arg))
                    .collect::<Result<Vec<_>>>()?;
                Value::Bool(builtins::test(self, name, &value, &args)?)
            }
            Expr::Not(_) => Value::Bool(self.eval_truthy_inner(expr)?),
            Expr::Neg(_) | Expr::Plus(_) => {
                let mut ops = Vec::new();
                let mut cur = expr;
                loop {
                    match cur {
                        Expr::Neg(inner) => {
                            self.tick()?;
                            ops.push(true);
                            cur = inner.as_ref();
                        }
                        Expr::Plus(inner) => {
                            self.tick()?;
                            ops.push(false);
                            cur = inner.as_ref();
                        }
                        _ => break,
                    }
                }
                let mut val = self.eval(cur)?;
                for is_neg in ops.into_iter().rev() {
                    if is_neg {
                        val = match val {
                            Value::Float(x) => Value::Float(-x),
                            other => match other.integer().and_then(i64::checked_neg) {
                                Some(n) => Value::Int(n),
                                None => return fail(format!("{} has no negative", other.kind())),
                            },
                        };
                    } else if val.number().is_none() {
                        return fail(format!("+ cannot stand before {}", val.kind()));
                    }
                }
                val
            }
            Expr::Binary(_, _, _) => {
                let mut ops = Vec::new();
                let mut cur = expr;
                while let Expr::Binary(op, left, right) = cur {
                    ops.push((*op, right.as_ref()));
                    cur = left.as_ref();
                }
                let mut acc = self.eval(cur)?;
                for (op, right) in ops.into_iter().rev() {
                    self.tick()?;
                    let rhs = self.eval(right)?;
                    acc = binary(self, op, &acc, &rhs)?;
                }
                acc
            }
            Expr::And(_, _) => {
                let mut parts = Vec::new();
                let mut cur = expr;
                while let Expr::And(left, right) = cur {
                    parts.push(right.as_ref());
                    cur = left.as_ref();
                }
                let mut acc = self.eval(cur)?;
                for right in parts.into_iter().rev() {
                    if !acc.truthy() {
                        return Ok(acc);
                    }
                    self.tick()?;
                    acc = self.eval(right)?;
                }
                acc
            }
            Expr::Or(_, _) => {
                let mut parts = Vec::new();
                let mut cur = expr;
                while let Expr::Or(left, right) = cur {
                    parts.push(right.as_ref());
                    cur = left.as_ref();
                }
                let mut acc = self.eval(cur)?;
                for right in parts.into_iter().rev() {
                    if acc.truthy() {
                        return Ok(acc);
                    }
                    self.tick()?;
                    acc = self.eval(right)?;
                }
                acc
            }
            Expr::If(_, _, _) => {
                let mut cur = expr;
                loop {
                    let Expr::If(then, test, otherwise) = cur else {
                        break self.eval(cur)?;
                    };
                    if self.eval_truthy(test)? {
                        break self.eval(then)?;
                    }
                    match otherwise {
                        Some(next) => {
                            self.tick()?;
                            cur = next.as_ref();
                        }
                        None => break Value::Undefined,
                    }
                }
            }
            Expr::Compare(first, rest) => {
                if rest.len() == 1 && matches!(rest[0].0, Compare::Eq | Compare::Ne) {
                    if let Some((ns, attr, pkey)) = self.pending_str_target(first) {
                        self.active_appends.push(ActiveAppend {
                            ns_ptr: pkey.0,
                            attr: attr.clone(),
                            saved: None,
                        });
                        let rhs_res = self.eval(&rest[0].1);
                        let saved = self.active_appends.pop().and_then(|e| e.saved);
                        let rhs = rhs_res?;
                        if saved.is_none() {
                            if let Value::Str(ref s) = rhs {
                                if s.is_empty() {
                                    if let Some(entry) = self
                                        .pending_strings
                                        .get(&pkey)
                                        .filter(|e| e.weak_ns.strong_count() > 0)
                                    {
                                        let eq = entry.buf.is_empty();
                                        return Ok(Value::Bool(if rest[0].0 == Compare::Eq {
                                            eq
                                        } else {
                                            !eq
                                        }));
                                    }
                                }
                            }
                        }
                        let lhs = match saved {
                            Some(prev) => prev,
                            None => attribute(self, &Value::Namespace(ns), &attr)?,
                        };
                        return Ok(Value::Bool(compare(self, rest[0].0, &lhs, &rhs)?));
                    }
                }
                let mut left = self.eval(first)?;
                for (op, right) in rest {
                    let right = self.eval(right)?;
                    if !compare(self, *op, &left, &right)? {
                        return Ok(Value::Bool(false));
                    }
                    left = right;
                }
                Value::Bool(true)
            }
        })
    }

    pub(super) fn call(&mut self, function: &Callable, args: Given) -> Result<Value> {
        match function {
            Callable::Macro(m) => self.call_macro(m, args),
            Callable::Function(name) => builtins::call(self, name, args),
            Callable::Method(value, name) => builtins::method(self, value, name, args),
        }
    }

    /// The text a macro prints. Its body sees its parameters and the variables of
    /// the template, but not those of the blocks around the call.
    fn call_macro(&mut self, m: &Macro, args: Given) -> Result<Value> {
        self.tick()?;
        if self.calls >= MAX_CALLS {
            return fail(format!("the macro {} calls itself too deeply", m.name));
        }
        if args.positional.len() > m.params.len() {
            return fail(format!(
                "the macro {} takes at most {} arguments",
                m.name,
                m.params.len()
            ));
        }
        let mut given: Vec<Option<Value>> = args.positional.into_iter().map(Some).collect();
        given.resize(m.params.len(), None);
        for (name, value) in args.named {
            let at = m.params.iter().position(|(param, _)| *param == name);
            match at {
                Some(i) if given[i].is_none() => given[i] = Some(value),
                Some(_) => return fail(format!("the macro {} got {name:?} twice", m.name)),
                None => return fail(format!("the macro {} has no parameter {name:?}", m.name)),
            }
        }
        let inner = self.scopes.split_off(1);
        self.saved_outer_scopes.push(inner);
        self.scopes.push(Scope::new());
        self.calls += 1;
        let mut out = String::new();
        let run = m
            .params
            .iter()
            .zip(given)
            .try_for_each(|((name, default), value)| {
                let value = match (value, default) {
                    (Some(value), _) => value,
                    (None, Some(default)) => self.eval(default)?,
                    (None, None) => Value::Undefined,
                };
                self.set(&Target::Name(name.clone()), value)
            })
            .and_then(|()| self.statements(&m.body, &mut out));
        self.active_output_bytes = self.active_output_bytes.saturating_sub(out.len());
        self.calls -= 1;
        self.scopes.truncate(1);
        if let Some(inner) = self.saved_outer_scopes.pop() {
            self.scopes.extend(inner);
        }
        run?;
        let text = Value::str(out);
        self.track_value(&text)?;
        Ok(text)
    }

    /// Appends to an exclusively owned `ns.attr` string or list in place for
    /// `{% set ns.attr = ns.attr + ... %}` (or `~`), avoiding quadratic copying
    /// on long conversation builders (including calls and macros on the right
    /// side) while charging every newly appended byte and preserving exact value
    /// semantics whenever a call mutates `ns.attr` or another reference exists.
    fn try_append_in_place(&mut self, target: &Target, expr: &Expr) -> Result<bool> {
        let Target::Attr(ns_name, attr) = target else {
            return Ok(false);
        };
        let mut tail = Vec::new();
        let mut cur = expr;
        while let Expr::Binary(op @ (Binary::Add | Binary::Concat), left, right) = cur {
            tail.push((*op, right.as_ref()));
            cur = left.as_ref();
        }
        if tail.is_empty() {
            return Ok(false);
        }
        let Expr::Attr(base, field) = cur else {
            return Ok(false);
        };
        if !matches!(base.as_ref(), Expr::Name(n) if n == ns_name) || field != attr {
            return Ok(false);
        }
        let ns = match self.lookup(ns_name) {
            Value::Namespace(ref ns) => ns.clone(),
            _ => return Ok(false),
        };
        let ns_ptr = Arc::as_ptr(&ns.0) as usize;
        let key = (ns_ptr, attr.clone());
        let initially_pending = self
            .pending_strings
            .get(&key)
            .is_some_and(|e| e.weak_ns.strong_count() > 0);
        let initial_is_str = if initially_pending {
            true
        } else {
            let attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
            match attrs.iter().find(|(k, _)| k == attr).map(|(_, v)| v) {
                Some(Value::Str(a)) if Arc::strong_count(a) == 1 => true,
                Some(Value::List(a))
                    if Arc::strong_count(a) == 1
                        && tail.iter().all(|(op, _)| *op == Binary::Add) =>
                {
                    false
                }
                _ => return Ok(false),
            }
        };

        tail.reverse();
        self.active_appends.push(ActiveAppend {
            ns_ptr,
            attr: attr.clone(),
            saved: None,
        });
        let eval_res = (|| -> Result<Vec<(Binary, Value)>> {
            let mut vals = Vec::with_capacity(tail.len());
            for (op, e) in tail {
                self.tick()?;
                let val = self.eval(e)?;
                let incompatible = if initial_is_str {
                    op == Binary::Add && !matches!(val, Value::Str(_))
                } else {
                    !matches!(val, Value::List(_))
                };
                vals.push((op, val));
                if incompatible {
                    break;
                }
            }
            Ok(vals)
        })();
        let saved = self.active_appends.pop().and_then(|entry| entry.saved);
        let vals = eval_res?;

        if saved.is_none() {
            self.snapshot_active_append(&ns, attr)?;
            let pending_alive = self
                .pending_strings
                .get(&key)
                .is_some_and(|e| e.weak_ns.strong_count() > 0);
            if initial_is_str {
                let string_rhs_ok = vals
                    .iter()
                    .all(|(op, v)| *op == Binary::Concat || matches!(v, Value::Str(_)));
                if string_rhs_ok {
                    let unique_str = if pending_alive {
                        true
                    } else {
                        let attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                        attrs.iter().find(|(k, _)| k == attr).is_some_and(
                            |(_, v)| matches!(v, Value::Str(a) if Arc::strong_count(a) == 1),
                        )
                    };
                    if unique_str {
                        let mut parts = Vec::with_capacity(vals.len());
                        for (op, v) in &vals {
                            if let Value::Str(s) = v {
                                parts.push(s.clone());
                            } else if *op == Binary::Concat {
                                parts.push(self.display_value(v)?);
                            }
                        }
                        let added = parts
                            .iter()
                            .fold(0usize, |acc, s| acc.saturating_add(s.len()));
                        let added_chars = parts.iter().fold(0usize, |acc, s| {
                            acc.saturating_add(if s.is_ascii() {
                                s.len()
                            } else {
                                s.chars().count()
                            })
                        });
                        if !pending_alive {
                            let Some(existing) = ({
                                let mut attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                                attrs
                                    .iter_mut()
                                    .find(|(k, _)| k == attr)
                                    .map(|(_, v)| std::mem::take(v))
                            }) else {
                                return fail("unexpected namespace state");
                            };
                            let Value::Str(ref arc) = existing else {
                                return fail("unexpected namespace state");
                            };
                            let total = arc.len().saturating_add(added);
                            if total > MAX_OUTPUT {
                                let mut attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                                assign(&mut attrs, attr, existing);
                                return fail("a text is too long");
                            }
                            if let Err(err) = self
                                .steps
                                .charge(alloc_work(total))
                                .and_then(|()| self.check_live_budget(total))
                            {
                                let mut attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                                assign(&mut attrs, attr, existing);
                                return Err(err);
                            }
                            let existing_chars = if arc.is_ascii() {
                                arc.len()
                            } else {
                                arc.chars().count()
                            };
                            let mut buf = String::with_capacity(total);
                            buf.push_str(arc);
                            for s in &parts {
                                buf.push_str(s);
                            }
                            drop(existing);
                            let cap = buf.capacity();
                            if self.pending_strings.len() >= self.next_alloc_prune {
                                self.compact_live_bytes()?;
                            }
                            if let Some(old) = self.pending_strings.insert(
                                key,
                                PendingString {
                                    weak_ns: Arc::downgrade(&ns.0),
                                    buf,
                                    char_count: existing_chars.saturating_add(added_chars),
                                    cached: None,
                                },
                            ) {
                                self.pending_string_bytes =
                                    self.pending_string_bytes.saturating_sub(old.buf.capacity());
                            }
                            self.pending_string_bytes =
                                self.pending_string_bytes.saturating_add(cap);
                            self.check_live_budget(0)?;
                            return Ok(true);
                        }
                        let (cur_len, cur_cap) = self
                            .pending_strings
                            .get(&key)
                            .map_or((0, 0), |e| (e.buf.len(), e.buf.capacity()));
                        let new_len = cur_len.saturating_add(added);
                        if new_len > MAX_OUTPUT {
                            return fail("a text is too long");
                        }
                        self.steps.charge(alloc_work(added))?;
                        if let Some(entry) = self.pending_strings.get_mut(&key) {
                            entry.cached = None;
                        }
                        let growth_check = if new_len > cur_cap { new_len } else { added };
                        self.check_live_budget(growth_check)?;
                        let mut grew = false;
                        if let Some(entry) = self.pending_strings.get_mut(&key) {
                            let old_cap = entry.buf.capacity();
                            for s in &parts {
                                entry.buf.push_str(s);
                            }
                            entry.char_count = entry.char_count.saturating_add(added_chars);
                            let new_cap = entry.buf.capacity();
                            if new_cap != old_cap {
                                grew = new_cap > old_cap;
                                self.pending_string_bytes = self
                                    .pending_string_bytes
                                    .saturating_sub(old_cap)
                                    .saturating_add(new_cap);
                            }
                        }
                        if grew {
                            self.check_live_budget(0)?;
                        }
                        return Ok(true);
                    }
                }
            } else if !pending_alive
                && vals
                    .iter()
                    .all(|(op, v)| *op == Binary::Add && matches!(v, Value::List(_)))
            {
                let taken = {
                    let mut attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                    attrs
                        .iter_mut()
                        .find(|(k, _)| k == attr)
                        .filter(|(_, v)| matches!(v, Value::List(a) if Arc::strong_count(a) == 1))
                        .map(|(_, v)| std::mem::take(v))
                };
                if let Some(mut existing) = taken {
                    let added_items: usize = vals.iter().fold(0usize, |acc, (_, v)| {
                        acc.saturating_add(v.as_list().map_or(0, <[Value]>::len))
                    });
                    let cur_len = existing.as_list().map_or(0, <[Value]>::len);
                    let total = cur_len.saturating_add(added_items);
                    if total > MAX_COLLECTION {
                        let mut attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                        assign(&mut attrs, attr, existing);
                        return fail("a list is too long");
                    }
                    let added_bytes = added_items.saturating_mul(std::mem::size_of::<Value>());
                    let mut rhs_clean = self.clean_height_of(&existing);
                    let mut any_children = false;
                    let check = (|| -> Result<()> {
                        self.steps.charge(
                            added_items
                                .saturating_mul(3)
                                .saturating_add(alloc_work(added_bytes)),
                        )?;
                        self.check_live_budget(added_bytes)?;
                        for (_, v) in &vals {
                            let (h, has_ns) =
                                v.check_nesting(Some(ns_ptr), &mut self.steps, |tag, ptr| {
                                    clean_height_in(&self.tracked_allocs, tag, ptr)
                                })?;
                            if !has_ns {
                                rhs_clean =
                                    rhs_clean.zip(u16::try_from(h).ok()).map(|(a, b)| a.max(b));
                            } else {
                                rhs_clean = None;
                            }
                            if let Some(items) = v.as_list() {
                                if items.iter().any(value_has_children) {
                                    any_children = true;
                                }
                            }
                        }
                        Ok(())
                    })();
                    if let Err(err) = check {
                        let mut attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                        assign(&mut attrs, attr, existing);
                        return Err(err);
                    }
                    if let Value::List(ref mut arc) = existing {
                        let old_key = (VALUE_TAG_SEQ, Arc::as_ptr(arc) as usize);
                        if let Some(prev) = self.tracked_allocs.remove(&old_key) {
                            self.live_estimate = self.live_estimate.saturating_sub(prev.bytes);
                        }
                        let vec = Arc::make_mut(arc);
                        for (_, v) in vals {
                            if let Value::List(ref items) = v {
                                vec.extend(items.iter().cloned());
                            }
                        }
                        let new_bytes = vec
                            .len()
                            .saturating_mul(std::mem::size_of::<Value>())
                            .max(std::mem::size_of::<Vec<Value>>());
                        let new_key = (VALUE_TAG_SEQ, Arc::as_ptr(arc) as usize);
                        if let Some(prev) = self.tracked_allocs.insert(
                            new_key,
                            TrackedAlloc {
                                weak: TrackedWeak::Seq(Arc::downgrade(arc)),
                                bytes: new_bytes,
                                clean_height: rhs_clean,
                            },
                        ) {
                            self.live_estimate = self.live_estimate.saturating_sub(prev.bytes);
                        }
                        self.live_estimate = self.live_estimate.saturating_add(new_bytes);
                    }
                    {
                        let mut attrs = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                        assign(&mut attrs, attr, existing);
                    }
                    self.check_shared_namespace(&ns, any_children)?;
                    return Ok(true);
                }
            }
        }

        // Fallback: a call mutated `ns.attr`, another alias exists, or operand
        // types need normal evaluation.
        let mut acc = match saved {
            Some(prev) => prev,
            None => attribute(self, &Value::Namespace(ns), attr)?,
        };
        for (op, val) in vals {
            acc = binary(self, op, &acc, &val)?;
        }
        self.set(target, acc)?;
        Ok(true)
    }
}

/// An error when `value`, which `expr` gave, is undefined, since a template
/// cannot look inside such a value.
fn defined(value: &Value, expr: &Expr) -> Result<()> {
    if matches!(value, Value::Undefined) {
        return fail(format!("{} is undefined", name_of(expr)));
    }
    Ok(())
}

/// How a message names `expr`.
fn name_of(expr: &Expr) -> String {
    match expr {
        Expr::Name(name) => name.to_string(),
        Expr::Attr(base, name) => format!("{}.{name}", name_of(base)),
        Expr::Item(base, key) => match &**key {
            Expr::Const(key) => match key {
                Value::Str(key) => format!("{}[{:?}]", name_of(base), &**key),
                other => format!("{}[{}]", name_of(base), other.display()),
            },
            _ => format!("{}[...]", name_of(base)),
        },
        Expr::Call(callee, _) => format!("{}(...)", name_of(callee)),
        _ => "a value".into(),
    }
}

pub(super) fn lookup_dict<'a>(
    pairs: &'a Pairs,
    name: &str,
    steps: &mut Steps,
) -> Result<Option<&'a Value>> {
    steps.charge(pairs.len())?;
    for (k, v) in pairs {
        steps.charge(alloc_work(k.len().min(name.len())))?;
        if (std::ptr::eq(k.as_ptr(), name.as_ptr()) && k.len() == name.len()) || &**k == name {
            return Ok(Some(v));
        }
    }
    Ok(None)
}

pub(super) fn upsert_dict(
    machine: &mut Machine<'_>,
    pairs: &mut Pairs,
    bytes: &mut usize,
    key: Arc<str>,
    value: Value,
) -> Result<()> {
    machine.steps.charge(pairs.len().saturating_mul(STEP))?;
    for (k, slot) in pairs.iter_mut() {
        if Arc::ptr_eq(k, &key) {
            *slot = value;
            return Ok(());
        }
        machine.steps.charge(k.len().min(key.len()) / 16)?;
        if *k == key {
            *slot = value;
            return Ok(());
        }
    }
    if pairs.len() >= MAX_COLLECTION {
        return fail("a mapping is too long");
    }
    *bytes = bytes
        .saturating_add(key.len())
        .saturating_add(std::mem::size_of::<(Arc<str>, Value)>());
    machine.check_live_budget(*bytes)?;
    pairs.push((key, value));
    Ok(())
}

/// `value.name`: a method, or what an object holds under the name.
pub(super) fn attribute(
    machine: &mut Machine<'_>,
    value: &Value,
    name: &Arc<str>,
) -> Result<Value> {
    if builtins::has_method(value, name) {
        return Ok(Value::Callable(Callable::Method(
            Arc::new(value.clone()),
            name.clone(),
        )));
    }
    match value {
        Value::Namespace(ns) => {
            if let Some(val) = machine.read_pending_string(ns, name)? {
                return Ok(val);
            }
            let attributes = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(lookup_dict(&attributes, name, &mut machine.steps)?
                .cloned()
                .unwrap_or_default())
        }
        Value::Dict(pairs) => Ok(lookup_dict(pairs, name, &mut machine.steps)?
            .cloned()
            .unwrap_or_default()),
        _ => Ok(Value::Undefined),
    }
}

/// `value[key]`
fn item(machine: &mut Machine<'_>, value: &Value, key: &Value) -> Result<Value> {
    if let Value::Str(name) = key {
        if let Value::Dict(pairs) = value {
            if let Some(found) = lookup_dict(pairs, name, &mut machine.steps)? {
                return Ok(found.clone());
            }
            // As the reference does: a method when there is no such key.
            if builtins::has_method(value, name) {
                return Ok(Value::Callable(Callable::Method(
                    Arc::new(value.clone()),
                    name.clone(),
                )));
            }
            return Ok(Value::Undefined);
        }
        return attribute(machine, value, name);
    }
    let Some(index) = key.integer() else {
        return Ok(Value::Undefined);
    };
    let place = |len: usize| {
        let len = i64::try_from(len).unwrap_or(i64::MAX);
        usize::try_from(if index < 0 { index + len } else { index }).ok()
    };
    Ok(match value {
        Value::List(items) | Value::Tuple(items) => {
            let at = place(items.len());
            at.and_then(|i| items.get(i)).cloned().unwrap_or_default()
        }
        Value::Str(s) => {
            let found = if index >= 0 {
                let i = usize::try_from(index).unwrap_or(usize::MAX);
                machine.steps.charge(i.min(s.len()).saturating_mul(4))?;
                s.chars().nth(i)
            } else if let Some(Ok(back)) = index.checked_neg().map(usize::try_from) {
                machine.steps.charge(back.min(s.len()).saturating_mul(4))?;
                s.chars().rev().nth(back - 1)
            } else {
                None
            };
            found.map(|c| Value::str(c.to_string())).unwrap_or_default()
        }
        _ => Value::Undefined,
    })
}

/// `value[start:stop:step]` of a list or a string, by Python's rules.
fn slice(
    machine: &mut Machine<'_>,
    value: &Value,
    [start, stop, step]: [Option<i64>; 3],
) -> Result<Value> {
    machine.enter_op(&[value], None)?;
    let out = slice_inner(machine, value, [start, stop, step])?;
    machine.leave_op(&out)?;
    if matches!(value, Value::List(_) | Value::Tuple(_)) {
        if out.as_list().is_some_and(<[Value]>::is_empty) {
            machine.set_clean_height(&out, 1);
        } else if let Some(h) = machine.clean_height_of(value) {
            machine.set_clean_height(&out, h);
        }
    }
    Ok(out)
}

fn slice_inner(
    machine: &mut Machine<'_>,
    value: &Value,
    [start, stop, step]: [Option<i64>; 3],
) -> Result<Value> {
    let step = step.unwrap_or(1);
    if step == 0 {
        return fail("the step of a slice cannot be zero");
    }
    let picks = |len: usize| {
        let len = i64::try_from(len).unwrap_or(i64::MAX);
        let (low, high) = if step > 0 { (0, len) } else { (-1, len - 1) };
        let bound = |at: Option<i64>, default: i64| match at {
            None => default,
            Some(at) if at < 0 => at.saturating_add(len).max(low),
            Some(at) => at.min(high),
        };
        let (mut at, end) = if step > 0 {
            (bound(start, low), bound(stop, high))
        } else {
            (bound(start, high), bound(stop, low))
        };
        let mut out = Vec::new();
        while (step > 0 && at < end) || (step < 0 && at > end) {
            out.extend(usize::try_from(at).ok());
            at = at.saturating_add(step);
        }
        out
    };
    match value {
        Value::List(items) | Value::Tuple(items) => {
            let indices = picks(items.len());
            machine
                .check_live_budget(indices.len().saturating_mul(std::mem::size_of::<Value>()))?;
            let picked = indices
                .into_iter()
                .filter_map(|i| items.get(i).cloned())
                .collect();
            Ok(match value {
                Value::Tuple(_) => Value::tuple(picked),
                _ => Value::list(picked),
            })
        }
        Value::Str(s) => {
            if s.len() / 4 > MAX_COLLECTION
                || s.chars().take(MAX_COLLECTION + 1).count() > MAX_COLLECTION
            {
                return fail("a text is too long to slice");
            }
            machine.steps.charge(scan_work(s.len()))?;
            machine.check_live_budget(s.len().saturating_mul(4))?;
            let chars: Vec<char> = s.chars().collect();
            let text: String = picks(chars.len())
                .into_iter()
                .filter_map(|i| chars.get(i))
                .collect();
            Ok(Value::str(text))
        }
        other => fail(format!("{} has no slices", other.kind())),
    }
}

/// `left op right` by Python's rules.
pub(super) fn binary(
    machine: &mut Machine<'_>,
    op: Binary,
    left: &Value,
    right: &Value,
) -> Result<Value> {
    machine.enter_op(&[left, right], None)?;
    let out = binary_inner(machine, op, left, right)?;
    machine.leave_op(&out)?;
    if matches!(
        (op, left, right),
        (Binary::Add, Value::List(_), Value::List(_))
            | (Binary::Add, Value::Tuple(_), Value::Tuple(_))
    ) {
        if let (Some(ha), Some(hb)) = (
            machine.clean_height_of(left),
            machine.clean_height_of(right),
        ) {
            machine.set_clean_height(&out, ha.max(hb));
        } else {
            machine.record_nesting(&out)?;
        }
    }
    Ok(out)
}

fn binary_inner(
    machine: &mut Machine<'_>,
    op: Binary,
    left: &Value,
    right: &Value,
) -> Result<Value> {
    if op == Binary::Concat {
        let a = machine.display_value(left)?;
        let b = machine.display_value(right)?;
        let total = a.len().saturating_add(b.len());
        if total > MAX_OUTPUT {
            return fail("a text is too long");
        }
        machine.steps.check_additional(alloc_work(total))?;
        machine.check_live_budget(total)?;
        let mut out = String::with_capacity(total);
        out.push_str(&a);
        out.push_str(&b);
        return Ok(Value::str(out));
    }
    match (op, left, right) {
        (Binary::Add, Value::Str(a), Value::Str(b)) => {
            let total = a.len().saturating_add(b.len());
            if total > MAX_OUTPUT {
                return fail("a text is too long");
            }
            machine.steps.check_additional(alloc_work(total))?;
            machine.check_live_budget(total)?;
            let mut out = String::with_capacity(total);
            out.push_str(a);
            out.push_str(b);
            return Ok(Value::str(out));
        }
        (Binary::Add, Value::List(a), Value::List(b))
        | (Binary::Add, Value::Tuple(a), Value::Tuple(b)) => {
            let is_tuple = matches!(left, Value::Tuple(_));
            let total = a.len().saturating_add(b.len());
            if total > MAX_COLLECTION {
                return fail(if is_tuple {
                    "a tuple is too long"
                } else {
                    "a list is too long"
                });
            }
            let bytes = total.saturating_mul(std::mem::size_of::<Value>());
            machine.steps.check_additional(alloc_work(bytes))?;
            machine.check_live_budget(bytes)?;
            let items = a.iter().chain(&**b).cloned().collect();
            return Ok(if is_tuple {
                Value::tuple(items)
            } else {
                Value::list(items)
            });
        }
        (Binary::Mul, Value::Str(s), n) | (Binary::Mul, n, Value::Str(s)) => {
            if let Some(n) = n.integer() {
                let n = usize::try_from(n).unwrap_or(0);
                let total = s.len().saturating_mul(n);
                if total > MAX_OUTPUT {
                    return fail("a text is repeated too often");
                }
                machine.steps.check_additional(alloc_work(total))?;
                machine.check_live_budget(total)?;
                return Ok(Value::str(s.repeat(n)));
            }
        }
        _ => {}
    }
    let sign = match op {
        Binary::Add => "+",
        Binary::Sub => "-",
        Binary::Mul => "*",
        Binary::Div => "/",
        Binary::FloorDiv => "//",
        Binary::Mod => "%",
        Binary::Pow => "**",
        Binary::Concat => "~",
    };
    let (Some(x), Some(y)) = (left.number(), right.number()) else {
        return fail(format!(
            "{sign} does not work between {} and {}",
            left.kind(),
            right.kind()
        ));
    };
    if y == 0.0 && matches!(op, Binary::Div | Binary::FloorDiv | Binary::Mod) {
        return fail("a division by zero");
    }
    if let (Some(a), Some(b)) = (left.integer(), right.integer()) {
        let whole = match op {
            Binary::Add => a.checked_add(b),
            Binary::Sub => a.checked_sub(b),
            Binary::Mul => a.checked_mul(b),
            // Rounded down, and a remainder with the sign of the divisor.
            Binary::FloorDiv => a
                .checked_div(b)
                .map(|q| q - i64::from(a % b != 0 && ((a % b < 0) != (b < 0)))),
            Binary::Mod => a.checked_rem(b).map(|r| {
                if r != 0 && (r < 0) != (b < 0) {
                    r + b
                } else {
                    r
                }
            }),
            Binary::Pow => u32::try_from(b).ok().and_then(|b| a.checked_pow(b)),
            Binary::Div | Binary::Concat => None,
        };
        if let Some(whole) = whole {
            return Ok(Value::Int(whole));
        }
    }
    Ok(Value::Float(match op {
        Binary::Add => x + y,
        Binary::Sub => x - y,
        Binary::Mul => x * y,
        Binary::Div => x / y,
        Binary::FloorDiv => (x / y).floor(),
        Binary::Mod => x - y * (x / y).floor(),
        Binary::Pow => x.powf(y),
        Binary::Concat => f64::NAN,
    }))
}

/// The order of two values that have one.
pub(super) fn order(left: &Value, right: &Value, steps: &mut Steps) -> Result<Ordering> {
    order_at(left, right, 0, steps)
}

fn order_at(left: &Value, right: &Value, depth: usize, steps: &mut Steps) -> Result<Ordering> {
    steps.charge(STEP)?;
    if depth > MAX_VALUE_DEPTH {
        return fail("a value nests too deeply");
    }
    let found = match (left, right) {
        (Value::Str(a), Value::Str(b)) => {
            if Arc::ptr_eq(a, b) {
                return Ok(Ordering::Equal);
            }
            steps.charge(a.len().min(b.len()) / 16)?;
            Some(a.cmp(b))
        }
        (Value::List(a), Value::List(b)) | (Value::Tuple(a), Value::Tuple(b)) => {
            for (a, b) in a.iter().zip(&**b) {
                if !a.equals_checked(b, steps)? {
                    return order_at(a, b, depth + 1, steps);
                }
            }
            Some(a.len().cmp(&b.len()))
        }
        _ => match (left.integer(), right.integer()) {
            (Some(a), Some(b)) => Some(a.cmp(&b)),
            _ => left
                .number()
                .zip(right.number())
                .and_then(|(a, b)| a.partial_cmp(&b)),
        },
    };
    match found {
        Some(order) => Ok(order),
        None => fail(format!(
            "{} and {} have no order",
            left.kind(),
            right.kind()
        )),
    }
}

pub(super) fn compare(
    machine: &mut Machine<'_>,
    op: Compare,
    left: &Value,
    right: &Value,
) -> Result<bool> {
    machine.enter_op(&[left, right], None)?;
    Ok(match op {
        Compare::Eq => left.equals_checked(right, &mut machine.steps)?,
        Compare::Ne => !left.equals_checked(right, &mut machine.steps)?,
        Compare::Lt => order(left, right, &mut machine.steps)?.is_lt(),
        Compare::Le => order(left, right, &mut machine.steps)?.is_le(),
        Compare::Gt => order(left, right, &mut machine.steps)?.is_gt(),
        Compare::Ge => order(left, right, &mut machine.steps)?.is_ge(),
        Compare::In => contains(right, left, &mut machine.steps)?,
        Compare::NotIn => !contains(right, left, &mut machine.steps)?,
    })
}

/// Whether `value in container`.
fn contains(container: &Value, value: &Value, steps: &mut Steps) -> Result<bool> {
    match container {
        Value::Undefined => Ok(false),
        Value::Str(text) => match value {
            Value::Str(part) => {
                steps.charge(scan_work(text.len()))?;
                Ok(text.contains(&**part))
            }
            other => fail(format!("{} cannot be in a string", other.kind())),
        },
        Value::List(items) | Value::Tuple(items) => {
            for item in items.iter() {
                if item.equals_checked(value, steps)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Value::Dict(pairs) => match value.as_str() {
            Some(key) => Ok(lookup_dict(pairs, key, steps)?.is_some()),
            None => Ok(false),
        },
        other => fail(format!("nothing can be in {}", other.kind())),
    }
}
