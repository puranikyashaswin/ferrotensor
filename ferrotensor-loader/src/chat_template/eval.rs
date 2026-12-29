//! Runs the statements of a template.

use super::builtins;
use super::parse::{Args, Binary, Compare, Expr, Macro, Stmt, Target};
use super::value::{find, Callable, Namespace, Value, MAX_VALUE_DEPTH};
use super::TemplateError;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

pub(super) type Result<T> = std::result::Result<T, TemplateError>;

/// How deep macros may call each other, which bounds the stack.
const MAX_CALLS: usize = 40;

/// The most bytes a template or intermediate string may hold.
pub(super) const MAX_OUTPUT: usize = 256 << 20;

/// The most elements an intermediate list or tuple concatenation may hold.
pub(super) const MAX_COLLECTION: usize = 1_000_000;

/// The most evaluation steps a single template render may execute.
const MAX_STEPS: usize = 1_000_000;

/// The steps each new text or tuple takes where one call makes many, as making
/// and dropping one costs several comparisons.
pub(super) const MADE_STEPS: usize = 4;

/// The most values a single render may compare, order, copy, print or write as
/// JSON, with one more for each 256 bytes of text compared, copied or searched
/// with `in`, and each 16 bytes of text written, read by the character, searched
/// by a method or copied in pieces over 8 MiB. A change of case takes one for
/// each 16 bytes of ASCII and one for each byte of other text, and a lookup one
/// for each 16 names it passes over. It is apart from [`MAX_STEPS`] so that a
/// long chat may scan all its messages once for each of them: 4,001 messages
/// take 16 million values with `selectattr` and 20 million with `in`.
const MAX_WALK_STEPS: usize = 32_000_000;

pub(super) fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(TemplateError::new(message))
}

/// Variables by name; there are few in a scope.
type Scope = super::value::Pairs;

/// Takes one of the steps a render has left, of its statements and expressions
/// or of its walks over values.
pub(super) fn step(steps: &mut usize) -> Result<()> {
    take(steps, 1)
}

/// Takes `n` steps, before the work that they pay for.
pub(super) fn take(steps: &mut usize, n: usize) -> Result<()> {
    let Some(rest) = steps.checked_sub(n) else {
        return fail("the template runs too many steps");
    };
    *steps = rest;
    Ok(())
}

/// Takes the steps that comparing `bytes` of text costs.
pub(super) fn compared_text(steps: &mut usize, bytes: usize) {
    *steps = steps.saturating_sub(bytes >> 8);
}

/// Takes the steps that passing over `pairs` names in search of `name` costs.
/// A small mapping costs nothing.
pub(super) fn passed_names(steps: &mut usize, pairs: usize, name: &str) -> Result<()> {
    take(
        steps,
        (pairs >> 4).saturating_add(pairs.saturating_mul(name.len()) >> 8),
    )
}

/// Takes the steps of copying or searching `bytes` of text. Over 8 MiB it
/// is past the caches, and as slow as writing.
pub(super) fn copied_text(steps: &mut usize, bytes: usize) -> Result<()> {
    take(steps, bytes >> if bytes > 8 << 20 { 4 } else { 8 })
}

/// Takes the steps of reading `bytes` of text one character at a time.
pub(super) fn rewritten_text(steps: &mut usize, bytes: usize) -> Result<()> {
    take(steps, bytes >> 4)
}

/// Takes the steps of changing the case of `text` and the like, letter by
/// letter. ASCII goes many times faster than other text.
pub(super) fn letters_text(steps: &mut usize, text: &str) -> Result<()> {
    take(steps, text.len() >> if text.is_ascii() { 4 } else { 0 })
}

/// Takes the steps that writing `bytes` of text costs, which is far slower.
pub(super) fn written_text(steps: &mut usize, bytes: usize) {
    *steps = steps.saturating_sub(bytes >> 4);
}

fn assign(scope: &mut Scope, name: &Arc<str>, value: Value, steps: &mut usize) -> Result<()> {
    let at = scope.iter().position(|(k, _)| k == name);
    passed_names(steps, at.unwrap_or(scope.len()), name)?;
    match at {
        Some(at) => scope[at].1 = value,
        None => scope.push((name.clone(), value)),
    }
    Ok(())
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

#[derive(Clone, Copy)]
enum SpanSlot {
    Empty,
    One(usize, usize),
    Many,
}

impl SpanSlot {
    fn record(&mut self, start: usize, end: usize) {
        if end > start {
            *self = match *self {
                Self::Empty => Self::One(start, end),
                Self::One(..) | Self::Many => Self::Many,
            };
        }
    }

    fn resolve(self) -> Option<(usize, usize)> {
        match self {
            Self::One(s, e) => Some((s, e)),
            Self::Empty | Self::Many => None,
        }
    }
}

/// Tracks `(start_byte, end_byte)` in the top-level output for each input
/// message dict iterated by a `{% for %}` loop, plus any explicit
/// `{% generation %}...{% endgeneration %}` block inside that iteration.
struct SpanTracker {
    ptrs: HashMap<usize, usize>,
    spans: Vec<SpanSlot>,
    generation_spans: Vec<SpanSlot>,
    active_msg: Option<usize>,
}

/// A template as it runs.
pub(super) struct Machine<'a> {
    /// The variables the caller gave.
    context: &'a [(String, Value)],
    /// The template's own variables, then those of each block inside.
    scopes: Vec<Scope>,
    /// All namespaces created during this render, cleared on exit to break any
    /// cycle and checked on nested namespace mutations.
    namespaces: Vec<Namespace>,
    calls: usize,
    /// The steps the render has left.
    pub(super) steps: usize,
    /// The steps its walks over values have left.
    pub(super) walk_steps: usize,
    /// Seconds since 1970, for `strftime_now`.
    now: u64,
    /// Nesting depth inside `captured` (`{% set %}...{% endset %}` / `{% filter %}`),
    /// so span tracking only records writes to the top-level output buffer.
    capture_depth: usize,
    span_tracker: Option<SpanTracker>,
}

impl<'a> Machine<'a> {
    pub(super) fn new(context: &'a [(String, Value)], now: u64) -> Self {
        Self {
            context,
            scopes: vec![Scope::new()],
            namespaces: Vec::new(),
            calls: 0,
            steps: MAX_STEPS,
            walk_steps: MAX_WALK_STEPS,
            now,
            capture_depth: 0,
            span_tracker: None,
        }
    }

    pub(super) fn new_namespace(&mut self, attributes: Scope) -> Value {
        let ns = Namespace(Arc::new(Mutex::new(attributes)));
        self.namespaces.push(ns.clone());
        Value::Namespace(ns)
    }

    pub(super) fn new_with_spans(
        context: &'a [(String, Value)],
        now: u64,
        msg_ptrs: Vec<Option<usize>>,
    ) -> Self {
        let len = msg_ptrs.len();
        let ptrs = msg_ptrs
            .into_iter()
            .enumerate()
            .filter_map(|(idx, p)| p.map(|addr| (addr, idx)))
            .collect();
        let mut m = Self::new(context, now);
        m.span_tracker = Some(SpanTracker {
            ptrs,
            spans: vec![SpanSlot::Empty; len],
            generation_spans: vec![SpanSlot::Empty; len],
            active_msg: None,
        });
        m
    }

    pub(super) fn take_spans(&mut self) -> super::MessageSpans {
        let Some(t) = self.span_tracker.take() else {
            return super::MessageSpans::default();
        };
        super::MessageSpans {
            turns: t.spans.into_iter().map(SpanSlot::resolve).collect(),
            generations: t
                .generation_spans
                .into_iter()
                .map(SpanSlot::resolve)
                .collect(),
        }
    }

    pub(super) fn tick(&mut self) -> Result<()> {
        step(&mut self.steps)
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
        for ns in self.namespaces.drain(..) {
            ns.0.lock().unwrap_or_else(PoisonError::into_inner).clear();
        }
        res?;
        Ok(out)
    }

    fn lookup(&mut self, name: &str) -> Result<Value> {
        let mut passed = 0;
        let own = self.scopes.iter().rev().flatten();
        let mut found = own
            .inspect(|_| passed += 1)
            .find(|(k, _)| &**k == name)
            .map(|(_, value)| value.clone());
        if found.is_none() {
            let given = self.context.iter().inspect(|_| passed += 1);
            found = { given }
                .find(|(k, _)| k == name)
                .map(|(_, value)| value.clone());
        }
        passed_names(&mut self.walk_steps, passed, name)?;
        Ok(found.unwrap_or_else(|| {
            builtins::function(name)
                .map_or(Value::Undefined, |f| Value::Callable(Callable::Function(f)))
        }))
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
                if let Some(scope) = self.scopes.last_mut() {
                    assign(scope, name, value, &mut self.walk_steps)?;
                }
                Ok(())
            }
            Target::Attr(name, attribute) => match self.lookup(name)? {
                Value::Namespace(ref ns) => {
                    let ns_ptr = Arc::as_ptr(&ns.0) as usize;
                    let has_ns = value.check_nesting(Some(ns_ptr), &mut self.walk_steps)?;
                    {
                        let mut attributes = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
                        assign(&mut attributes, attribute, value, &mut self.walk_steps)?;
                    }
                    // Held by its variable, the list of this render and `ns`
                    // alone, it lies inside no other value, and the check of
                    // `value` above covers all that is below it.
                    if has_ns && Arc::strong_count(&ns.0) > 3 {
                        self.steps = self.steps.saturating_sub(self.namespaces.len());
                        self.tick()?;
                        Value::check_namespaces(&self.namespaces, &mut self.walk_steps)?;
                    }
                    Ok(())
                }
                other => fail(format!(
                    "{name}.{attribute} cannot be set: {name} is {}, not a namespace",
                    other.kind()
                )),
            },
            Target::Tuple(targets) => {
                let items = value.items(&mut self.walk_steps)?;
                if items.len() != targets.len() {
                    return fail(format!(
                        "{} values cannot be unpacked into {} names",
                        items.len(),
                        targets.len()
                    ));
                }
                targets
                    .iter()
                    .zip(items.iter().cloned())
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
        for stmt in body {
            match self.statement(stmt, out)? {
                Flow::Next => {}
                other => return Ok(other),
            }
            if out.len() > MAX_OUTPUT {
                return fail("the template prints too much text");
            }
        }
        Ok(Flow::Next)
    }

    fn statement(&mut self, stmt: &Stmt, out: &mut String) -> Result<Flow> {
        self.tick()?;
        match stmt {
            Stmt::Text(text) => out.push_str(text),
            Stmt::Print(value) => match self.eval(value)? {
                Value::Str(ref s) => out.push_str(s),
                other => out.push_str(&other.display_within(&mut self.walk_steps)?),
            },
            Stmt::If(branches, otherwise) => {
                for (test, body) in branches {
                    if self.eval(test)?.truthy() {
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
                let mut items = self.eval(items)?.items(&mut self.walk_steps)?;
                if let Some(filter) = filter {
                    let mut kept = Vec::with_capacity(items.len());
                    for item in items.iter() {
                        self.tick()?;
                        self.scopes.push(Scope::new());
                        let keep = self
                            .set(target, item.clone())
                            .and_then(|()| self.eval(filter));
                        self.scopes.pop();
                        if keep?.truthy() {
                            kept.push(item.clone());
                        }
                    }
                    items = Arc::new(kept);
                }
                if items.is_empty() {
                    return self.scoped(Scope::new(), otherwise, out);
                }
                return self.repeat(target, &items, body, out);
            }
            Stmt::Set(target, value) => {
                let value = self.eval(value)?;
                self.set(target, value)?;
            }
            Stmt::SetBlock(target, filter, body) => {
                let text = self.captured(filter.as_ref(), body)?;
                self.set(target, text)?;
            }
            Stmt::FilterBlock(filter, body) => {
                let text = self.captured(Some(filter), body)?;
                out.push_str(&text.display_within(&mut self.walk_steps)?);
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
            Stmt::Generation(body) => {
                let tracked_gen = if self.capture_depth == 0 {
                    self.span_tracker.as_ref().and_then(|t| t.active_msg)
                } else {
                    None
                };
                let start = out.len();
                let flow = self.scoped(Scope::new(), body, out);
                let end = out.len();
                if let (Some(idx), Some(tracker)) = (tracked_gen, self.span_tracker.as_mut()) {
                    tracker.generation_spans[idx].record(start, end);
                }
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
        self.capture_depth += 1;
        let res = self.scoped(Scope::new(), body, &mut text);
        self.capture_depth -= 1;
        res?;
        copied_text(&mut self.walk_steps, text.len())?;
        let text = Value::str(text);
        match filter {
            Some(filter) => self.block_filter(filter, text),
            None => Ok(text),
        }
    }

    /// The filters of a block, whose innermost one has no value of its own.
    fn block_filter(&mut self, filter: &Expr, text: Value) -> Result<Value> {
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

    fn repeat(
        &mut self,
        target: &Target,
        items: &[Value],
        body: &[Stmt],
        out: &mut String,
    ) -> Result<Flow> {
        let count = items.len();
        let int = |n: usize| Value::Int(i64::try_from(n).unwrap_or(i64::MAX));
        let name: Arc<str> = Arc::from("loop");
        for (i, item) in items.iter().enumerate() {
            self.tick()?;
            let near = |at: Option<usize>| {
                let item = at.and_then(|at| items.get(at));
                item.cloned().unwrap_or_default()
            };
            let state = Value::dict([
                ("index", int(i + 1)),
                ("index0", int(i)),
                ("first", Value::Bool(i == 0)),
                ("last", Value::Bool(i + 1 == count)),
                ("length", int(count)),
                ("revindex", int(count - i)),
                ("revindex0", int(count - i - 1)),
                ("previtem", near(i.checked_sub(1))),
                ("nextitem", near(Some(i + 1))),
            ]);
            let tracked_idx = if self.capture_depth == 0 {
                if let (Some(tracker), Value::Dict(arc)) = (&self.span_tracker, item) {
                    tracker.ptrs.get(&(Arc::as_ptr(arc) as usize)).copied()
                } else {
                    None
                }
            } else {
                None
            };
            let prev_active = tracked_idx.and_then(|idx| {
                self.span_tracker
                    .as_mut()
                    .map(|tracker| tracker.active_msg.replace(idx))
            });
            let start = out.len();
            self.scopes.push(vec![(name.clone(), state)]);
            let flow = self
                .set(target, item.clone())
                .and_then(|()| self.statements(body, out));
            self.scopes.pop();
            let end = out.len();
            if let (Some(prev), Some(tracker)) = (prev_active, self.span_tracker.as_mut()) {
                tracker.active_msg = prev;
            }
            if let (Some(idx), Some(tracker)) = (tracked_idx, self.span_tracker.as_mut()) {
                tracker.spans[idx].record(start, end);
            }
            if let Flow::Break = flow? {
                break;
            }
        }
        Ok(Flow::Next)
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
        self.tick()?;
        Ok(match expr {
            Expr::Const(value) => value.clone(),
            Expr::Name(name) => self.lookup(name)?,
            Expr::List(items) | Expr::Tuple(items) => {
                let values = items
                    .iter()
                    .map(|item| self.eval(item))
                    .collect::<Result<_>>()?;
                let built = match expr {
                    Expr::Tuple(_) => Value::tuple(values),
                    _ => Value::list(values),
                };
                built.check_nesting(None, &mut self.walk_steps)?;
                built
            }
            Expr::Dict(pairs) => {
                let mut out = Vec::with_capacity(pairs.len());
                for (key, value) in pairs {
                    let key = self.eval(key)?.display_within(&mut self.walk_steps)?;
                    out.push((key, self.eval(value)?));
                }
                let built = Value::dict(out);
                built.check_nesting(None, &mut self.walk_steps)?;
                built
            }
            Expr::Attr(base, name) => {
                let value = self.eval(base)?;
                defined(&value, base)?;
                attribute(&value, name, &mut self.walk_steps)?
            }
            Expr::Item(base, key) => {
                let value = self.eval(base)?;
                defined(&value, base)?;
                let key = self.eval(key)?;
                if let (Value::Str(s), Some(_)) = (&value, key.integer()) {
                    rewritten_text(&mut self.walk_steps, s.len())?;
                }
                item(&value, &key, &mut self.walk_steps)?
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
                slice(&value, bounds, &mut self.walk_steps)?
            }
            Expr::Call(callee, args) => {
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
            Expr::Filter(value, name, args) => {
                let value = match value {
                    Some(value) => self.eval(value)?,
                    None => return fail(format!("the filter {name} has no value")),
                };
                let args = self.given(args)?;
                builtins::filter(self, name, value, args)?
            }
            Expr::Test(value, name, args) => {
                let value = self.eval(value)?;
                let args = args
                    .iter()
                    .map(|arg| self.eval(arg))
                    .collect::<Result<Vec<_>>>()?;
                Value::Bool(builtins::test(name, &value, &args, &mut self.walk_steps)?)
            }
            Expr::Not(value) => Value::Bool(!self.eval(value)?.truthy()),
            Expr::Neg(value) => match self.eval(value)? {
                Value::Float(x) => Value::Float(-x),
                other => match other.integer().and_then(i64::checked_neg) {
                    Some(n) => Value::Int(n),
                    None => return fail(format!("{} has no negative", other.kind())),
                },
            },
            Expr::Plus(value) => {
                let value = self.eval(value)?;
                if value.number().is_none() {
                    return fail(format!("+ cannot stand before {}", value.kind()));
                }
                value
            }
            Expr::Binary(op, left, right) => {
                let left = self.eval(left)?;
                let right = self.eval(right)?;
                binary(*op, &left, &right, &mut self.walk_steps)?
            }
            Expr::And(left, right) => {
                let left = self.eval(left)?;
                if left.truthy() {
                    self.eval(right)?
                } else {
                    left
                }
            }
            Expr::Or(left, right) => {
                let left = self.eval(left)?;
                if left.truthy() {
                    left
                } else {
                    self.eval(right)?
                }
            }
            Expr::If(then, test, otherwise) => {
                if self.eval(test)?.truthy() {
                    self.eval(then)?
                } else {
                    match otherwise {
                        Some(otherwise) => self.eval(otherwise)?,
                        None => Value::Undefined,
                    }
                }
            }
            Expr::Compare(first, rest) => {
                let mut left = self.eval(first)?;
                for (op, right) in rest {
                    let right = self.eval(right)?;
                    if !compare(*op, &left, &right, &mut self.walk_steps)? {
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
            Callable::Method(value, name) => {
                builtins::method(value, name, args, &mut self.walk_steps)
            }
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
        self.scopes.push(Scope::new());
        self.calls += 1;
        self.capture_depth += 1;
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
        self.capture_depth -= 1;
        self.calls -= 1;
        self.scopes.truncate(1);
        self.scopes.extend(inner);
        run?;
        copied_text(&mut self.walk_steps, out.len())?;
        Ok(Value::str(out))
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

/// `value.name`: a method, or what an object holds under the name.
pub(super) fn attribute(value: &Value, name: &Arc<str>, steps: &mut usize) -> Result<Value> {
    // Only the loop object has `cycle`, so a mapping is searched to tell.
    if let (Value::Dict(pairs), "cycle") = (value, &**name) {
        passed_names(steps, pairs.len(), name)?;
    }
    if builtins::has_method(value, name) {
        let method = Callable::Method(Arc::new(value.clone()), name.clone());
        return Ok(Value::Callable(method));
    }
    Ok(match value {
        Value::Namespace(ns) => {
            let attributes = ns.0.lock().unwrap_or_else(PoisonError::into_inner);
            let found = find(&attributes, name, steps)?;
            found.cloned().unwrap_or_default()
        }
        other => other.get_within(name, steps)?.cloned().unwrap_or_default(),
    })
}

/// `value[key]`
fn item(value: &Value, key: &Value, steps: &mut usize) -> Result<Value> {
    if let Value::Str(name) = key {
        return match value.get_within(name, steps)? {
            Some(found) => Ok(found.clone()),
            // As the reference does: an attribute when there is no such key.
            None => attribute(value, name, steps),
        };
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
            let at = place(s.chars().count());
            at.and_then(|i| s.chars().nth(i))
                .map(|c| Value::str(c.to_string()))
                .unwrap_or_default()
        }
        _ => Value::Undefined,
    })
}

/// `value[start:stop:step]` of a list or a string, by Python's rules.
fn slice(value: &Value, [start, stop, step]: [Option<i64>; 3], steps: &mut usize) -> Result<Value> {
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
        let span = if step > 0 {
            end.saturating_sub(at)
        } else {
            at.saturating_sub(end)
        };
        // Counted first, so that a list pays before it is built.
        let count = usize::try_from(span.max(0).unsigned_abs().div_ceil(step.unsigned_abs()));
        (0..count.unwrap_or(usize::MAX)).map(move |_| {
            let found = usize::try_from(at).unwrap_or(usize::MAX);
            at = at.saturating_add(step);
            found
        })
    };
    match value {
        Value::List(items) | Value::Tuple(items) => {
            let picked = picks(items.len());
            take(steps, picked.len())?;
            let picked = picked.map(|i| items[i].clone()).collect();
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
            rewritten_text(steps, s.len())?;
            let chars: Vec<char> = s.chars().collect();
            let text: String = picks(chars.len()).filter_map(|i| chars.get(i)).collect();
            Ok(Value::str(text))
        }
        other => fail(format!("{} has no slices", other.kind())),
    }
}

/// `left op right` by Python's rules.
pub(super) fn binary(op: Binary, left: &Value, right: &Value, steps: &mut usize) -> Result<Value> {
    if op == Binary::Concat {
        let a = left.display_within(steps)?;
        let b = right.display_within(steps)?;
        if a.len().saturating_add(b.len()) > MAX_OUTPUT {
            return fail("a text is too long");
        }
        return Ok(Value::str(a + &b));
    }
    match (op, left, right) {
        (Binary::Add, Value::Str(a), Value::Str(b)) => {
            if a.len().saturating_add(b.len()) > MAX_OUTPUT {
                return fail("a text is too long");
            }
            copied_text(steps, a.len() + b.len())?;
            return Ok(Value::str(format!("{a}{b}")));
        }
        (Binary::Add, Value::List(a), Value::List(b)) => {
            if a.len().saturating_add(b.len()) > MAX_COLLECTION {
                return fail("a list is too long");
            }
            // A joined list is no deeper than its parts, and needs no walk.
            take(steps, a.len() + b.len())?;
            return Ok(Value::list(a.iter().chain(&**b).cloned().collect()));
        }
        (Binary::Add, Value::Tuple(a), Value::Tuple(b)) => {
            if a.len().saturating_add(b.len()) > MAX_COLLECTION {
                return fail("a tuple is too long");
            }
            take(steps, a.len() + b.len())?;
            return Ok(Value::tuple(a.iter().chain(&**b).cloned().collect()));
        }
        (Binary::Mul, Value::Str(s), n) | (Binary::Mul, n, Value::Str(s)) => {
            if let Some(n) = n.integer() {
                let n = usize::try_from(n).unwrap_or(0);
                if s.len().saturating_mul(n) > MAX_OUTPUT {
                    return fail("a text is repeated too often");
                }
                copied_text(steps, s.len() * n)?;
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
pub(super) fn order(left: &Value, right: &Value, steps: &mut usize) -> Result<Ordering> {
    order_at(left, right, 0, steps)
}

fn order_at(left: &Value, right: &Value, depth: usize, steps: &mut usize) -> Result<Ordering> {
    step(steps)?;
    if depth > MAX_VALUE_DEPTH {
        return fail("a value nests too deeply");
    }
    let found = match (left, right) {
        (Value::Str(a), Value::Str(b)) => {
            compared_text(steps, a.len().min(b.len()));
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

pub(super) fn compare(op: Compare, left: &Value, right: &Value, steps: &mut usize) -> Result<bool> {
    Ok(match op {
        Compare::Eq => left.equals_checked(right, steps)?,
        Compare::Ne => !left.equals_checked(right, steps)?,
        Compare::Lt => order(left, right, steps)?.is_lt(),
        Compare::Le => order(left, right, steps)?.is_le(),
        Compare::Gt => order(left, right, steps)?.is_gt(),
        Compare::Ge => order(left, right, steps)?.is_ge(),
        Compare::In => contains(right, left, steps)?,
        Compare::NotIn => !contains(right, left, steps)?,
    })
}

/// The places in `text` where a match of `part` could begin: those with its
/// first byte and, when its last byte is another one, that byte as far on as in
/// `part`. A part of one byte has none to count.
fn match_starts(text: &[u8], part: &[u8]) -> usize {
    let [first, .., last] = part else {
        return 0;
    };
    let far = if last == first { 0 } else { part.len() - 1 };
    let (other, later) = (part[far], text.get(far..).unwrap_or_default());
    let fits = |(a, b): (&u8, &u8)| u8::from(a == first) & u8::from(*b == other);
    // Summed in bytes, 255 at a time, so that it is many at once.
    let blocks = text.chunks(255).zip(later.chunks(255));
    blocks
        .map(|(a, b)| usize::from(a.iter().zip(b).map(fits).sum::<u8>()))
        .sum()
}

/// Whether `value in container`.
fn contains(container: &Value, value: &Value, steps: &mut usize) -> Result<bool> {
    match container {
        Value::Undefined => Ok(false),
        Value::Str(text) => match value {
            Value::Str(part) => {
                // A short part is found with vector instructions. It takes one
                // step more for each 8 places where a match could begin.
                if part.len() > 32 {
                    rewritten_text(steps, text.len().saturating_add(part.len()))?;
                } else {
                    copied_text(steps, text.len())?;
                    take(steps, match_starts(text.as_bytes(), part.as_bytes()) >> 3)?;
                }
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
        Value::Dict(_) => match value.as_str() {
            Some(key) => Ok(container.get_within(key, steps)?.is_some()),
            None => Ok(false),
        },
        other => fail(format!("nothing can be in {}", other.kind())),
    }
}
