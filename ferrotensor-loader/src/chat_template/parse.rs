//! From the text of a template to its statements, by the rules of Jinja2 with
//! `trim_blocks` and `lstrip_blocks` on, as Hugging Face renders chat templates.

use super::value::Value;
use super::TemplateError;
use std::collections::VecDeque;
use std::sync::Arc;

type Result<T> = std::result::Result<T, TemplateError>;

/// How deep expressions and blocks may nest, which bounds the parser's stack.
const MAX_DEPTH: usize = 60;
/// Maximum flat operator/postfix/filter chain length and total expression AST
/// height, bounding `Drop` stack usage (flat chains evaluate iteratively;
/// nested expressions and blocks are bounded at runtime by `MAX_EVAL_DEPTH = 128`).
const MAX_CHAIN: usize = 256;

fn check_expr_depth(expr: &Expr, depth: usize, line: usize) -> Result<()> {
    if depth > MAX_CHAIN {
        return error(line, "an expression nests too deeply");
    }
    let next = depth + 1;
    match expr {
        Expr::Const(_) | Expr::Name(_) => Ok(()),
        Expr::List(items) | Expr::Tuple(items) => {
            for item in items {
                check_expr_depth(item, next, line)?;
            }
            Ok(())
        }
        Expr::Dict(pairs) => {
            for (k, v) in pairs {
                check_expr_depth(k, next, line)?;
                check_expr_depth(v, next, line)?;
            }
            Ok(())
        }
        Expr::Attr(base, _) | Expr::Not(base) | Expr::Neg(base) | Expr::Plus(base) => {
            check_expr_depth(base, next, line)
        }
        Expr::Item(base, key)
        | Expr::Binary(_, base, key)
        | Expr::And(base, key)
        | Expr::Or(base, key) => {
            check_expr_depth(base, next, line)?;
            check_expr_depth(key, next, line)
        }
        Expr::Slice(base, parts) => {
            check_expr_depth(base, next, line)?;
            for part in parts.iter().flatten() {
                check_expr_depth(part, next, line)?;
            }
            Ok(())
        }
        Expr::Call(callee, args) => {
            check_expr_depth(callee, next, line)?;
            for arg in &args.positional {
                check_expr_depth(arg, next, line)?;
            }
            for (_, arg) in &args.named {
                check_expr_depth(arg, next, line)?;
            }
            Ok(())
        }
        Expr::Filter(value, _, args) => {
            if let Some(value) = value {
                check_expr_depth(value, next, line)?;
            }
            for arg in &args.positional {
                check_expr_depth(arg, next, line)?;
            }
            for (_, arg) in &args.named {
                check_expr_depth(arg, next, line)?;
            }
            Ok(())
        }
        Expr::Test(value, _, args) => {
            check_expr_depth(value, next, line)?;
            for arg in args {
                check_expr_depth(arg, next, line)?;
            }
            Ok(())
        }
        Expr::If(then, test, otherwise) => {
            check_expr_depth(then, next, line)?;
            check_expr_depth(test, next, line)?;
            if let Some(otherwise) = otherwise {
                check_expr_depth(otherwise, next, line)?;
            }
            Ok(())
        }
        Expr::Compare(first, rest) => {
            check_expr_depth(first, next, line)?;
            for (_, rhs) in rest {
                check_expr_depth(rhs, next, line)?;
            }
            Ok(())
        }
    }
}

/// An expression.
#[derive(Clone, Debug)]
pub(super) enum Expr {
    Const(Value),
    Name(Arc<str>),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    /// `a.name`
    Attr(Box<Expr>, Arc<str>),
    /// `a[key]`
    Item(Box<Expr>, Box<Expr>),
    /// `a[start:stop:step]`
    Slice(Box<Expr>, [Option<Box<Expr>>; 3]),
    Call(Box<Expr>, Args),
    /// `a | name(args)`; without `a` in a `filter` block or a block `set`.
    Filter(Option<Box<Expr>>, Arc<str>, Args),
    /// `a is name(args)`
    Test(Box<Expr>, Arc<str>, Vec<Expr>),
    Not(Box<Expr>),
    Neg(Box<Expr>),
    Plus(Box<Expr>),
    Binary(Binary, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    /// `then if test else otherwise`
    If(Box<Expr>, Box<Expr>, Option<Box<Expr>>),
    /// `a < b <= c`
    Compare(Box<Expr>, Vec<(Compare, Expr)>),
}

impl Expr {
    fn take_children(&mut self, stack: &mut Vec<Self>) {
        let take_box = |b: &mut Box<Self>, stack: &mut Vec<Self>| {
            if !matches!(b.as_ref(), Self::Const(_) | Self::Name(_)) {
                stack.push(std::mem::replace(b.as_mut(), Self::Const(Value::None)));
            }
        };
        match self {
            Self::Const(_) | Self::Name(_) => {}
            Self::List(items) | Self::Tuple(items) => {
                stack.append(items);
            }
            Self::Dict(pairs) => {
                for (k, v) in std::mem::take(pairs) {
                    stack.push(k);
                    stack.push(v);
                }
            }
            Self::Attr(base, _) | Self::Not(base) | Self::Neg(base) | Self::Plus(base) => {
                take_box(base, stack);
            }
            Self::Item(base, key)
            | Self::Binary(_, base, key)
            | Self::And(base, key)
            | Self::Or(base, key) => {
                take_box(base, stack);
                take_box(key, stack);
            }
            Self::Slice(base, parts) => {
                take_box(base, stack);
                for part in parts.iter_mut().flatten() {
                    take_box(part, stack);
                }
            }
            Self::Call(callee, args) => {
                take_box(callee, stack);
                stack.append(&mut args.positional);
                for (_, arg) in std::mem::take(&mut args.named) {
                    stack.push(arg);
                }
            }
            Self::Filter(value, _, args) => {
                if let Some(v) = value.as_mut() {
                    take_box(v, stack);
                }
                stack.append(&mut args.positional);
                for (_, arg) in std::mem::take(&mut args.named) {
                    stack.push(arg);
                }
            }
            Self::Test(value, _, args) => {
                take_box(value, stack);
                stack.append(args);
            }
            Self::If(then, test, otherwise) => {
                take_box(then, stack);
                take_box(test, stack);
                if let Some(alt) = otherwise.as_mut() {
                    take_box(alt, stack);
                }
            }
            Self::Compare(first, rest) => {
                take_box(first, stack);
                for (_, rhs) in std::mem::take(rest) {
                    stack.push(rhs);
                }
            }
        }
    }
}

impl Drop for Expr {
    fn drop(&mut self) {
        if matches!(self, Self::Const(_) | Self::Name(_)) {
            return;
        }
        let mut stack = Vec::new();
        self.take_children(&mut stack);
        while let Some(mut child) = stack.pop() {
            child.take_children(&mut stack);
        }
    }
}

/// An operator between two values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    /// `~`, which joins the texts of both.
    Concat,
}

/// A comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Compare {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
}

/// The arguments of a call.
#[derive(Clone, Debug, Default)]
pub(super) struct Args {
    pub(super) positional: Vec<Expr>,
    pub(super) named: Vec<(Arc<str>, Expr)>,
}

/// What a `set` or a `for` assigns to.
#[derive(Clone, Debug)]
pub(super) enum Target {
    Name(Arc<str>),
    /// An attribute of a namespace.
    Attr(Arc<str>, Arc<str>),
    Tuple(Vec<Target>),
}

/// A macro of a template.
#[doc(hidden)]
#[derive(Debug)]
pub struct Macro {
    pub(super) name: Arc<str>,
    pub(super) params: Vec<(Arc<str>, Option<Expr>)>,
    pub(super) body: Vec<Stmt>,
}

/// A statement.
#[derive(Clone, Debug)]
pub(super) enum Stmt {
    Text(Arc<str>),
    Print(Expr),
    /// The branches of an `if` with their tests, and its `else`.
    If(Vec<(Expr, Vec<Stmt>)>, Vec<Stmt>),
    For {
        target: Target,
        items: Expr,
        filter: Option<Expr>,
        body: Vec<Stmt>,
        otherwise: Vec<Stmt>,
    },
    Set(Target, Expr),
    /// `{% set x | filter %}...{% endset %}`
    SetBlock(Target, Option<Expr>, Vec<Stmt>),
    /// `{% filter name %}...{% endfilter %}`
    FilterBlock(Expr, Vec<Stmt>),
    With(Vec<(Target, Expr)>, Vec<Stmt>),
    Macro(Arc<Macro>),
    Break,
    Continue,
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Name(String),
    Str(String),
    Int(i64),
    Float(f64),
    Op(&'static str),
}

/// A stretch of the template between two tag marks.
enum Piece {
    Text(String),
    /// `{{ ... }}` and the line it starts on.
    Print(Vec<Token>, usize),
    /// `{% ... %}` and the line it starts on.
    Block(Vec<Token>, usize),
}

fn error<T>(line: usize, message: impl Into<String>) -> Result<T> {
    Err(TemplateError::new(format!(
        "line {line}: {}",
        message.into()
    )))
}

/// The statements of `source`.
pub(super) fn parse(source: &str) -> Result<Vec<Stmt>> {
    let mut source = source.replace("\r\n", "\n").replace('\r', "\n");
    if source.ends_with('\n') {
        source.pop();
    }
    let mut parser = Parser {
        pieces: split(&source)?,
        depth: 0,
    };
    let (body, end) = parser.body(&[])?;
    debug_assert!(end.is_none(), "a body without end words runs to the end");
    Ok(body)
}

// ---------------------------------------------------------------------------
// Text and tags

/// Cuts the template into text and tags, with the whitespace around the tags
/// taken away as their marks and the two block options say.
fn split(source: &str) -> Result<VecDeque<Piece>> {
    let mut pieces = VecDeque::new();
    let mut at = 0;
    // Whether the text before `at` ends a line.
    let mut line_starting = true;
    // The line of the source at the byte `counted`.
    let (mut number, mut counted) = (1, 0);
    while at < source.len() {
        let rest = &source[at..];
        let mark = |w: &[u8]| w[0] == b'{' && matches!(w[1], b'{' | b'%' | b'#');
        let Some(start) = rest.as_bytes().windows(2).position(mark) else {
            pieces.push_back(Piece::Text(rest.to_string()));
            break;
        };
        let mark = &rest[start..start + 2];
        let mut inside = &rest[start + 2..];
        let mut text = &rest[..start];
        let sign = inside.chars().next().filter(|c| matches!(c, '-' | '+'));
        if sign.is_some() {
            inside = &inside[1..];
        }
        if sign == Some('-') {
            text = text.trim_end();
        } else if sign.is_none() && mark != "{{" {
            let line = text.rfind('\n').map_or(0, |i| i + 1);
            if (line > 0 || line_starting) && text[line..].trim().is_empty() {
                text = &text[..line];
            }
        }
        if !text.is_empty() {
            pieces.push_back(Piece::Text(text.to_string()));
        }
        let offset = source.len() - inside.len();
        number += source[counted..offset].matches('\n').count();
        counted = offset;
        let after = if mark == "{#" {
            let Some(end) = inside.find("#}") else {
                return error(number, "a comment does not end");
            };
            tail(&inside[end..], inside[..end].chars().last(), true)
        } else {
            let close = if mark == "{{" { "}}" } else { "%}" };
            let (tokens, end, last) = tokens(inside, close, number)?;
            // Only the end of a raw block takes the line end after it away.
            let is_raw = tokens == [Token::Name("raw".into())];
            let after = tail(&inside[end..], last, close == "%}" && !is_raw);
            if mark == "{{" {
                pieces.push_back(Piece::Print(tokens, number));
                after
            } else if is_raw {
                let (raw, after) = raw(after, number)?;
                pieces.push_back(Piece::Text(raw));
                after
            } else {
                pieces.push_back(Piece::Block(tokens, number));
                after
            }
        };
        at = source.len() - after.len();
        line_starting = source[..at].ends_with('\n');
    }
    Ok(pieces)
}

/// What follows a closing mark at the start of `rest`: without the whitespace
/// after it when `sign` is `-`, and without a line end after a block or comment.
fn tail(rest: &str, sign: Option<char>, block: bool) -> &str {
    let rest = &rest[2..];
    match sign {
        Some('-') => rest.trim_start(),
        Some('+') => rest,
        _ if block => rest.strip_prefix('\n').unwrap_or(rest),
        _ => rest,
    }
}

/// The text of a `raw` block that starts at `rest`, and what follows the block.
fn raw(rest: &str, line: usize) -> Result<(String, &str)> {
    let mut from = 0;
    while let Some(i) = rest[from..].find("{%") {
        let start = from + i;
        let inside = &rest[start + 2..];
        let word = inside.trim_start_matches(['-', '+']).trim_start();
        if let Some(after) = word.strip_prefix("endraw") {
            let after = after.trim_start();
            let sign = after.chars().next().filter(|c| matches!(c, '-' | '+'));
            let close = if sign.is_some() { &after[1..] } else { after };
            if close.starts_with("%}") {
                let text = &rest[..start];
                let text = if inside.starts_with('-') {
                    text.trim_end()
                } else {
                    let line = text.rfind('\n').map_or(0, |i| i + 1);
                    if line > 0 && !inside.starts_with('+') && text[line..].trim().is_empty() {
                        &text[..line]
                    } else {
                        text
                    }
                };
                return Ok((text.to_string(), tail(close, sign, true)));
            }
        }
        from = start + 2;
    }
    error(line, "a raw block does not end")
}

/// The operators, longest first.
const OPERATORS: [&str; 25] = [
    "//", "**", "==", "!=", ">=", "<=", "+", "-", "/", "*", "%", "~", "[", "]", "(", ")", "{", "}",
    ">", "<", "=", ".", ":", "|", ",",
];

/// The tokens of `text` up to the mark `close`, where the mark starts, and the
/// sign before it. The mark does not count inside brackets.
fn tokens(text: &str, close: &str, line: usize) -> Result<(Vec<Token>, usize, Option<char>)> {
    let mut out = Vec::new();
    let mut open = 0_usize;
    let mut at = 0;
    loop {
        at = text.len() - text[at..].trim_start().len();
        let rest = &text[at..];
        let Some(first) = rest.chars().next() else {
            return error(line, format!("a tag does not end with {close}"));
        };
        if open == 0 {
            if rest.starts_with(close) {
                return Ok((out, at, None));
            }
            if matches!(first, '-' | '+') && rest[1..].starts_with(close) {
                return Ok((out, at + 1, Some(first)));
            }
        }
        if first.is_alphabetic() || first == '_' {
            let end = rest
                .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            out.push(Token::Name(rest[..end].to_string()));
            at += end;
        } else if first.is_ascii_digit() {
            let (token, len) = number(rest, line)?;
            out.push(token);
            at += len;
        } else if matches!(first, '\'' | '"') {
            let (value, len) = string(rest, line)?;
            out.push(Token::Str(value));
            at += len;
        } else if let Some(op) = OPERATORS.into_iter().find(|op| rest.starts_with(op)) {
            match op {
                "[" | "(" | "{" => {
                    if open >= MAX_DEPTH {
                        return error(line, "brackets nest too deeply");
                    }
                    open += 1;
                }
                "]" | ")" | "}" => {
                    let Some(left) = open.checked_sub(1) else {
                        return error(line, format!("{op} closes nothing"));
                    };
                    open = left;
                }
                _ => {}
            }
            out.push(Token::Op(op));
            at += op.len();
        } else {
            return error(line, format!("unexpected character {first:?}"));
        }
    }
}

/// The number at the start of `text` and its length.
fn number(text: &str, line: usize) -> Result<(Token, usize)> {
    let digits = |s: &str| {
        s.find(|c: char| !(c.is_ascii_digit() || c == '_'))
            .unwrap_or(s.len())
    };
    let mut len = digits(text);
    let mut float = false;
    // `1.5` is a number and `x.1.name` is not: a digit must follow the point.
    if let Some(fraction) = text[len..].strip_prefix('.') {
        if fraction.starts_with(|c: char| c.is_ascii_digit()) {
            len += 1 + digits(fraction);
            float = true;
        }
    }
    if let Some(power) = text[len..].strip_prefix(['e', 'E']) {
        let signed = power.strip_prefix(['+', '-']).unwrap_or(power);
        if signed.starts_with(|c: char| c.is_ascii_digit()) {
            len += 1 + (power.len() - signed.len()) + digits(signed);
            float = true;
        }
    }
    let plain = text[..len].replace('_', "");
    let token = if float {
        plain.parse().ok().map(Token::Float)
    } else {
        plain.parse().ok().map(Token::Int)
    };
    match token {
        Some(token) => Ok((token, len)),
        None => error(line, format!("{plain} is too large a number")),
    }
}

/// The string literal at the start of `text`, its escapes undone, and its length.
fn string(text: &str, line: usize) -> Result<(String, usize)> {
    let mut chars = text.char_indices();
    let quote = chars.next().map_or('"', |(_, c)| c);
    let mut out = String::new();
    while let Some((i, c)) = chars.next() {
        if c == quote {
            return Ok((out, i + 1));
        }
        if c != '\\' {
            out.push(c);
            continue;
        }
        let Some((_, c)) = chars.next() else { break };
        let mut code = |digits: usize| {
            let text: String = chars.by_ref().take(digits).map(|(_, c)| c).collect();
            (text.len() == digits)
                .then(|| u32::from_str_radix(&text, 16).ok().and_then(char::from_u32))
                .flatten()
        };
        let escaped = match c {
            'n' => Some('\n'),
            't' => Some('\t'),
            'r' => Some('\r'),
            'b' => Some('\u{8}'),
            'f' => Some('\u{c}'),
            'v' => Some('\u{b}'),
            'a' => Some('\u{7}'),
            '0' => Some('\0'),
            '\\' | '\'' | '"' => Some(c),
            'x' => code(2),
            'u' => code(4),
            'U' => code(8),
            '\n' => continue,
            // Python keeps the backslash of an escape it does not know.
            other => {
                out.push('\\');
                Some(other)
            }
        };
        match escaped {
            Some(c) => out.push(c),
            None => return error(line, "a string has a broken escape"),
        }
    }
    error(line, "a string does not end")
}

// ---------------------------------------------------------------------------
// Statements

struct Parser {
    pieces: VecDeque<Piece>,
    depth: usize,
}

/// The word that ended a body, with the rest of its tag.
type End = Option<(String, Tokens)>;

impl Parser {
    /// The statements up to a block that starts with one of `ends`, or to the end
    /// of the template when there are none.
    fn body(&mut self, ends: &[&str]) -> Result<(Vec<Stmt>, End)> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(TemplateError::new("blocks nest too deeply"));
        }
        let mut out = Vec::new();
        while let Some(piece) = self.pieces.pop_front() {
            match piece {
                Piece::Text(text) => out.push(Stmt::Text(text.into())),
                Piece::Print(tokens, line) => {
                    let mut t = Tokens::new(tokens, line);
                    let value = t.tuple()?;
                    t.end()?;
                    out.push(Stmt::Print(value));
                }
                Piece::Block(tokens, line) => {
                    let mut t = Tokens::new(tokens, line);
                    let word = t.name()?;
                    if ends.contains(&&*word) {
                        self.depth -= 1;
                        return Ok((out, Some((word, t))));
                    }
                    self.statement(&word, t, &mut out)?;
                }
            }
        }
        if !ends.is_empty() {
            return Err(TemplateError::new(format!(
                "the template ends before {}",
                ends.join(" or ")
            )));
        }
        self.depth -= 1;
        Ok((out, None))
    }

    /// The body of a block that only `end` closes.
    fn block(&mut self, end: &str) -> Result<Vec<Stmt>> {
        let (body, last) = self.body(&[end])?;
        if let Some((_, t)) = last {
            // `endmacro` may repeat the name of its macro.
            if end != "endmacro" {
                t.end()?;
            }
        }
        Ok(body)
    }

    fn statement(&mut self, word: &str, mut t: Tokens, out: &mut Vec<Stmt>) -> Result<()> {
        match word {
            "if" => {
                let mut branches = Vec::new();
                let mut otherwise = Vec::new();
                let mut test = t.expression()?;
                t.end()?;
                loop {
                    let (body, end) = self.body(&["elif", "else", "endif"])?;
                    branches.push((test, body));
                    let Some((word, mut t)) = end else { break };
                    if word == "elif" {
                        test = t.expression()?;
                        t.end()?;
                        continue;
                    }
                    t.end()?;
                    if word == "else" {
                        otherwise = self.block("endif")?;
                    }
                    break;
                }
                out.push(Stmt::If(branches, otherwise));
            }
            "for" => {
                let target = t.target()?;
                t.expect_name("in")?;
                // A condition after the items filters them: it is no `a if b`.
                let items = t.tuple_without_condition()?;
                let filter = if t.skip_name("if") {
                    Some(t.expression()?)
                } else {
                    None
                };
                if t.skip_name("recursive") {
                    return error(t.line, "recursive loops are not supported");
                }
                t.end()?;
                let (body, end) = self.body(&["else", "endfor"])?;
                let otherwise = match end {
                    Some((word, _)) if word == "else" => self.block("endfor")?,
                    _ => Vec::new(),
                };
                out.push(Stmt::For {
                    target,
                    items,
                    filter,
                    body,
                    otherwise,
                });
            }
            "set" => {
                let target = t.target()?;
                if t.skip("=") {
                    let value = t.tuple()?;
                    t.end()?;
                    out.push(Stmt::Set(target, value));
                } else {
                    let filter = t.block_filter()?;
                    t.end()?;
                    out.push(Stmt::SetBlock(target, filter, self.block("endset")?));
                }
            }
            "macro" => {
                let name: Arc<str> = t.name()?.into();
                let mut params: Vec<(Arc<str>, Option<Expr>)> = Vec::new();
                t.expect("(")?;
                while !t.skip(")") {
                    if !params.is_empty() {
                        t.expect(",")?;
                    }
                    let param = t.name()?.into();
                    let default = if t.skip("=") {
                        Some(t.expression()?)
                    } else {
                        None
                    };
                    params.push((param, default));
                }
                t.end()?;
                let body = self.block("endmacro")?;
                out.push(Stmt::Macro(Arc::new(Macro { name, params, body })));
            }
            "filter" => {
                t.put_back(Token::Op("|"));
                let filter = t.block_filter()?;
                t.end()?;
                let body = self.block("endfilter")?;
                if let Some(filter) = filter {
                    out.push(Stmt::FilterBlock(filter, body));
                }
            }
            "with" => {
                let mut sets = Vec::new();
                while !t.is_done() {
                    if !sets.is_empty() {
                        t.expect(",")?;
                    }
                    let target = t.target()?;
                    t.expect("=")?;
                    sets.push((target, t.expression()?));
                }
                out.push(Stmt::With(sets, self.block("endwith")?));
            }
            "break" | "continue" => {
                t.end()?;
                out.push(if word == "break" {
                    Stmt::Break
                } else {
                    Stmt::Continue
                });
            }
            // Marks the reply for training code; it prints what it holds.
            "generation" => {
                t.end()?;
                out.push(Stmt::With(Vec::new(), self.block("endgeneration")?));
            }
            other => return error(t.line, format!("the tag {other:?} is not supported")),
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Expressions

/// The tokens of one tag.
struct Tokens {
    tokens: VecDeque<Token>,
    line: usize,
    depth: usize,
    chains: usize,
}

impl Tokens {
    fn new(tokens: Vec<Token>, line: usize) -> Self {
        Self {
            tokens: tokens.into(),
            line,
            depth: 0,
            chains: 0,
        }
    }

    fn step_chain(&mut self) -> Result<()> {
        self.chains += 1;
        if self.chains > MAX_CHAIN {
            return error(self.line, "an operator chain is too long");
        }
        Ok(())
    }

    fn put_back(&mut self, token: Token) {
        self.tokens.push_front(token);
    }

    fn is_done(&self) -> bool {
        self.tokens.is_empty()
    }

    fn is_op(&self, op: &str) -> bool {
        matches!(self.tokens.front(), Some(Token::Op(o)) if *o == op)
    }

    fn is_name(&self, name: &str) -> bool {
        matches!(self.tokens.front(), Some(Token::Name(n)) if n == name)
    }

    fn skip(&mut self, op: &str) -> bool {
        let found = self.is_op(op);
        if found {
            self.tokens.pop_front();
        }
        found
    }

    fn skip_name(&mut self, name: &str) -> bool {
        let found = self.is_name(name);
        if found {
            self.tokens.pop_front();
        }
        found
    }

    fn unexpected<T>(&self, wanted: &str) -> Result<T> {
        let found = match self.tokens.front() {
            None => "the end of the tag".to_string(),
            Some(Token::Name(n)) => format!("{n:?}"),
            Some(Token::Str(s)) => format!("the string {s:?}"),
            Some(Token::Int(n)) => n.to_string(),
            Some(Token::Float(x)) => x.to_string(),
            Some(Token::Op(op)) => format!("{op:?}"),
        };
        error(self.line, format!("expected {wanted}, found {found}"))
    }

    fn expect(&mut self, op: &str) -> Result<()> {
        if self.skip(op) {
            return Ok(());
        }
        self.unexpected(&format!("{op:?}"))
    }

    fn expect_name(&mut self, name: &str) -> Result<()> {
        if self.skip_name(name) {
            return Ok(());
        }
        self.unexpected(&format!("{name:?}"))
    }

    fn end(&self) -> Result<()> {
        if self.is_done() {
            return Ok(());
        }
        self.unexpected("the end of the tag")
    }

    fn name(&mut self) -> Result<String> {
        match self.tokens.pop_front() {
            Some(Token::Name(name)) => Ok(name),
            other => {
                if let Some(token) = other {
                    self.put_back(token);
                }
                self.unexpected("a name")
            }
        }
    }

    /// `a`, `a.b` or `a, b`, in parentheses or not.
    fn target(&mut self) -> Result<Target> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return error(self.line, "an assignment target nests too deeply");
        }
        let mut parts = Vec::new();
        loop {
            parts.push(if self.skip("(") {
                let inner = self.target()?;
                self.expect(")")?;
                inner
            } else {
                let name: Arc<str> = self.name()?.into();
                if self.skip(".") {
                    Target::Attr(name, self.name()?.into())
                } else {
                    Target::Name(name)
                }
            });
            if !self.skip(",") {
                break;
            }
        }
        self.depth -= 1;
        Ok(match <[Target; 1]>::try_from(parts) {
            Ok([one]) => one,
            Err(parts) => Target::Tuple(parts),
        })
    }

    /// The filters of a block, `| a | b(1)`, on a value that comes later.
    fn block_filter(&mut self) -> Result<Option<Expr>> {
        let mut filter: Option<Expr> = None;
        while self.skip("|") {
            self.step_chain()?;
            let name = self.name()?.into();
            let args = self.optional_args()?;
            filter = Some(Expr::Filter(filter.map(Box::new), name, args));
        }
        if let Some(expr) = &filter {
            check_expr_depth(expr, 0, self.line)?;
        }
        Ok(filter)
    }

    /// An expression, or several with commas between them as a tuple.
    fn tuple(&mut self) -> Result<Expr> {
        let first = self.expression()?;
        let expr = self.rest_of_tuple(first, Self::expression)?;
        if self.depth == 0 {
            check_expr_depth(&expr, 0, self.line)?;
        }
        Ok(expr)
    }

    fn tuple_without_condition(&mut self) -> Result<Expr> {
        let first = self.or()?;
        let expr = self.rest_of_tuple(first, Self::or)?;
        if self.depth == 0 {
            check_expr_depth(&expr, 0, self.line)?;
        }
        Ok(expr)
    }

    fn rest_of_tuple(&mut self, first: Expr, next: fn(&mut Self) -> Result<Expr>) -> Result<Expr> {
        if !self.is_op(",") {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.skip(",") {
            if self.is_done() || self.is_op(")") {
                break;
            }
            items.push(next(self)?);
        }
        Ok(Expr::Tuple(items))
    }

    fn expression(&mut self) -> Result<Expr> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return error(self.line, "an expression nests too deeply");
        }
        let mut value = self.or()?;
        while self.skip_name("if") {
            self.step_chain()?;
            let test = self.or()?;
            let otherwise = if self.skip_name("else") {
                Some(Box::new(self.expression()?))
            } else {
                None
            };
            value = Expr::If(Box::new(value), Box::new(test), otherwise);
        }
        self.depth -= 1;
        if self.depth == 0 {
            check_expr_depth(&value, 0, self.line)?;
        }
        Ok(value)
    }

    fn or(&mut self) -> Result<Expr> {
        let mut left = self.and()?;
        while self.skip_name("or") {
            self.step_chain()?;
            left = Expr::Or(Box::new(left), Box::new(self.and()?));
        }
        Ok(left)
    }

    fn and(&mut self) -> Result<Expr> {
        let mut left = self.not()?;
        while self.skip_name("and") {
            self.step_chain()?;
            left = Expr::And(Box::new(left), Box::new(self.not()?));
        }
        Ok(left)
    }

    fn not(&mut self) -> Result<Expr> {
        let mut times = 0_usize;
        while self.skip_name("not") {
            self.step_chain()?;
            times += 1;
        }
        let mut value = self.compare()?;
        for _ in 0..times {
            value = Expr::Not(Box::new(value));
        }
        Ok(value)
    }

    fn compare(&mut self) -> Result<Expr> {
        let first = self.sum()?;
        let mut rest = Vec::new();
        loop {
            let op = match self.tokens.front() {
                Some(Token::Op("==")) => Compare::Eq,
                Some(Token::Op("!=")) => Compare::Ne,
                Some(Token::Op("<")) => Compare::Lt,
                Some(Token::Op("<=")) => Compare::Le,
                Some(Token::Op(">")) => Compare::Gt,
                Some(Token::Op(">=")) => Compare::Ge,
                Some(Token::Name(n)) if n == "in" => Compare::In,
                Some(Token::Name(n)) if n == "not" => {
                    if !matches!(self.tokens.get(1), Some(Token::Name(n)) if n == "in") {
                        break;
                    }
                    self.tokens.pop_front();
                    Compare::NotIn
                }
                _ => break,
            };
            self.step_chain()?;
            self.tokens.pop_front();
            rest.push((op, self.sum()?));
        }
        Ok(if rest.is_empty() {
            first
        } else {
            Expr::Compare(Box::new(first), rest)
        })
    }

    /// Operands of `next` with the operators `ops` between them, from the left.
    fn binary(
        &mut self,
        ops: &[(&str, Binary)],
        next: fn(&mut Self) -> Result<Expr>,
    ) -> Result<Expr> {
        let mut left = next(self)?;
        while let Some(&(_, op)) = ops.iter().find(|(op, _)| self.is_op(op)) {
            self.step_chain()?;
            self.tokens.pop_front();
            left = Expr::Binary(op, Box::new(left), Box::new(next(self)?));
        }
        Ok(left)
    }

    fn sum(&mut self) -> Result<Expr> {
        self.binary(&[("+", Binary::Add), ("-", Binary::Sub)], Self::concat)
    }

    fn concat(&mut self) -> Result<Expr> {
        self.binary(&[("~", Binary::Concat)], Self::product)
    }

    fn product(&mut self) -> Result<Expr> {
        let ops = [
            ("*", Binary::Mul),
            ("/", Binary::Div),
            ("//", Binary::FloorDiv),
            ("%", Binary::Mod),
        ];
        self.binary(&ops, Self::power)
    }

    fn power(&mut self) -> Result<Expr> {
        self.binary(&[("**", Binary::Pow)], |t| t.unary(true))
    }

    fn unary(&mut self, filters: bool) -> Result<Expr> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return error(self.line, "an expression nests too deeply");
        }
        let mut value = if self.skip("-") {
            Expr::Neg(Box::new(self.unary(false)?))
        } else if self.skip("+") {
            Expr::Plus(Box::new(self.unary(false)?))
        } else {
            self.primary()?
        };
        value = self.postfix(value)?;
        if filters {
            loop {
                if self.skip("|") {
                    self.step_chain()?;
                    let name = self.name()?.into();
                    let args = self.optional_args()?;
                    value = Expr::Filter(Some(Box::new(value)), name, args);
                } else if self.skip_name("is") {
                    self.step_chain()?;
                    value = self.test(value)?;
                } else if self.is_op("(") {
                    self.step_chain()?;
                    value = Expr::Call(Box::new(value), self.args()?);
                } else {
                    break;
                }
            }
        }
        self.depth -= 1;
        Ok(value)
    }

    fn test(&mut self, value: Expr) -> Result<Expr> {
        let negated = self.skip_name("not");
        let name = self.name()?.into();
        let args = if self.is_op("(") {
            self.args()?.positional
        } else {
            // `x is sameas false`: one argument without parentheses.
            let starts = match self.tokens.front() {
                Some(Token::Name(n)) => {
                    !matches!(&**n, "else" | "or" | "and" | "if" | "is" | "in" | "not")
                }
                Some(Token::Str(_) | Token::Int(_) | Token::Float(_) | Token::Op("[" | "{")) => {
                    true
                }
                _ => false,
            };
            if starts {
                let arg = self.primary()?;
                vec![self.postfix(arg)?]
            } else {
                Vec::new()
            }
        };
        let test = Expr::Test(Box::new(value), name, args);
        Ok(if negated {
            Expr::Not(Box::new(test))
        } else {
            test
        })
    }

    fn postfix(&mut self, mut value: Expr) -> Result<Expr> {
        loop {
            if self.skip(".") {
                self.step_chain()?;
                value = match self.tokens.pop_front() {
                    Some(Token::Name(name)) => Expr::Attr(Box::new(value), name.into()),
                    Some(Token::Int(n)) => {
                        Expr::Item(Box::new(value), Box::new(Expr::Const(Value::Int(n))))
                    }
                    _ => return error(self.line, "a name must follow the point"),
                };
            } else if self.skip("[") {
                self.step_chain()?;
                value = self.subscript(value)?;
            } else if self.is_op("(") {
                self.step_chain()?;
                value = Expr::Call(Box::new(value), self.args()?);
            } else {
                return Ok(value);
            }
        }
    }

    /// The rest of `value[...]`.
    fn subscript(&mut self, value: Expr) -> Result<Expr> {
        let mut parts: [Option<Box<Expr>>; 3] = [None, None, None];
        let mut colons = 0;
        while !self.skip("]") {
            if self.skip(":") {
                colons += 1;
                if colons > 2 {
                    return error(self.line, "a slice has three parts at most");
                }
            } else if parts[colons].is_none() {
                parts[colons] = Some(Box::new(self.expression()?));
            } else {
                return self.unexpected("\"]\"");
            }
        }
        if colons > 0 {
            return Ok(Expr::Slice(Box::new(value), parts));
        }
        let [Some(key), ..] = parts else {
            return error(self.line, "a subscript is empty");
        };
        Ok(Expr::Item(Box::new(value), key))
    }

    fn optional_args(&mut self) -> Result<Args> {
        if self.is_op("(") {
            self.args()
        } else {
            Ok(Args::default())
        }
    }

    fn args(&mut self) -> Result<Args> {
        self.expect("(")?;
        let mut args = Args::default();
        let mut first = true;
        while !self.skip(")") {
            if !first {
                self.expect(",")?;
                if self.skip(")") {
                    break;
                }
            }
            first = false;
            if args.positional.len() + args.named.len() >= MAX_CHAIN {
                return error(self.line, "too many arguments in a call");
            }
            let named = matches!(self.tokens.get(1), Some(Token::Op("=")));
            if named {
                let name = self.name()?.into();
                self.expect("=")?;
                args.named.push((name, self.expression()?));
            } else {
                args.positional.push(self.expression()?);
            }
        }
        Ok(args)
    }

    fn primary(&mut self) -> Result<Expr> {
        let Some(token) = self.tokens.pop_front() else {
            return self.unexpected("a value");
        };
        Ok(match token {
            Token::Name(name) => match &*name {
                "true" | "True" => Expr::Const(Value::Bool(true)),
                "false" | "False" => Expr::Const(Value::Bool(false)),
                "none" | "None" => Expr::Const(Value::None),
                _ => Expr::Name(name.into()),
            },
            Token::Int(n) => Expr::Const(Value::Int(n)),
            Token::Float(x) => Expr::Const(Value::Float(x)),
            Token::Str(mut text) => {
                // Strings side by side are one.
                while let Some(Token::Str(more)) = self.tokens.front() {
                    text.push_str(more);
                    self.tokens.pop_front();
                }
                Expr::Const(Value::str(text))
            }
            Token::Op("(") => {
                if self.skip(")") {
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let value = self.tuple()?;
                self.expect(")")?;
                value
            }
            Token::Op("[") => {
                let mut items = Vec::new();
                while !self.skip("]") {
                    if !items.is_empty() {
                        self.expect(",")?;
                        if self.skip("]") {
                            break;
                        }
                    }
                    items.push(self.expression()?);
                }
                Expr::List(items)
            }
            Token::Op("{") => {
                let mut pairs = Vec::new();
                while !self.skip("}") {
                    if !pairs.is_empty() {
                        self.expect(",")?;
                        if self.skip("}") {
                            break;
                        }
                    }
                    let key = self.expression()?;
                    self.expect(":")?;
                    pairs.push((key, self.expression()?));
                }
                Expr::Dict(pairs)
            }
            op @ Token::Op(_) => {
                self.put_back(op);
                return self.unexpected("a value");
            }
        })
    }
}
