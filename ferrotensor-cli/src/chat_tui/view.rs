//! Drawing of the chat screen.
//!
//! A running chat has a header line, the conversation, a strip that says when
//! the view is not at the end, the input box and a footer. A user message is
//! a thick bar on the left over a raised panel; a reply is plain text
//! indented three columns with one muted line of numbers under it. An empty
//! chat shows a start screen: the mark over a centred input box. The slash
//! commands open in a list above the input box; Ctrl-P opens the same list as
//! a centred palette.

use super::clean::clean;
use super::state::{App, Entry, Header, PaletteRow, ReplyState, ReplyStats, Who};
use super::theme::Theme;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph};
use ratatui::Frame;

/// Frames of the spinner, one per tick.
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// The block the streaming cursor is drawn with.
const CURSOR: char = '\u{258c}';

/// The bar at the left of the user's messages and of the input box.
const BAR: &str = "\u{2503}";

/// Columns between the bar and the text, and the indent of a reply.
const INDENT: usize = 3;

/// The widest the input box gets on the start screen.
const START_WIDTH: u16 = 75;

/// Rows of the palette box, and its width.
const PALETTE_HEIGHT: u16 = 14;
const PALETTE_WIDTH: u16 = 60;

/// Draws the whole screen.
pub fn draw(frame: &mut Frame<'_>, app: &mut App, theme: &Theme) {
    let area = frame.area();
    frame.render_widget(Block::new().style(theme.base()), area);
    let side = if area.width < 44 { 1 } else { 2 };
    let inner = Rect {
        x: area.x + side.min(area.width / 2),
        width: area.width.saturating_sub(2 * side),
        ..area
    };
    let prompt = if app.entries.is_empty() {
        draw_start(frame, inner, app, theme)
    } else {
        draw_session(frame, inner, app, theme)
    };
    draw_popup(frame, area, prompt, app, theme);
    draw_palette(frame, area, app, theme);
    scrub(frame);
}

/// The last guard: a cell that still holds a control character after all the
/// text went through `clean` at its entry is cleaned here, so that no escape
/// sequence reaches the terminal by a path that was missed.
fn scrub(frame: &mut Frame<'_>) {
    for cell in &mut frame.buffer_mut().content {
        let clean_symbol = clean(cell.symbol());
        if clean_symbol != cell.symbol() {
            cell.set_symbol(&clean_symbol);
        }
    }
}

/// Width of one char in terminal cells.
fn cell_width(c: char) -> usize {
    if c.is_ascii() {
        usize::from(!c.is_ascii_control())
    } else {
        Span::raw(c.to_string()).width()
    }
}

/// A count of cells or rows as a terminal coordinate.
fn to_u16(count: usize) -> u16 {
    // A count past `u16::MAX` cannot be a coordinate on any terminal. It
    // saturates, and every caller then clamps it to the area it draws in, so
    // an oversized value ends at the edge and never wraps to a small one.
    u16::try_from(count).unwrap_or(u16::MAX)
}

/// Width of a string in terminal cells.
fn text_width(text: &str) -> usize {
    text.chars().map(cell_width).sum()
}

/// Cuts `text` to `width` cells, with an ellipsis when it was longer.
fn truncate(text: &str, width: usize) -> String {
    if text_width(text) <= width {
        return text.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in text.chars() {
        let w = cell_width(c);
        if used + w + 1 > width {
            break;
        }
        out.push(c);
        used += w;
    }
    if width > 0 {
        out.push('\u{2026}');
    }
    out
}

/// Splits one line of text into pieces of at most `width` cells, cutting
/// inside words.
fn hard_wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut used = 0;
    for c in text.chars() {
        let w = cell_width(c);
        if used > 0 && used + w > width {
            lines.push(std::mem::take(&mut current));
            used = 0;
        }
        current.push(c);
        used += w;
    }
    lines.push(current);
    lines
}

/// Splits one line of text at spaces into pieces of at most `width` cells.
// A word longer than a line is cut. Leading spaces stay.
fn word_wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut used = 0;
    for chunk in text.split_inclusive(' ') {
        let word = chunk.trim_end_matches(' ');
        let word_width = text_width(word);
        if used > 0 && used + word_width > width {
            lines.push(current.trim_end().to_string());
            current = String::new();
            used = 0;
        }
        if word_width > width {
            let mut pieces = hard_wrap(chunk, width);
            let last = pieces.pop().unwrap_or_default();
            lines.append(&mut pieces);
            used = text_width(&last);
            current = last;
        } else {
            current.push_str(chunk);
            used += text_width(chunk);
        }
    }
    lines.push(current.trim_end().to_string());
    lines
}

/// The input text cut into rows of at most `width` cells, and the cursor as
/// (row, column).
fn input_layout(text: &str, cursor: usize, width: usize) -> (Vec<String>, (usize, usize)) {
    let width = width.max(1);
    let mut rows = vec![String::new()];
    let mut used = 0;
    let mut at = (0, 0);
    let count = text.chars().count();
    for (i, c) in text.chars().chain(std::iter::once(' ')).enumerate() {
        let last = i == count;
        if i == cursor {
            // A char that does not fit moves to the next row, and the cursor with it.
            let w = if last { 1 } else { cell_width(c) };
            let wraps = used > 0 && used + w > width;
            at = if wraps {
                (rows.len(), 0)
            } else {
                (rows.len() - 1, used)
            };
        }
        if last {
            break;
        }
        if c == '\n' {
            rows.push(String::new());
            used = 0;
            continue;
        }
        let w = cell_width(c);
        if used > 0 && used + w > width {
            rows.push(String::new());
            used = 0;
        }
        if let Some(row) = rows.last_mut() {
            row.push(c);
        }
        used += w;
    }
    if at.0 >= rows.len() {
        rows.push(String::new());
    }
    (rows, at)
}

/// A count of parameters as `134.5M`.
fn count(n: u64) -> String {
    let n = n as f64;
    if n >= 1e9 {
        format!("{:.1}B", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.1}M", n / 1e6)
    } else if n >= 1e3 {
        format!("{:.0}K", n / 1e3)
    } else {
        format!("{n:.0}")
    }
}

/// A line of `spans` padded with `fill` to `width` cells.
fn padded(mut spans: Vec<Span<'static>>, width: usize, fill: Style) -> Line<'static> {
    let used: usize = spans.iter().map(Span::width).sum();
    if used < width {
        spans.push(Span::styled(" ".repeat(width - used), fill));
    }
    Line::from(spans)
}

/// The rows of a rectangle that starts at row `y` and is `height` high,
/// kept inside `area`.
fn rows_at(area: Rect, y: u16, height: u16) -> Rect {
    let y = y.min(area.y + area.height);
    Rect {
        y,
        height: height.min(area.y + area.height - y),
        ..area
    }
}

/// What the header and the start screen say about the model.
fn model_line(header: &Header) -> String {
    let mut parts = vec![header.model.clone()];
    if let Some(n) = header.parameters {
        parts.push(format!("{} params", count(n)));
    }
    if let Some(adapter) = &header.adapter {
        parts.push(format!("adapter {adapter}"));
    }
    parts.join("  \u{b7}  ")
}

/// The header of a running chat: the name, the model, the device on the right.
fn draw_header(frame: &mut Frame<'_>, area: Rect, header: &Header, theme: &Theme) {
    let width = usize::from(area.width);
    let name = "Ferrotensor";
    let mut text = model_line(header);
    let device = header.device.clone();
    let room = width.saturating_sub(name.len() + 2);
    let show_device = !device.is_empty() && text_width(&text) + text_width(&device) + 2 <= room;
    if !show_device {
        text = truncate(&text, room);
    }
    let mut spans = vec![
        Span::styled(name, theme.bold()),
        Span::styled(format!("  {text}"), theme.muted()),
    ];
    if show_device {
        let used = name.len() + 2 + text_width(&text);
        let gap = width.saturating_sub(used + text_width(&device));
        spans.push(Span::styled(" ".repeat(gap), theme.base()));
        spans.push(Span::styled(device, theme.muted()));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)).style(theme.base()), area);
}

/// The input box height for this many rows of text.
fn prompt_height(text_rows: usize, screen_height: u16) -> u16 {
    let most = (usize::from(screen_height) / 3).max(6);
    to_u16((text_rows + 3).clamp(4, most.max(4)))
}

/// The start screen.
// Returns the input box, for the command list.
fn draw_start(frame: &mut Frame<'_>, area: Rect, app: &mut App, theme: &Theme) -> Rect {
    app.page = 1;
    let width = area.width.min(START_WIDTH);
    let text_width = usize::from(width).saturating_sub(INDENT + 2);
    let (rows, cursor) = input_layout(&app.input(), app.cursor(), text_width);
    let prompt_rows = prompt_height(rows.len(), area.height);
    let show_mark = area.height >= 12;
    let mark_rows: u16 = if area.width < 44 { 1 } else { 3 };
    let total = if show_mark { mark_rows + 1 } else { 0 } + prompt_rows + 2;
    let top = area.y + area.height.saturating_sub(total + 1) / 2;
    let mut y = top;
    if show_mark {
        let lines = mark(theme, area.width < 44);
        frame.render_widget(
            Paragraph::new(lines).style(theme.base()),
            rows_at(area, y, mark_rows),
        );
        y += mark_rows + 1;
    }
    let prompt = Rect {
        x: area.x + (area.width - width) / 2,
        width,
        ..rows_at(area, y, prompt_rows)
    };
    draw_prompt(frame, prompt, app, &rows, cursor, theme);
    let info = truncate(&model_line(&app.header), usize::from(area.width));
    let info = if app.header.device.is_empty() {
        info
    } else {
        truncate(
            &format!("{info}  \u{b7}  {}", app.header.device),
            usize::from(area.width),
        )
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(info, theme.muted())).centered())
            .style(theme.base()),
        rows_at(area, y + prompt_rows + 1, 1),
    );
    let footer = Rect {
        y: area.y + area.height.saturating_sub(1),
        height: area.height.min(1),
        ..area
    };
    draw_footer(frame, footer, app, theme);
    prompt
}

/// Ferrotensor's mark: three bars that get shorter, a tensor being sliced,
/// and the name beside them.
fn mark(theme: &Theme, small: bool) -> Vec<Line<'static>> {
    if small {
        return vec![Line::from(Span::styled("ferrotensor", theme.bold())).centered()];
    }
    let bar = |text: &str| Span::styled(text.to_string(), theme.accent());
    let rows = [
        (
            bar("\u{2580}\u{2580}\u{2580}\u{2580}\u{2580}\u{2580}\u{2580}"),
            "",
            false,
        ),
        (
            bar(" \u{2580}\u{2580}\u{2580}\u{2580}\u{2580} "),
            "ferro",
            false,
        ),
        (bar("  \u{2580}\u{2580}\u{2580}  "), "tensor", true),
    ];
    rows.into_iter()
        .map(|(shape, word, strong)| {
            let style = if strong { theme.bold() } else { theme.muted() };
            Line::from(vec![
                shape,
                Span::styled("   ", theme.base()),
                Span::styled(format!("{word:<6}"), style),
            ])
            .centered()
        })
        .collect()
}

/// The running chat.
// Returns the input box, for the command list.
fn draw_session(frame: &mut Frame<'_>, area: Rect, app: &mut App, theme: &Theme) -> Rect {
    let text_width = usize::from(area.width).saturating_sub(INDENT + 2);
    let (rows, cursor) = input_layout(&app.input(), app.cursor(), text_width);
    let prompt_rows = prompt_height(rows.len(), area.height);
    let layout = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(1),
        Constraint::Length(prompt_rows),
        Constraint::Length(1),
    ])
    .split(area);
    draw_header(frame, layout[0], &app.header, theme);
    draw_conversation(frame, layout[1], layout[2], app, theme);
    draw_prompt(frame, layout[3], app, &rows, cursor, theme);
    draw_footer(frame, layout[4], app, theme);
    layout[3]
}

/// One logical line of a reply, with its style, wrapped to `width`.
fn reply_line(
    text: &str,
    in_code: bool,
    theme: &Theme,
    width: usize,
    bar: Option<Span<'static>>,
) -> Vec<Line<'static>> {
    let heading =
        !in_code && text.starts_with('#') && text.trim_start_matches('#').starts_with(' ');
    let style = if in_code {
        theme.code()
    } else if heading {
        theme.bold()
    } else {
        theme.base()
    };
    let pieces = if in_code {
        hard_wrap(text, width)
    } else {
        word_wrap(text, width)
    };
    pieces
        .into_iter()
        .map(|piece| {
            let mut spans = lead(bar.clone(), theme);
            match piece.strip_suffix(CURSOR) {
                Some(rest) => {
                    spans.push(Span::styled(rest.to_string(), style));
                    spans.push(Span::styled(CURSOR.to_string(), theme.accent()));
                }
                None => spans.push(Span::styled(piece, style)),
            }
            Line::from(spans)
        })
        .collect()
}

/// The first columns of a reply line: the bar and two spaces in `/compare`,
/// three spaces otherwise.
fn lead(bar: Option<Span<'static>>, theme: &Theme) -> Vec<Span<'static>> {
    match bar {
        Some(bar) => vec![bar, Span::styled("  ", theme.base())],
        None => vec![Span::styled("   ", theme.base())],
    }
}

/// The muted line under a reply: who, how long, how fast.
fn meta_line(who: Who, state: ReplyState, stats: Option<&ReplyStats>, app: &App) -> String {
    let mut parts: Vec<String> = Vec::new();
    if who == Who::Model {
        parts.push("Ferro".to_string());
        parts.push(app.header.model.clone());
    }
    if let Some(stats) = stats {
        parts.push(format!("{:.1}s", stats.seconds));
        if let Some(speed) = stats.tokens_per_second {
            parts.push(format!("{speed:.1} tok/s"));
        }
    }
    if state == ReplyState::Stopped {
        parts.push("interrupted".to_string());
    }
    parts.join(" \u{b7} ")
}

/// The lines of a reply.
fn reply_lines(
    who: Who,
    text: &str,
    state: ReplyState,
    stats: Option<&ReplyStats>,
    app: &App,
    theme: &Theme,
    width: usize,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let bar = match who {
        Who::Model => None,
        Who::Base => Some(Span::styled(BAR, theme.accent())),
        Who::Adapter => Some(Span::styled(BAR, theme.tuned())),
    };
    match who {
        Who::Model => {}
        Who::Base => lines.push(Line::from(vec![
            Span::styled(format!("{BAR} "), theme.accent()),
            Span::styled(" BASE  ", theme.bold()),
            Span::styled(app.header.model.clone(), theme.muted()),
        ])),
        Who::Adapter => {
            let name = app.header.adapter.as_deref().unwrap_or("adapter");
            lines.push(Line::from(vec![
                Span::styled(format!("{BAR} "), theme.tuned()),
                Span::styled(" TUNED  ", theme.bold()),
                Span::styled(format!("+ lora:{name}"), theme.muted()),
            ]));
        }
    }
    let inner = width.saturating_sub(INDENT + 1).max(1);
    if text.is_empty() && state == ReplyState::Streaming {
        let frame = SPINNER[app.ticks % SPINNER.len()];
        let mut spans = lead(bar, theme);
        spans.push(Span::styled(format!("{frame} thinking"), theme.muted()));
        lines.push(Line::from(spans));
        return lines;
    }
    let mut shown = text.to_string();
    if state == ReplyState::Streaming {
        shown.push(CURSOR);
    }
    let mut in_code = false;
    for part in shown.split('\n') {
        if let Some(rest) = part.trim_start().strip_prefix("```") {
            in_code = !in_code;
            let label = rest.trim_end_matches(CURSOR).trim();
            let mut line = lead(bar.clone(), theme);
            line.push(Span::styled(
                if label.is_empty() {
                    "\u{2500}\u{2500}"
                } else {
                    label
                }
                .to_string(),
                theme.muted(),
            ));
            if part.ends_with(CURSOR) {
                line.push(Span::styled(CURSOR.to_string(), theme.accent()));
            }
            lines.push(Line::from(line));
            continue;
        }
        lines.extend(reply_line(part, in_code, theme, inner, bar.clone()));
    }
    if state != ReplyState::Streaming {
        let meta = meta_line(who, state, stats, app);
        if !meta.is_empty() {
            let mut spans = lead(bar, theme);
            spans.push(Span::styled(meta, theme.muted()));
            lines.push(Line::from(spans));
        }
    }
    lines
}

/// Every line of the conversation at this width.
fn conversation_lines(app: &App, theme: &Theme, width: usize) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let bar = |theme: &Theme| Span::styled(format!("{BAR}  "), theme.accent_panel());
    let blank = Line::from(Span::styled("", theme.base()));
    for (i, entry) in app.entries.iter().enumerate() {
        match entry {
            Entry::User(text) => {
                let inner = width.saturating_sub(INDENT + 2).max(1);
                lines.push(padded(vec![bar(theme)], width, theme.panel()));
                for part in text.split('\n') {
                    for piece in word_wrap(part, inner) {
                        lines.push(padded(
                            vec![bar(theme), Span::styled(piece, theme.panel())],
                            width,
                            theme.panel(),
                        ));
                    }
                }
                lines.push(padded(vec![bar(theme)], width, theme.panel()));
                lines.push(blank.clone());
            }
            Entry::Reply { who, text, state } => {
                let stats = app.metas.get(&i);
                lines.extend(reply_lines(
                    *who,
                    &clean(text),
                    *state,
                    stats,
                    app,
                    theme,
                    width,
                ));
                lines.push(blank.clone());
            }
            Entry::Notice(text) => {
                let room = width.saturating_sub(INDENT + 1).max(1);
                for part in text.split('\n') {
                    let pieces = if part.starts_with(' ') || part.contains("  ") {
                        hard_wrap(part, room)
                    } else {
                        word_wrap(part, room)
                    };
                    for piece in pieces {
                        lines.push(Line::from(Span::styled(
                            format!("   {piece}"),
                            theme.muted(),
                        )));
                    }
                }
                lines.push(blank.clone());
            }
            Entry::Error(text) => {
                let room = width.saturating_sub(INDENT + 1).max(1);
                for piece in word_wrap(&format!("Error: {text}"), room) {
                    lines.push(Line::from(Span::styled(
                        format!("   {piece}"),
                        theme.error(),
                    )));
                }
                lines.push(blank.clone());
            }
        }
    }
    lines
}

fn draw_conversation(frame: &mut Frame<'_>, area: Rect, strip: Rect, app: &mut App, theme: &Theme) {
    let height = usize::from(area.height);
    app.page = height.max(1);
    let lines = conversation_lines(app, theme, usize::from(area.width));
    let total = lines.len();
    let max_scroll = total.saturating_sub(height);
    app.scroll = app.scroll.min(max_scroll);
    let end = total - app.scroll;
    let start = end.saturating_sub(height);
    let window: Vec<Line<'static>> = lines[start..end].to_vec();
    frame.render_widget(Paragraph::new(window).style(theme.base()), area);
    if app.scroll > 0 {
        let note =
            Line::from(Span::styled("Jump to latest \u{2193}", theme.muted())).right_aligned();
        frame.render_widget(Paragraph::new(note).style(theme.base()), strip);
    }
}

/// The input box: a bar, the text, and a row of numbers under it.
fn draw_prompt(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    rows: &[String],
    cursor: (usize, usize),
    theme: &Theme,
) {
    let width = usize::from(area.width);
    let bar = || Span::styled(format!("{BAR}  "), theme.accent_prompt());
    let visible = usize::from(area.height).saturating_sub(3).max(1);
    let first = (cursor.0 + 1).saturating_sub(visible);
    let mut lines = vec![padded(vec![bar()], width, theme.prompt())];
    if app.input().is_empty() {
        let placeholder = if app.busy {
            "The reply is running. Esc interrupts it."
        } else {
            "Ask anything\u{2026} \"Who trained you?\""
        };
        lines.push(padded(
            vec![
                bar(),
                Span::styled(placeholder.to_string(), theme.muted_prompt()),
            ],
            width,
            theme.prompt(),
        ));
    } else {
        for row in rows.iter().skip(first).take(visible) {
            lines.push(padded(
                vec![bar(), Span::styled(row.clone(), theme.prompt())],
                width,
                theme.prompt(),
            ));
        }
    }
    while lines.len() + 1 < usize::from(area.height) {
        lines.push(padded(vec![bar()], width, theme.prompt()));
    }
    let mut meta = vec![bar()];
    meta.extend(prompt_meta(app, theme, width.saturating_sub(INDENT + 2)));
    lines.push(padded(meta, width, theme.prompt()));
    frame.render_widget(Paragraph::new(lines).style(theme.prompt()), area);
    let x = to_u16(INDENT + cursor.1).min(area.width.saturating_sub(1));
    let y = to_u16(1 + cursor.0.saturating_sub(first));
    if y < area.height {
        frame.set_cursor_position((area.x + x, area.y + y));
    }
}

/// The numbers under the input: model, adapter, context use, speed.
// When the row is too narrow the adapter goes first, then the model, then the speed.
fn prompt_meta(app: &App, theme: &Theme, width: usize) -> Vec<Span<'static>> {
    let mut parts: Vec<(String, Style)> = Vec::new();
    let muted = theme.muted_prompt();
    parts.push((app.header.model.clone(), muted));
    if let Some(adapter) = &app.header.adapter {
        parts.push((format!("lora:{adapter}"), muted));
    }
    let context = match app.header.context_limit {
        Some(limit) => format!("ctx {}/{limit}", app.context_tokens),
        None => format!("ctx {}", app.context_tokens),
    };
    let full = app
        .header
        .context_limit
        .is_some_and(|limit| app.context_tokens * 10 > limit * 9);
    parts.push((context, if full { theme.error_prompt() } else { muted }));
    if let Some(speed) = app.last_tokens_per_second {
        parts.push((format!("{speed:.1} tok/s"), muted));
    }
    let joined = |parts: &[(String, Style)]| -> usize {
        parts.iter().map(|(t, _)| text_width(t)).sum::<usize>() + 5 * parts.len().saturating_sub(1)
    };
    // The adapter is the second part when there is one, else the model is.
    let mut drop_order: Vec<&str> = Vec::new();
    if app.header.adapter.is_some() {
        drop_order.push("adapter");
    }
    drop_order.push("model");
    drop_order.push("speed");
    for what in drop_order {
        if joined(&parts) <= width {
            break;
        }
        match what {
            "adapter" => parts.retain(|(t, _)| !t.starts_with("lora:")),
            "model" => parts.retain(|(t, _)| *t != app.header.model),
            _ => parts.retain(|(t, _)| !t.ends_with("tok/s")),
        }
    }
    let mut spans = Vec::new();
    for (i, (text, style)) in parts.into_iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled("  \u{b7}  ", muted));
        }
        spans.push(Span::styled(truncate(&text, width), style));
    }
    spans
}

/// The footer: what is going on at the left, the one hint at the right.
fn draw_footer(frame: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let width = usize::from(area.width);
    let spinner = SPINNER[app.ticks % SPINNER.len()];
    let key = |text: &str| Span::styled(text.to_string(), theme.bold());
    let mut left: Vec<Span<'static>> = Vec::new();
    if let Some(hint) = &app.hint {
        left.push(Span::styled(truncate(hint, width), theme.warning()));
    } else if app.esc_armed() {
        left.push(Span::styled(format!("{spinner} "), theme.accent()));
        left.push(Span::styled("esc again to interrupt", theme.warning()));
    } else if app.busy {
        left.push(Span::styled(format!("{spinner} "), theme.accent()));
        left.push(key("esc"));
        left.push(Span::styled(" interrupt", theme.muted()));
    } else if app.quit_armed() {
        left.push(Span::styled("ctrl+c again to quit", theme.warning()));
    }
    let left_width: usize = left.iter().map(Span::width).sum();
    let hint_width = "ctrl+p commands".len();
    let mut spans = left;
    if width >= 44 && left_width + hint_width < width {
        spans.push(Span::styled(
            " ".repeat(width - left_width - hint_width),
            theme.base(),
        ));
        spans.push(key("ctrl+p"));
        spans.push(Span::styled(" commands", theme.muted()));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)).style(theme.base()), area);
}

/// The slash commands above the input box.
fn draw_popup(frame: &mut Frame<'_>, screen: Rect, prompt: Rect, app: &App, theme: &Theme) {
    let commands = app.popup();
    if commands.is_empty() || app.palette.is_some() {
        return;
    }
    let room = prompt.y.saturating_sub(screen.y);
    let height = to_u16(commands.len()).min(room).min(8);
    if height == 0 {
        return;
    }
    let width = prompt.width;
    let rect = Rect {
        x: prompt.x,
        y: prompt.y - height,
        width,
        height,
    };
    let widest = commands.iter().map(|c| c.name.len()).max().unwrap_or(0);
    let shown = usize::from(height);
    let selected = app.popup_row.min(commands.len() - 1);
    let first = (selected + 1).saturating_sub(shown);
    let lines: Vec<Line<'static>> = commands
        .iter()
        .enumerate()
        .skip(first)
        .take(shown)
        .map(|(i, c)| {
            let (name_style, help_style, fill) = if i == selected {
                (theme.selected(), theme.selected(), theme.selected())
            } else {
                (theme.accent_panel(), theme.muted_panel(), theme.popup())
            };
            let mut line = padded(
                vec![
                    Span::styled(format!(" {:<widest$}  ", c.name), name_style),
                    Span::styled(c.help.to_string(), help_style),
                ],
                usize::from(width),
                fill,
            );
            cut_line(&mut line, usize::from(width));
            line
        })
        .collect();
    frame.render_widget(Clear, rect);
    frame.render_widget(Paragraph::new(lines).style(theme.popup()), rect);
}

/// The palette that Ctrl-P opens, centred on the screen.
fn draw_palette(frame: &mut Frame<'_>, screen: Rect, app: &App, theme: &Theme) {
    let Some(palette) = &app.palette else {
        return;
    };
    let width = screen.width.min(PALETTE_WIDTH);
    let height = screen.height.min(PALETTE_HEIGHT);
    if width < 8 || height < 5 {
        return;
    }
    let rect = Rect {
        x: screen.x + (screen.width - width) / 2,
        y: screen.y + (screen.height - height) / 2,
        width,
        height,
    };
    let w = usize::from(width);
    let rows: Vec<PaletteRow> = app.palette_rows();
    let list_height = usize::from(height).saturating_sub(4);
    let selected = palette.row.min(rows.len().saturating_sub(1));
    let first = (selected + 1).saturating_sub(list_height);
    let mut lines = vec![
        padded(
            vec![Span::styled(
                "  Commands",
                theme.panel().add_modifier(Modifier::BOLD),
            )],
            w,
            theme.panel(),
        ),
        padded(vec![], w, theme.panel()),
    ];
    let search = if palette.query.is_empty() {
        Span::styled("Search commands", theme.muted_panel())
    } else {
        Span::styled(palette.query.clone(), theme.panel())
    };
    lines.push(padded(
        vec![Span::styled("  ", theme.panel()), search],
        w,
        theme.panel(),
    ));
    lines.push(padded(vec![], w, theme.panel()));
    let widest = rows.iter().map(|r| r.name.len()).max().unwrap_or(0);
    for (i, row) in rows.iter().enumerate().skip(first).take(list_height) {
        let (name_style, help_style, fill) = if i == selected {
            (theme.selected(), theme.selected(), theme.selected())
        } else {
            (theme.accent_panel(), theme.muted_panel(), theme.popup())
        };
        let mut line = padded(
            vec![
                Span::styled(format!("  {:<widest$}  ", row.name), name_style),
                Span::styled(row.help.to_string(), help_style),
            ],
            w,
            fill,
        );
        cut_line(&mut line, w);
        lines.push(line);
    }
    if rows.is_empty() {
        lines.push(padded(
            vec![Span::styled("  no command matches", theme.muted_panel())],
            w,
            theme.panel(),
        ));
    }
    frame.render_widget(Clear, rect);
    frame.render_widget(Paragraph::new(lines).style(theme.panel()), rect);
    let typed = to_u16(text_width(&palette.query));
    frame.set_cursor_position((rect.x + 2 + typed.min(width.saturating_sub(3)), rect.y + 2));
}

/// Cuts the spans of `line` so that it is at most `width` cells wide.
fn cut_line(line: &mut Line<'static>, width: usize) {
    let mut used = 0;
    for span in &mut line.spans {
        let room = width.saturating_sub(used);
        if span.width() > room {
            span.content = truncate(&span.content, room).into();
        }
        used += span.width();
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::chat_tui::state::Event;
    use crate::chat_tui::theme::ColorMode;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::backend::TestBackend;
    use ratatui::style::Color;
    use ratatui::Terminal;

    fn header() -> Header {
        Header {
            model: "SmolLM2-135M-Instruct".to_string(),
            parameters: Some(134_515_008),
            adapter: Some("run/lora_adapters.safetensors".to_string()),
            device: "NVIDIA A10G (Vulkan)".to_string(),
            context_limit: Some(8192),
        }
    }

    fn app(can_compare: bool) -> App {
        App::new(header(), can_compare, None)
    }

    fn stats(new_tokens: usize, context: usize) -> ReplyStats {
        ReplyStats {
            new_tokens,
            tokens_per_second: Some(212.4),
            decode_steps: new_tokens,
            decode_seconds: 0.5,
            seconds: 2.1,
            context_tokens: context,
            stopped: false,
        }
    }

    fn key(app: &mut App, code: KeyCode) {
        app.on_key(KeyEvent::new(code, KeyModifiers::NONE));
    }

    fn type_text(app: &mut App, text: &str) {
        for c in text.chars() {
            key(app, KeyCode::Char(c));
        }
    }

    fn send(app: &mut App, text: &str) {
        type_text(app, text);
        key(app, KeyCode::Enter);
    }

    fn screen(app: &mut App, mode: ColorMode, width: u16, height: u16) -> Terminal<TestBackend> {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("test backend");
        let theme = Theme::new(mode);
        terminal
            .draw(|frame| draw(frame, app, &theme))
            .expect("draw");
        terminal
    }

    fn lines_of(terminal: &Terminal<TestBackend>) -> Vec<String> {
        let buffer = terminal.backend().buffer();
        let width = usize::from(buffer.area.width);
        buffer
            .content()
            .chunks(width)
            .map(|row| {
                row.iter()
                    .map(|cell| cell.symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect()
    }

    fn row_with(rows: &[String], needle: &str) -> usize {
        rows.iter()
            .position(|r| r.contains(needle))
            .unwrap_or_else(|| panic!("no row has {needle:?} in\n{}", rows.join("\n")))
    }

    fn fg_at(terminal: &Terminal<TestBackend>, x: usize, y: usize) -> Color {
        terminal
            .backend()
            .buffer()
            .cell((u16::try_from(x).expect("x"), u16::try_from(y).expect("y")))
            .expect("cell")
            .fg
    }

    /// The column of the first char of `needle` in row `y`, in chars.
    fn column(rows: &[String], y: usize, needle: &str) -> usize {
        let row = &rows[y];
        let at = row
            .find(needle)
            .unwrap_or_else(|| panic!("{needle:?} not in {row:?}"));
        row[..at].chars().count()
    }

    #[test]
    fn the_start_screen_centres_the_mark_over_an_input_box_of_75_columns() {
        let mut app = app(true);
        let terminal = screen(&mut app, ColorMode::True, 130, 30);
        let rows = lines_of(&terminal);
        assert_eq!(rows.len(), 30);
        let top = row_with(
            &rows,
            "\u{2580}\u{2580}\u{2580}\u{2580}\u{2580}\u{2580}\u{2580}",
        );
        assert!(rows[top + 1].contains("ferro"), "{}", rows[top + 1]);
        assert!(
            rows[top + 2].trim_end().ends_with("tensor"),
            "{}",
            rows[top + 2]
        );
        let placeholder = row_with(&rows, "Ask anything\u{2026} \"Who trained you?\"");
        assert_eq!(placeholder, top + 5);
        // The box is 75 wide and centred in the 126 columns inside the padding.
        assert_eq!(column(&rows, placeholder, "\u{2503}"), 2 + (126 - 75) / 2);
        let meta = row_with(&rows, "ctx 0/8192");
        assert_eq!(meta, placeholder + 2);
        // At 75 columns the adapter name is the first part to go.
        assert!(
            rows[meta].contains("SmolLM2-135M-Instruct  \u{b7}  ctx 0/8192"),
            "{}",
            rows[meta]
        );
        let info = row_with(&rows, "134.5M params");
        assert_eq!(info, meta + 2);
        assert!(
            rows[info].contains("NVIDIA A10G (Vulkan)"),
            "{}",
            rows[info]
        );
        assert!(!rows.iter().any(|r| r.contains("Ferrotensor")));
        assert!(rows[29].ends_with("ctrl+p commands"), "{}", rows[29]);
        let mut terminal = terminal;
        let cursor = terminal.get_cursor_position().expect("cursor");
        assert_eq!(
            (usize::from(cursor.x), usize::from(cursor.y)),
            (2 + (126 - 75) / 2 + 3, placeholder)
        );
    }

    #[test]
    fn a_narrow_or_short_start_screen_drops_the_mark_down_to_one_line() {
        let mut app = app(false);
        let rows = lines_of(&screen(&mut app, ColorMode::True, 40, 24));
        assert!(
            rows.iter().any(|r| r.trim() == "ferrotensor"),
            "{}",
            rows.join("\n")
        );
        assert!(!rows
            .iter()
            .any(|r| r.contains("tensor") && r.contains("ferro ")));
        assert!(!rows[23].contains("ctrl+p"), "{}", rows[23]);
        let rows = lines_of(&screen(&mut app, ColorMode::True, 80, 10));
        assert!(!rows.iter().any(|r| r.contains('\u{2580}')));
        assert!(rows.iter().any(|r| r.contains("Ask anything")));
    }

    #[test]
    fn a_running_chat_has_a_header_the_conversation_the_input_and_a_footer() {
        let mut app = app(false);
        send(&mut app, "Why is the sky blue?");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "Because of Rayleigh".to_string()));
        let terminal = screen(&mut app, ColorMode::True, 140, 30);
        let rows = lines_of(&terminal);
        assert!(
            rows[0].starts_with("  Ferrotensor  SmolLM2-135M-Instruct  \u{b7}  134.5M params"),
            "{}",
            rows[0]
        );
        assert!(rows[0].ends_with("NVIDIA A10G (Vulkan)"), "{}", rows[0]);
        let user = row_with(&rows, "Why is the sky blue?");
        assert_eq!(rows[user], "  \u{2503}  Why is the sky blue?");
        let reply = row_with(&rows, "Because of Rayleigh");
        assert_eq!(rows[reply], "     Because of Rayleigh\u{258c}");
        assert_eq!(reply, user + 3);
        assert!(row_with(&rows, "The reply is running. Esc interrupts it.") >= 25);
        assert!(
            rows[29].starts_with("  \u{280b} esc interrupt"),
            "{}",
            rows[29]
        );
        assert!(rows[29].ends_with("ctrl+p commands"), "{}", rows[29]);
        // The user message sits on a panel, the bar is blue.
        let bar_x = 2;
        assert_eq!(fg_at(&terminal, bar_x, user), Color::Rgb(0x76, 0x99, 0xfe));
        let cell = terminal
            .backend()
            .buffer()
            .cell((20, u16::try_from(user).expect("y")))
            .expect("cell");
        assert_eq!(cell.bg, Color::Rgb(0x14, 0x14, 0x14));
    }

    #[test]
    fn a_user_message_has_one_padding_row_above_and_below_and_a_blank_row_after() {
        let mut app = app(false);
        send(&mut app, "hello");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "hi".to_string()));
        let rows = lines_of(&screen(&mut app, ColorMode::True, 80, 24));
        let user = row_with(&rows, "hello");
        assert_eq!(rows[user - 1], "  \u{2503}");
        assert_eq!(rows[user + 1], "  \u{2503}");
        assert_eq!(rows[user + 2], "");
        assert_eq!(rows[user + 3], "     hi\u{258c}");
    }

    #[test]
    fn a_reply_that_has_not_started_shows_the_spinner() {
        let mut app = app(false);
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Model));
        let rows = lines_of(&screen(&mut app, ColorMode::True, 80, 24));
        assert!(rows[row_with(&rows, "thinking")].starts_with("     \u{280b} thinking"));
    }

    #[test]
    fn a_first_esc_changes_the_footer_to_ask_for_the_second() {
        let mut app = app(false);
        send(&mut app, "hi");
        key(&mut app, KeyCode::Esc);
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        assert!(
            rows[23].starts_with("  \u{280b} esc again to interrupt"),
            "{}",
            rows[23]
        );
        assert_eq!(fg_at(&terminal, 5, 23), Color::Rgb(0xf5, 0xa7, 0x42));
    }

    #[test]
    fn a_finished_reply_has_a_muted_line_with_model_time_and_speed() {
        let mut app = app(false);
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "Hello there.".to_string()));
        app.on_event(Event::Done(Who::Model, stats(6, 30)));
        app.on_event(Event::TurnEnd);
        let terminal = screen(&mut app, ColorMode::True, 100, 30);
        let rows = lines_of(&terminal);
        let reply = row_with(&rows, "Hello there.");
        assert_eq!(rows[reply], "     Hello there.");
        assert_eq!(
            rows[reply + 1],
            "     Ferro \u{b7} SmolLM2-135M-Instruct \u{b7} 2.1s \u{b7} 212.4 tok/s"
        );
        assert_eq!(fg_at(&terminal, 6, reply + 1), Color::Rgb(0x80, 0x80, 0x80));
        // The input box repeats the speed and the context use.
        let meta = row_with(&rows, "ctx 30/8192");
        assert!(rows[meta].contains("212.4 tok/s"), "{}", rows[meta]);
        assert!(rows[29].starts_with("  ") && rows[29].ends_with("ctrl+p commands"));
        assert!(!rows[29].contains("esc"));
    }

    #[test]
    fn a_stopped_reply_says_interrupted() {
        let mut app = app(false);
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "Hel".to_string()));
        app.on_event(Event::Done(
            Who::Model,
            ReplyStats {
                stopped: true,
                ..stats(2, 20)
            },
        ));
        app.on_event(Event::TurnEnd);
        let rows = lines_of(&screen(&mut app, ColorMode::True, 100, 30));
        assert!(rows[row_with(&rows, "interrupted")].ends_with("212.4 tok/s \u{b7} interrupted"));
    }

    #[test]
    fn a_context_over_90_percent_is_red_in_the_input_box() {
        let mut app = app(false);
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "x".to_string()));
        app.on_event(Event::Done(Who::Model, stats(6, 8000)));
        app.on_event(Event::TurnEnd);
        let terminal = screen(&mut app, ColorMode::True, 100, 30);
        let rows = lines_of(&terminal);
        let meta = row_with(&rows, "ctx 8000/8192");
        let x = column(&rows, meta, "ctx 8000");
        assert_eq!(fg_at(&terminal, x, meta), Color::Rgb(0xef, 0x6c, 0x6c));
        let model_x = column(&rows, meta, "SmolLM2");
        assert_eq!(
            fg_at(&terminal, model_x, meta),
            Color::Rgb(0x80, 0x80, 0x80)
        );
    }

    #[test]
    fn the_numbers_under_the_input_drop_the_adapter_then_the_model_then_the_speed() {
        let mut app = app(true);
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Done(Who::Model, stats(6, 30)));
        let theme = Theme::new(ColorMode::True);
        let text = |width| -> String {
            prompt_meta(&app, &theme, width)
                .iter()
                .map(|s| s.content.to_string())
                .collect()
        };
        assert_eq!(
            text(100),
            "SmolLM2-135M-Instruct  \u{b7}  lora:run/lora_adapters.safetensors  \u{b7}  ctx 30/8192  \u{b7}  212.4 tok/s"
        );
        assert_eq!(
            text(60),
            "SmolLM2-135M-Instruct  \u{b7}  ctx 30/8192  \u{b7}  212.4 tok/s"
        );
        assert_eq!(text(30), "ctx 30/8192  \u{b7}  212.4 tok/s");
        assert_eq!(text(12), "ctx 30/8192");
    }

    #[test]
    fn compare_shows_the_base_answer_with_a_blue_bar_above_the_tuned_one_with_an_orange_bar() {
        let mut app = app(true);
        app.on_event(Event::Compare(true));
        send(&mut app, "Say hi");
        app.on_event(Event::Begin(Who::Base));
        app.on_event(Event::Delta(Who::Base, "Hello from the base.".to_string()));
        app.on_event(Event::Done(Who::Base, stats(6, 30)));
        app.on_event(Event::Begin(Who::Adapter));
        app.on_event(Event::Delta(
            Who::Adapter,
            "Hi from the adapter.".to_string(),
        ));
        app.on_event(Event::Done(Who::Adapter, stats(6, 50)));
        app.on_event(Event::TurnEnd);
        let terminal = screen(&mut app, ColorMode::True, 100, 30);
        let rows = lines_of(&terminal);
        let base_label = row_with(&rows, "BASE  SmolLM2-135M-Instruct");
        let base_text = row_with(&rows, "Hello from the base.");
        let tuned_label = row_with(&rows, "TUNED  + lora:run/lora_adapters.safetensors");
        let tuned_text = row_with(&rows, "Hi from the adapter.");
        assert_eq!(rows[base_label], "  \u{2503}  BASE  SmolLM2-135M-Instruct");
        assert_eq!(rows[base_text], "  \u{2503}  Hello from the base.");
        assert_eq!(rows[base_text + 1], "  \u{2503}  2.1s \u{b7} 212.4 tok/s");
        assert_eq!(base_text, base_label + 1);
        assert_eq!(tuned_text, tuned_label + 1);
        assert!(base_text < tuned_label);
        assert_eq!(
            fg_at(&terminal, 2, base_label),
            Color::Rgb(0x76, 0x99, 0xfe)
        );
        assert_eq!(
            fg_at(&terminal, 2, tuned_label),
            Color::Rgb(0xec, 0xb0, 0x81)
        );
        assert_eq!(
            fg_at(&terminal, 2, tuned_text),
            Color::Rgb(0xec, 0xb0, 0x81)
        );
        let meta = row_with(&rows, "ctx 50/8192");
        assert!(rows[meta].contains("212.4 tok/s"), "{}", rows[meta]);
    }

    #[test]
    fn an_80_by_24_terminal_keeps_every_part_on_screen() {
        let mut app = app(true);
        app.on_event(Event::Compare(true));
        send(
            &mut app,
            "A long question that needs more than one line to show on a narrow terminal, so it wraps",
        );
        app.on_event(Event::Begin(Who::Base));
        app.on_event(Event::Delta(
            Who::Base,
            "word ".repeat(40)
                + "supercalifragilisticexpialidocious_and_then_some_more_letters_to_fill_a_whole_line_of_eighty_cells",
        ));
        let terminal = screen(&mut app, ColorMode::Ansi16, 80, 24);
        let rows = lines_of(&terminal);
        assert_eq!(rows.len(), 24);
        assert!(
            rows[0].starts_with("  Ferrotensor  SmolLM2-135M-Instruct"),
            "{}",
            rows[0]
        );
        assert!(rows[23].ends_with("ctrl+p commands"), "{}", rows[23]);
        assert!(rows[23].contains("esc interrupt"), "{}", rows[23]);
        assert_eq!(app.page, 24 - 1 - 1 - 4 - 1);
        assert!(row_with(&rows, "The reply is running") >= 19);
        for row in &rows {
            assert!(text_width(row) <= 80, "{row}");
        }
        assert!(rows.iter().any(|r| r.contains("supercalifragilistic")));
        assert!(
            rows.iter().any(|r| r.contains("line_of_eighty_cells")),
            "{}",
            rows.join("\n")
        );
    }

    #[test]
    fn a_tall_input_grows_the_box_up_to_a_third_of_the_screen() {
        let mut app = app(false);
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Done(Who::Model, stats(2, 10)));
        app.on_event(Event::TurnEnd);
        type_text(&mut app, "one");
        for line in [
            "two", "three", "four", "five", "six", "seven", "eight", "nine",
        ] {
            app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
            type_text(&mut app, line);
        }
        let rows = lines_of(&screen(&mut app, ColorMode::True, 80, 24));
        // 24 rows: the box is at most max(6, 24 / 3) = 8 rows, three of them are not text.
        let first_visible = row_with(&rows, "five");
        assert!(
            rows[first_visible - 1].trim() == "\u{2503}",
            "{}",
            rows.join("\n")
        );
        assert!(rows.iter().any(|r| r.contains("nine")));
        assert!(!rows.iter().any(|r| r.contains("four")));
    }

    #[test]
    fn scrolling_up_shows_older_lines_and_the_jump_strip() {
        let mut app = app(false);
        for i in 0..12 {
            app.on_event(Event::Notice(format!("note number {i}")));
        }
        let rows = lines_of(&screen(&mut app, ColorMode::True, 80, 24));
        assert!(rows.iter().any(|r| r.contains("note number 11")));
        assert!(!rows.iter().any(|r| r.contains("note number 0")));
        assert!(!rows.iter().any(|r| r.contains("Jump to latest")));
        assert_eq!(app.scroll, 0);
        key(&mut app, KeyCode::PageUp);
        let rows = lines_of(&screen(&mut app, ColorMode::True, 80, 24));
        assert!(app.scroll > 0);
        let strip = row_with(&rows, "Jump to latest \u{2193}");
        assert!(rows[strip].ends_with("Jump to latest \u{2193}"));
        for _ in 0..10 {
            key(&mut app, KeyCode::PageUp);
        }
        let rows = lines_of(&screen(&mut app, ColorMode::True, 80, 24));
        assert!(
            rows.iter().any(|r| r.contains("note number 0")),
            "{}",
            rows.join("\n")
        );
        // 24 lines of notes in 17 rows: the scroll is held at 7.
        assert_eq!(app.scroll, 7);
    }

    #[test]
    fn typing_a_slash_lists_the_commands_above_the_input_and_marks_the_first() {
        let mut app = app(true);
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Done(Who::Model, stats(2, 10)));
        app.on_event(Event::TurnEnd);
        type_text(&mut app, "/c");
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        let clear = row_with(&rows, "/clear");
        assert_eq!(clear + 1, row_with(&rows, "/compare"));
        let input = row_with(&rows, "\u{2503}  /c");
        assert_eq!(clear + 2, input - 1);
        assert!(rows[clear].contains("start a new conversation"));
        assert!(rows[clear + 1].contains("answer each message with the base model and the adapter"));
        let buffer = terminal.backend().buffer();
        let first = buffer
            .cell((3, u16::try_from(clear).expect("row")))
            .expect("cell");
        let second = buffer
            .cell((3, u16::try_from(clear + 1).expect("row")))
            .expect("cell");
        assert_ne!(first.style(), second.style());
    }

    #[test]
    fn the_popup_leaves_out_compare_without_an_adapter() {
        let mut app = App::new(
            Header {
                adapter: None,
                ..header()
            },
            false,
            None,
        );
        type_text(&mut app, "/c");
        let rows = lines_of(&screen(&mut app, ColorMode::True, 80, 24));
        assert!(rows.iter().any(|r| r.contains("/clear")));
        assert!(!rows.iter().any(|r| r.contains("/compare")));
    }

    #[test]
    fn ctrl_p_opens_the_commands_palette_in_the_middle() {
        let mut app = app(true);
        send(&mut app, "hi");
        app.on_event(Event::TurnEnd);
        app.on_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL));
        let terminal = screen(&mut app, ColorMode::True, 100, 30);
        let rows = lines_of(&terminal);
        let title = row_with(&rows, "Commands");
        assert_eq!(title, (30 - 14) / 2);
        assert_eq!(column(&rows, title, "Commands"), (100 - 60) / 2 + 2);
        assert_eq!(rows[title + 2].trim(), "Search commands");
        assert!(rows[title + 4].contains("/help"));
        assert!(rows
            .iter()
            .any(|r| r.contains("Newline") && r.contains("shift+enter")));
        type_text(&mut app, "comp");
        let rows = lines_of(&screen(&mut app, ColorMode::True, 100, 30));
        assert_eq!(rows[title + 2].trim(), "comp");
        assert!(rows[title + 4].contains("/compare"), "{}", rows[title + 4]);
        assert!(!rows.iter().any(|r| r.contains("/help")));
    }

    #[test]
    fn an_error_is_one_red_line() {
        let mut app = app(false);
        app.on_event(Event::Error(
            "the message is longer than the context".to_string(),
        ));
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        let at = row_with(&rows, "longer than the context");
        assert_eq!(
            rows[at],
            "     Error: the message is longer than the context"
        );
        assert_eq!(fg_at(&terminal, 8, at), Color::Rgb(0xef, 0x6c, 0x6c));
    }

    #[test]
    fn a_code_block_loses_its_fences_and_gets_the_code_color() {
        let mut app = app(false);
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(
            Who::Model,
            "Run:\n```bash\ncargo build\n```\n# Done".to_string(),
        ));
        app.on_event(Event::Done(Who::Model, stats(10, 40)));
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        assert!(!rows.iter().any(|r| r.contains("```")));
        let label = row_with(&rows, "bash");
        assert_eq!(rows[label + 1], "     cargo build");
        assert_eq!(fg_at(&terminal, 6, label + 1), Color::Rgb(0x9e, 0xe7, 0x7a));
        assert_eq!(rows[label + 3], "     # Done");
    }

    #[test]
    fn no_color_draws_no_color_in_any_cell() {
        for empty in [true, false] {
            let mut app = app(true);
            if !empty {
                send(&mut app, "hello");
                app.on_event(Event::Begin(Who::Model));
                app.on_event(Event::Delta(Who::Model, "world".to_string()));
                app.on_event(Event::Error("boom".to_string()));
            }
            app.on_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL));
            let terminal = screen(&mut app, ColorMode::Mono, 80, 24);
            for cell in terminal.backend().buffer().content() {
                assert_eq!(cell.fg, Color::Reset, "{cell:?}");
                assert_eq!(cell.bg, Color::Reset, "{cell:?}");
            }
        }
    }

    #[test]
    fn the_16_color_screen_keeps_the_bars_and_paints_no_background() {
        let mut app = app(true);
        app.on_event(Event::Compare(true));
        send(&mut app, "hello");
        app.on_event(Event::Begin(Who::Adapter));
        app.on_event(Event::Delta(Who::Adapter, "world".to_string()));
        let terminal = screen(&mut app, ColorMode::Ansi16, 80, 24);
        let rows = lines_of(&terminal);
        let user = row_with(&rows, "hello");
        assert_eq!(fg_at(&terminal, 2, user), Color::Blue);
        let tuned = row_with(&rows, "world");
        assert_eq!(fg_at(&terminal, 2, tuned), Color::Yellow);
        for cell in terminal.backend().buffer().content() {
            assert_eq!(cell.bg, Color::Reset, "{cell:?}");
        }
    }

    #[test]
    fn a_tiny_terminal_does_not_panic() {
        for (w, h) in [(1, 1), (10, 3), (20, 5), (30, 8), (5, 40), (44, 12)] {
            for with_chat in [false, true] {
                let mut app = app(true);
                if with_chat {
                    send(&mut app, "hello");
                    app.on_event(Event::Notice(
                        "a note that is long enough to wrap".to_string(),
                    ));
                }
                type_text(&mut app, "/c");
                let _ = screen(&mut app, ColorMode::True, w, h);
                type_text(&mut app, "\u{4e2d}\u{6587} text");
                let _ = screen(&mut app, ColorMode::Ansi256, w, h);
                app.on_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL));
                let _ = screen(&mut app, ColorMode::Ansi16, w, h);
            }
        }
    }

    #[test]
    fn long_input_wraps_and_the_cursor_follows() {
        let (rows, at) = input_layout("abcdefghij", 10, 4);
        assert_eq!(rows, vec!["abcd", "efgh", "ij"]);
        assert_eq!(at, (2, 2));
        let (rows, at) = input_layout("ab\ncd", 3, 10);
        assert_eq!(rows, vec!["ab", "cd"]);
        assert_eq!(at, (1, 0));
        let (rows, at) = input_layout("abcd", 4, 4);
        assert_eq!(rows, vec!["abcd", ""]);
        assert_eq!(at, (1, 0));
        let (rows, at) = input_layout("", 0, 4);
        assert_eq!(rows, vec![""]);
        assert_eq!(at, (0, 0));
    }

    #[test]
    fn word_wrap_breaks_at_spaces_and_cuts_long_words() {
        assert_eq!(
            word_wrap("the quick brown fox", 9),
            vec!["the quick", "brown fox"]
        );
        assert_eq!(
            word_wrap("  indented text here", 12),
            vec!["  indented", "text here"]
        );
        assert_eq!(
            word_wrap("abcdefghijkl mn", 5),
            vec!["abcde", "fghij", "kl mn"]
        );
        assert_eq!(word_wrap("", 5), vec![""]);
        assert_eq!(
            word_wrap("\u{4e2d}\u{6587}\u{4e2d}\u{6587}", 4),
            vec!["\u{4e2d}\u{6587}", "\u{4e2d}\u{6587}"]
        );
    }

    #[test]
    fn counts_and_truncation_read_plainly() {
        assert_eq!(count(134_515_008), "134.5M");
        assert_eq!(count(1_711_376_384), "1.7B");
        assert_eq!(count(54_000), "54K");
        assert_eq!(count(12), "12");
        assert_eq!(truncate("abcdef", 4), "abc\u{2026}");
        assert_eq!(truncate("abcdef", 6), "abcdef");
        assert_eq!(truncate("abc", 0), "");
    }

    #[test]
    fn a_128_position_context_shows_the_meter_and_turns_red_near_the_limit() {
        let mut app = App::new(
            Header {
                context_limit: Some(128),
                ..header()
            },
            false,
            None,
        );
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "A short reply".to_string()));
        app.on_event(Event::Done(Who::Model, stats(64, 100)));
        app.on_event(Event::TurnEnd);
        let terminal = screen(&mut app, ColorMode::True, 100, 30);
        let rows = lines_of(&terminal);
        let meta = row_with(&rows, "ctx 100/128");
        let x = column(&rows, meta, "ctx 100");
        assert_eq!(fg_at(&terminal, x, meta), Color::Rgb(0x80, 0x80, 0x80));
        send(&mut app, "again");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "cut".to_string()));
        app.on_event(Event::Done(Who::Model, stats(28, 120)));
        app.on_event(Event::TurnEnd);
        let terminal = screen(&mut app, ColorMode::True, 100, 30);
        let rows = lines_of(&terminal);
        let meta = row_with(&rows, "ctx 120/128");
        let x = column(&rows, meta, "ctx 120");
        assert_eq!(fg_at(&terminal, x, meta), Color::Rgb(0xef, 0x6c, 0x6c));
    }

    /// No cell may hold a control character or a bidirectional override.
    fn assert_no_controls(terminal: &Terminal<TestBackend>) {
        for cell in terminal.backend().buffer().content() {
            for c in cell.symbol().chars() {
                assert!(
                    !c.is_control()
                        && !('\u{202a}'..='\u{202e}').contains(&c)
                        && !('\u{2066}'..='\u{2069}').contains(&c),
                    "cell holds {:?}",
                    cell.symbol()
                );
            }
        }
    }

    const HOSTILE: [&str; 7] = [
        "a\x1b[2Jb",
        "a\x1b]52;c;QUJD\x07b",
        "a\u{9b}2Jb",
        "a\x7fb",
        "a\u{202e}b\u{2066}c",
        "a\x00\x08\x0cb",
        "a\x1b]0;title\x1b\\b",
    ];

    #[test]
    fn control_characters_in_a_model_reply_never_reach_a_cell() {
        for text in HOSTILE {
            let mut app = app(true);
            send(&mut app, "hi");
            app.on_event(Event::Begin(Who::Model));
            app.on_event(Event::Delta(Who::Model, text.to_string()));
            let terminal = screen(&mut app, ColorMode::True, 100, 30);
            assert_no_controls(&terminal);
            let rows = lines_of(&terminal);
            assert!(
                rows.iter().any(|r| r.contains('a') && r.contains('b')),
                "{text:?}\n{}",
                rows.join("\n")
            );
        }
    }

    #[test]
    fn control_characters_in_compare_replies_never_reach_a_cell() {
        let mut app = app(true);
        app.on_event(Event::Compare(true));
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Base));
        app.on_event(Event::Delta(Who::Base, "x\x1b[2Jy".to_string()));
        app.on_event(Event::Delta(
            Who::Adapter,
            "x\x1b]52;c;QUJD\x07y".to_string(),
        ));
        assert_no_controls(&screen(&mut app, ColorMode::True, 100, 30));
    }

    #[test]
    fn control_characters_in_pasted_text_never_reach_a_cell() {
        for text in HOSTILE {
            let mut app = app(true);
            app.on_paste(text);
            assert_no_controls(&screen(&mut app, ColorMode::True, 100, 30));
            // Sent, the message shows in the conversation and goes to the model clean.
            key(&mut app, KeyCode::Enter);
            let terminal = screen(&mut app, ColorMode::True, 100, 30);
            assert_no_controls(&terminal);
            assert!(!app
                .entries
                .iter()
                .any(|e| matches!(e, Entry::User(t) if t.chars().any(char::is_control))));
        }
    }

    #[test]
    fn control_characters_typed_into_the_input_never_reach_a_cell() {
        let mut app = app(true);
        for c in ['a', '\x1b', '\u{9b}', '\x7f', '\u{202e}', 'b'] {
            app.on_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
        }
        assert_no_controls(&screen(&mut app, ColorMode::True, 100, 30));
        type_text(&mut app, "\n");
    }

    #[test]
    fn control_characters_in_notices_errors_and_names_never_reach_a_cell() {
        let evil = "a\x1b[2Jb\x1b]52;c;QUJD\x07c";
        let mut app = App::new(
            Header {
                model: evil.to_string(),
                parameters: Some(1),
                adapter: Some(evil.to_string()),
                device: evil.to_string(),
                context_limit: Some(8192),
            },
            true,
            Some(evil.to_string()),
        );
        app.on_event(Event::Notice(evil.to_string()));
        app.on_event(Event::Error(evil.to_string()));
        app.on_saved(Ok((std::path::PathBuf::from(evil), 2)));
        app.on_saved(Err(evil.to_string()));
        for width in [60, 100, 140] {
            assert_no_controls(&screen(&mut app, ColorMode::True, width, 30));
        }
        send(&mut app, "/system");
        app.on_event(Event::TurnEnd);
        assert_no_controls(&screen(&mut app, ColorMode::True, 100, 30));
        app.on_event(Event::Compare(true));
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Base));
        app.on_event(Event::Done(Who::Base, stats(2, 10)));
        assert_no_controls(&screen(&mut app, ColorMode::True, 100, 30));
        app.on_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL));
        type_text(&mut app, "x\x1b");
        assert_no_controls(&screen(&mut app, ColorMode::True, 100, 30));
    }

    #[test]
    fn the_start_screen_and_a_tiny_one_hold_no_controls_either() {
        let mut app = App::new(
            Header {
                model: "m\x1b[2J".to_string(),
                parameters: None,
                adapter: None,
                device: "d\u{9b}".to_string(),
                context_limit: None,
            },
            false,
            None,
        );
        for (w, h) in [(130, 30), (40, 24), (10, 3)] {
            assert_no_controls(&screen(&mut app, ColorMode::True, w, h));
        }
    }

    #[test]
    fn ordinary_text_in_any_script_and_emoji_stay_as_they_are() {
        let text = "Привет, 你好, مرحبا, नमस्ते 😀 ñ é";
        let mut app = app(false);
        send(&mut app, "hi");
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, text.to_string()));
        let terminal = screen(&mut app, ColorMode::True, 100, 30);
        let rows = lines_of(&terminal);
        // The test backend leaves a blank cell after a wide character.
        let flat: String = rows.join("").split_whitespace().collect();
        assert!(
            flat.contains("Привет,你好,مرحبا,नमस्ते😀ñé"),
            "{}",
            rows.join("\n")
        );
    }

    #[test]
    fn a_tab_in_a_reply_becomes_spaces_and_a_control_becomes_a_visible_mark() {
        let mut app = app(false);
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "a\tb\x1bc".to_string()));
        let rows = lines_of(&screen(&mut app, ColorMode::True, 100, 30));
        assert!(
            rows.iter().any(|r| r == "     a    b\u{fffd}c\u{258c}"),
            "{}",
            rows.join("\n")
        );
    }

    #[test]
    fn the_input_box_height_follows_the_text_up_to_a_third_of_the_screen() {
        assert_eq!(prompt_height(1, 24), 4);
        assert_eq!(prompt_height(3, 24), 6);
        assert_eq!(prompt_height(9, 24), 8);
        assert_eq!(prompt_height(9, 60), 12);
        assert_eq!(prompt_height(1, 3), 4);
    }
}
