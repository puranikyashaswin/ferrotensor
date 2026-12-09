//! Drawing of the chat screen.
//!
//! The layout, top to bottom: a header line, the conversation, the input box
//! and one status line. User messages sit in a panel with an accent bar on
//! the left, replies are plain wrapped text, and the slash commands open in a
//! list above the input box.

use super::state::{App, Command, Entry, Header, ReplyState, Who};
use super::theme::Theme;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph};
use ratatui::Frame;

/// Frames of the spinner, one per tick.
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// The block the streaming cursor is drawn with.
const CURSOR: char = '\u{258c}';

/// The bar at the left of the user's messages and of the input box.
const BAR: &str = "\u{2503}";

/// Most lines of text the input box shows at once.
const INPUT_LINES: usize = 5;

/// Draws the whole screen.
pub fn draw(frame: &mut Frame<'_>, app: &mut App, theme: &Theme) {
    let area = frame.area();
    frame.render_widget(Block::new().style(theme.base()), area);

    let width = usize::from(area.width);
    let (input_lines, cursor) = input_layout(&app.input(), app.cursor(), width.saturating_sub(3));
    let shown = input_lines.len().clamp(1, INPUT_LINES);
    let input_height = u16::try_from(shown + 2).unwrap_or(3);
    let rows = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(input_height),
        Constraint::Length(1),
    ])
    .split(area);
    let (header, conversation, input, status) = (rows[0], rows[1], rows[2], rows[3]);

    draw_header(frame, header, &app.header, theme);
    draw_conversation(frame, conversation, app, theme);
    draw_input(frame, input, app, &input_lines, cursor, theme);
    draw_status(frame, status, app, theme);
    draw_popup(frame, conversation, input, app, theme);
}

/// Width of one char in terminal cells.
fn cell_width(c: char) -> usize {
    if c.is_ascii() {
        usize::from(!c.is_ascii_control())
    } else {
        Span::raw(c.to_string()).width()
    }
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
/// A word longer than a line is cut. Leading spaces stay.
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
    for (i, c) in text.chars().chain(std::iter::once(' ')).enumerate() {
        let last = i == text.chars().count();
        if i == cursor {
            // A char that does not fit moves to the next row, and the cursor with it.
            let w = if last { 1 } else { cell_width(c) };
            let row = if used > 0 && used + w > width {
                rows.len()
            } else {
                rows.len() - 1
            };
            at = (row, if row == rows.len() { 0 } else { used });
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

fn draw_header(frame: &mut Frame<'_>, area: Rect, header: &Header, theme: &Theme) {
    let width = usize::from(area.width);
    let mut left = vec![Span::styled(" Ferrotensor ", theme.accent_panel())];
    let mut parts = vec![header.model.clone()];
    if let Some(n) = header.parameters {
        parts.push(format!("{} params", count(n)));
    }
    if let Some(adapter) = &header.adapter {
        parts.push(format!("adapter {adapter}"));
    }
    let device = header.device.clone();
    let name_width = " Ferrotensor ".len();
    let device_width = text_width(&device) + 1;
    let mut text = parts.join("  \u{b7}  ");
    let room = width.saturating_sub(name_width + 2);
    // The device goes on the right when both fit; the model text comes first.
    let show_device = !device.is_empty() && text_width(&text) + device_width + 2 <= room;
    if !show_device {
        text = truncate(&text, room);
    }
    left.push(Span::styled(format!(" {text}"), theme.muted_panel()));
    let mut line = padded(
        left,
        width.saturating_sub(if show_device { device_width } else { 0 }),
        theme.panel(),
    );
    if show_device {
        line.spans
            .push(Span::styled(format!("{device} "), theme.muted_panel()));
    }
    frame.render_widget(Paragraph::new(line).style(theme.panel()), area);
}

/// One logical line of a reply with its style.
fn reply_line(text: &str, in_code: bool, theme: &Theme, width: usize) -> Vec<Line<'static>> {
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
            let mut spans = vec![Span::styled("  ", theme.base())];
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

/// The lines of a reply.
fn reply_lines(
    who: Who,
    text: &str,
    state: ReplyState,
    app: &App,
    theme: &Theme,
    width: usize,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    match who {
        Who::Model => {}
        Who::Base => lines.push(Line::from(vec![
            Span::styled("  \u{25cf} ", theme.muted()),
            Span::styled("base model", theme.muted()),
        ])),
        Who::Adapter => {
            let name = app.header.adapter.as_deref().unwrap_or("adapter");
            lines.push(Line::from(vec![
                Span::styled("  \u{25cf} ", theme.accent()),
                Span::styled(format!("with adapter {name}"), theme.accent()),
            ]));
        }
    }
    let inner = width.saturating_sub(2).max(1);
    if text.is_empty() && state == ReplyState::Streaming {
        let frame = SPINNER[app.ticks % SPINNER.len()];
        lines.push(Line::from(Span::styled(
            format!("  {frame} thinking"),
            theme.muted(),
        )));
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
            let mut line = vec![Span::styled(
                format!(
                    "  {}",
                    if label.is_empty() {
                        "\u{2500}\u{2500}"
                    } else {
                        label
                    }
                ),
                theme.muted(),
            )];
            if part.ends_with(CURSOR) {
                line.push(Span::styled(CURSOR.to_string(), theme.accent()));
            }
            lines.push(Line::from(line));
            continue;
        }
        lines.extend(reply_line(part, in_code, theme, inner));
    }
    if state == ReplyState::Stopped {
        lines.push(Line::from(Span::styled("  stopped", theme.muted())));
    }
    lines
}

/// Every line of the conversation at this width.
fn conversation_lines(app: &App, theme: &Theme, width: usize) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let bar = |theme: &Theme| Span::styled(format!("{BAR} "), theme.accent_panel());
    let blank = Line::from(Span::styled("", theme.base()));
    for (i, entry) in app.entries.iter().enumerate() {
        match entry {
            Entry::User(text) => {
                let inner = width.saturating_sub(3).max(1);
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
                if matches!(app.entries.get(i + 1), Some(Entry::User(_))) {
                    lines.push(blank.clone());
                }
            }
            Entry::Reply { who, text, state } => {
                lines.extend(reply_lines(*who, text, *state, app, theme, width));
                lines.push(blank.clone());
            }
            Entry::Notice(text) => {
                for part in text.split('\n') {
                    let pieces = if part.starts_with(' ') || part.contains("  ") {
                        hard_wrap(part, width.saturating_sub(2).max(1))
                    } else {
                        word_wrap(part, width.saturating_sub(2).max(1))
                    };
                    for piece in pieces {
                        lines.push(Line::from(Span::styled(
                            format!("  {piece}"),
                            theme.muted(),
                        )));
                    }
                }
                lines.push(blank.clone());
            }
            Entry::Error(text) => {
                for (n, piece) in word_wrap(text, width.saturating_sub(4).max(1))
                    .into_iter()
                    .enumerate()
                {
                    let lead = if n == 0 { "\u{2717} " } else { "  " };
                    lines.push(Line::from(Span::styled(
                        format!("  {lead}{piece}"),
                        theme.error(),
                    )));
                }
                lines.push(blank.clone());
            }
        }
    }
    lines
}

/// What an empty conversation shows.
fn welcome(app: &App, theme: &Theme, height: usize) -> Vec<Line<'static>> {
    let centred = |text: String, style: Style| Line::from(Span::styled(text, style)).centered();
    let mut lines = vec![centred("Ferrotensor".to_string(), theme.accent())];
    if height >= 4 {
        lines.push(Line::from(""));
        lines.push(centred(
            "Type a message and press Enter.".to_string(),
            theme.base(),
        ));
        lines.push(centred(
            "Type / for commands. Esc stops a reply.".to_string(),
            theme.muted(),
        ));
    }
    if let (Some(system), true) = (&app.system, height >= 7) {
        lines.push(Line::from(""));
        lines.push(centred(
            format!("system: {}", truncate(system, 60)),
            theme.muted(),
        ));
    }
    lines
}

fn draw_conversation(frame: &mut Frame<'_>, area: Rect, app: &mut App, theme: &Theme) {
    let height = usize::from(area.height);
    app.page = height.max(1);
    if app.entries.is_empty() {
        let lines = welcome(app, theme, height);
        let top = height.saturating_sub(lines.len()) / 2;
        let rect = Rect {
            y: area.y + u16::try_from(top).unwrap_or(0),
            height: area.height.saturating_sub(u16::try_from(top).unwrap_or(0)),
            ..area
        };
        frame.render_widget(Paragraph::new(lines).style(theme.base()), rect);
        return;
    }
    let lines = conversation_lines(app, theme, usize::from(area.width));
    let total = lines.len();
    let max_scroll = total.saturating_sub(height);
    app.scroll = app.scroll.min(max_scroll);
    let end = total - app.scroll;
    let start = end.saturating_sub(height);
    let window: Vec<Line<'static>> = lines[start..end].to_vec();
    frame.render_widget(Paragraph::new(window).style(theme.base()), area);
    if app.scroll > 0 && area.height > 0 {
        let note = format!(" \u{2193} {} more lines below ", app.scroll);
        let width = u16::try_from(text_width(&note))
            .unwrap_or(area.width)
            .min(area.width);
        let rect = Rect {
            x: area.x + area.width - width,
            y: area.y + area.height - 1,
            width,
            height: 1,
        };
        frame.render_widget(Paragraph::new(Span::styled(note, theme.selected())), rect);
    }
}

fn draw_input(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    rows: &[String],
    cursor: (usize, usize),
    theme: &Theme,
) {
    let width = usize::from(area.width);
    let bar_style = if app.busy {
        theme.muted_panel()
    } else {
        theme.accent_panel()
    };
    let bar = || Span::styled(format!("{BAR} "), bar_style);
    let visible = usize::from(area.height).saturating_sub(2).max(1);
    let first = (cursor.0 + 1).saturating_sub(visible);
    let mut lines = vec![padded(vec![bar()], width, theme.panel())];
    if app.input().is_empty() {
        let placeholder = if app.busy {
            "Esc stops the reply"
        } else {
            "Ask anything, or type / for commands"
        };
        lines.push(padded(
            vec![
                bar(),
                Span::styled(placeholder.to_string(), theme.muted_panel()),
            ],
            width,
            theme.panel(),
        ));
    } else {
        for row in rows.iter().skip(first).take(visible) {
            lines.push(padded(
                vec![bar(), Span::styled(row.clone(), theme.panel())],
                width,
                theme.panel(),
            ));
        }
    }
    lines.push(padded(vec![bar()], width, theme.panel()));
    frame.render_widget(Paragraph::new(lines).style(theme.panel()), area);
    let x = u16::try_from(2 + cursor.1)
        .unwrap_or(0)
        .min(area.width.saturating_sub(1));
    let y = u16::try_from(1 + cursor.0.saturating_sub(first)).unwrap_or(1);
    if !app.busy && y < area.height {
        frame.set_cursor_position((area.x + x, area.y + y));
    }
}

fn draw_status(frame: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let width = usize::from(area.width);
    let mut left: Vec<String> = Vec::new();
    if app.busy {
        left.push(format!("{} generating", SPINNER[app.ticks % SPINNER.len()]));
    }
    left.push(match app.last_tokens_per_second {
        Some(speed) => format!("{speed:.1} tok/s"),
        None => "- tok/s".to_string(),
    });
    left.push(match app.header.context_limit {
        Some(limit) => format!("{}/{limit} tokens", app.context_tokens),
        None => format!("{} tokens", app.context_tokens),
    });
    if app.compare {
        left.push("compare".to_string());
    }
    let left = format!(" {}", left.join("  \u{b7}  "));
    let hints: &[&str] = if app.quit_armed() {
        &["ctrl+c again to quit"]
    } else if app.busy {
        &["esc stop"]
    } else {
        &[
            "enter send",
            "/ commands",
            "pgup/pgdn scroll",
            "ctrl+c twice quit",
        ]
    };
    let mut right = String::new();
    for count in (1..=hints.len()).rev() {
        right = hints[..count].join("  \u{b7}  ");
        if text_width(&left) + text_width(&right) + 3 <= width {
            break;
        }
        right.clear();
    }
    let mut spans = Vec::new();
    match &app.hint {
        Some(hint) => spans.push(Span::styled(
            format!(" {}", truncate(hint, width.saturating_sub(1))),
            theme.accent(),
        )),
        None => {
            spans.push(Span::styled(left.clone(), theme.muted()));
            if !right.is_empty() {
                let gap = width.saturating_sub(text_width(&left) + text_width(&right) + 1);
                spans.push(Span::styled(" ".repeat(gap), theme.base()));
                let style = if app.quit_armed() {
                    theme.accent()
                } else {
                    theme.muted()
                };
                spans.push(Span::styled(right, style));
            }
        }
    }
    frame.render_widget(Paragraph::new(Line::from(spans)).style(theme.base()), area);
}

fn draw_popup(frame: &mut Frame<'_>, conversation: Rect, input: Rect, app: &App, theme: &Theme) {
    let commands: Vec<Command> = app.popup();
    if commands.is_empty() {
        return;
    }
    let height = u16::try_from(commands.len())
        .unwrap_or(u16::MAX)
        .min(conversation.height);
    if height == 0 {
        return;
    }
    let width = input.width.min(72);
    let rect = Rect {
        x: input.x,
        y: input.y - height,
        width,
        height,
    };
    let widest = commands.iter().map(|c| c.name.len()).max().unwrap_or(0);
    let lines: Vec<Line<'static>> = commands
        .iter()
        .take(usize::from(height))
        .enumerate()
        .map(|(i, c)| {
            let selected = i == app.popup_row.min(commands.len() - 1);
            let (name_style, help_style) = if selected {
                (theme.selected(), theme.selected())
            } else {
                (theme.accent_panel(), theme.muted_panel())
            };
            let text = format!(" {:<widest$}  {}", c.name, c.help);
            let row_style = if selected {
                theme.selected()
            } else {
                theme.popup()
            };
            let name_len = widest + 3;
            let (name, help) = split_at_width(&text, name_len);
            padded(
                vec![
                    Span::styled(name, name_style),
                    Span::styled(help, help_style),
                ],
                usize::from(width),
                row_style,
            )
        })
        .collect();
    let lines: Vec<Line<'static>> = lines
        .into_iter()
        .map(|mut line| {
            cut_line(&mut line, usize::from(width));
            line
        })
        .collect();
    frame.render_widget(Clear, rect);
    frame.render_widget(Paragraph::new(lines).style(theme.popup()), rect);
}

/// Splits `text` after `chars` chars.
fn split_at_width(text: &str, chars: usize) -> (String, String) {
    let head: String = text.chars().take(chars).collect();
    let tail: String = text.chars().skip(chars).collect();
    (head, tail)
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
    use crate::chat_tui::state::{Event, ReplyStats};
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
            context_tokens: context,
            stopped: false,
        }
    }

    fn type_text(app: &mut App, text: &str) {
        for c in text.chars() {
            app.on_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
        }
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

    #[test]
    fn an_empty_chat_shows_the_header_a_welcome_the_placeholder_and_the_status() {
        let mut app = app(true);
        let terminal = screen(&mut app, ColorMode::True, 140, 30);
        let rows = lines_of(&terminal);
        assert_eq!(rows.len(), 30);
        // The device goes on the right when the line has room for it.
        assert!(
            rows[0].starts_with(
                " Ferrotensor  SmolLM2-135M-Instruct  \u{b7}  134.5M params  \u{b7}  adapter run/lora_adapters.safetensors  "
            ),
            "{}",
            rows[0]
        );
        assert!(rows[0].ends_with("NVIDIA A10G (Vulkan)"), "{}", rows[0]);
        assert!(row_with(&rows, "Type a message and press Enter.") > 0);
        assert!(row_with(&rows, "Ask anything, or type / for commands") >= 26);
        assert!(
            rows[29].starts_with(" - tok/s  \u{b7}  0/8192 tokens  "),
            "{}",
            rows[29]
        );
        assert!(
            rows[29].ends_with(
                "enter send  \u{b7}  / commands  \u{b7}  pgup/pgdn scroll  \u{b7}  ctrl+c twice quit"
            ),
            "{}",
            rows[29]
        );
        // On a narrower line the device is dropped and the rest stays whole.
        let narrow = lines_of(&screen(&mut app, ColorMode::True, 100, 30));
        assert!(
            narrow[0].ends_with("adapter run/lora_adapters.safetensors"),
            "{}",
            narrow[0]
        );
        // The cursor sits after the bar in the input box.
        let mut terminal = terminal;
        let cursor = terminal.get_cursor_position().expect("cursor");
        assert_eq!((cursor.x, cursor.y), (2, 27));
    }

    #[test]
    fn a_streaming_reply_shows_the_message_the_text_so_far_and_the_stop_hint() {
        let mut app = app(false);
        type_text(&mut app, "Why is the sky blue?");
        app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "Because of Rayleigh".to_string()));
        let terminal = screen(&mut app, ColorMode::True, 100, 30);
        let rows = lines_of(&terminal);
        let user = row_with(&rows, "Why is the sky blue?");
        assert_eq!(rows[user], "\u{2503} Why is the sky blue?");
        let reply = row_with(&rows, "Because of Rayleigh");
        assert_eq!(rows[reply], "  Because of Rayleigh\u{258c}");
        assert!(reply > user);
        assert!(rows[29].contains("generating"), "{}", rows[29]);
        assert!(rows[29].ends_with("esc stop"), "{}", rows[29]);
        assert!(row_with(&rows, "Esc stops the reply") >= 26);
        assert!(!rows[29].contains("enter send"));
    }

    #[test]
    fn a_reply_that_has_not_started_shows_the_spinner() {
        let mut app = app(false);
        type_text(&mut app, "hi");
        app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        app.on_event(Event::Begin(Who::Model));
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        assert!(rows[row_with(&rows, "thinking")].starts_with("  \u{280b} thinking"));
    }

    #[test]
    fn compare_shows_the_base_answer_above_the_adapter_answer_with_labels() {
        let mut app = app(true);
        app.on_event(Event::Compare(true));
        type_text(&mut app, "Say hi");
        app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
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
        let base_label = row_with(&rows, "\u{25cf} base model");
        let base_text = row_with(&rows, "Hello from the base.");
        let adapter_label = row_with(&rows, "\u{25cf} with adapter run/lora_adapters.safetensors");
        let adapter_text = row_with(&rows, "Hi from the adapter.");
        assert_eq!(base_text, base_label + 1);
        assert_eq!(adapter_text, adapter_label + 1);
        assert!(base_text < adapter_label);
        assert!(rows[29].contains("compare"), "{}", rows[29]);
        assert!(rows[29].starts_with(" 212.4 tok/s  \u{b7}  50/8192 tokens  \u{b7}  compare"));
    }

    #[test]
    fn an_80_by_24_terminal_keeps_every_part_on_screen() {
        let mut app = app(true);
        app.on_event(Event::Compare(true));
        type_text(&mut app, "A long question that needs more than one line to show on a narrow terminal, so it wraps");
        app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        app.on_event(Event::Begin(Who::Base));
        app.on_event(Event::Delta(
            Who::Base,
            "word ".repeat(40) + "supercalifragilisticexpialidocious_and_then_some_more_letters_to_fill_a_whole_line_of_eighty_cells",
        ));
        let terminal = screen(&mut app, ColorMode::Ansi16, 80, 24);
        let rows = lines_of(&terminal);
        assert_eq!(rows.len(), 24);
        assert!(
            rows[0].starts_with(" Ferrotensor  SmolLM2-135M-Instruct"),
            "{}",
            rows[0]
        );
        assert!(rows[23].starts_with(" "), "{}", rows[23]);
        assert!(rows[23].contains("tokens"), "{}", rows[23]);
        assert!(row_with(&rows, "Esc stops the reply") >= 20);
        assert_eq!(app.page, 24 - 1 - 3 - 1);
        for row in &rows {
            assert!(text_width(row) <= 80, "{row}");
        }
        // The long word is cut inside, not lost.
        assert!(rows.iter().any(|r| r.contains("supercalifragilistic")));
        assert!(
            rows.iter().any(|r| r.contains("line_of_eighty_cells")),
            "{}",
            rows.join("\n")
        );
    }

    #[test]
    fn scrolling_up_shows_older_lines_and_says_how_many_are_below() {
        let mut app = app(false);
        for i in 0..12 {
            app.on_event(Event::Notice(format!("note number {i}")));
        }
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        assert!(rows.iter().any(|r| r.contains("note number 11")));
        assert!(!rows.iter().any(|r| r.contains("note number 0")));
        assert_eq!(app.scroll, 0);
        app.on_key(KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE));
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        assert!(app.scroll > 0);
        assert!(
            rows.iter().any(|r| r.contains("more lines below")),
            "{}",
            rows.join("\n")
        );
        for _ in 0..10 {
            app.on_key(KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE));
        }
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        assert!(
            rows.iter().any(|r| r.contains("note number 0")),
            "{}",
            rows.join("\n")
        );
        // The scroll is held at the top of the text.
        assert_eq!(app.scroll, 5);
    }

    #[test]
    fn typing_a_slash_lists_the_commands_and_marks_the_first() {
        let mut app = app(true);
        type_text(&mut app, "/c");
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        let clear = row_with(&rows, "/clear");
        assert_eq!(clear + 1, row_with(&rows, "/compare"));
        assert!(rows[clear].contains("start a new conversation"));
        assert!(rows[clear + 1].contains("answer each message with the base model and the adapter"));
        let buffer = terminal.backend().buffer();
        // The highlighted row has the selected style, the next row has not.
        let first = buffer
            .cell((1, u16::try_from(clear).expect("row")))
            .expect("cell");
        let second = buffer
            .cell((1, u16::try_from(clear + 1).expect("row")))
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
        let terminal = screen(&mut app, ColorMode::True, 80, 24);
        let rows = lines_of(&terminal);
        assert!(rows.iter().any(|r| r.contains("/clear")));
        assert!(!rows.iter().any(|r| r.contains("/compare")));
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
            "  \u{2717} the message is longer than the context"
        );
        let cell = terminal
            .backend()
            .buffer()
            .cell((4, u16::try_from(at).expect("row")))
            .expect("cell");
        assert_eq!(cell.fg, Color::Rgb(0xe0, 0x6c, 0x75));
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
        assert_eq!(rows[label + 1], "  cargo build");
        let cell = terminal
            .backend()
            .buffer()
            .cell((2, u16::try_from(label + 1).expect("row")))
            .expect("cell");
        assert_eq!(cell.fg, Color::Rgb(0x7f, 0xd8, 0x8f));
        assert_eq!(rows[label + 3], "  # Done");
    }

    #[test]
    fn no_color_draws_no_color_in_any_cell() {
        let mut app = app(true);
        type_text(&mut app, "hello");
        app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "world".to_string()));
        app.on_event(Event::Error("boom".to_string()));
        let terminal = screen(&mut app, ColorMode::Mono, 80, 24);
        for cell in terminal.backend().buffer().content() {
            assert_eq!(cell.fg, Color::Reset, "{cell:?}");
            assert_eq!(cell.bg, Color::Reset, "{cell:?}");
        }
        let rows = lines_of(&terminal);
        assert!(rows.iter().any(|r| r.contains("world")));
    }

    #[test]
    fn a_tiny_terminal_does_not_panic() {
        for (w, h) in [(1, 1), (10, 3), (20, 5), (30, 8), (5, 40)] {
            let mut app = app(true);
            type_text(&mut app, "/c");
            app.on_event(Event::Notice(
                "a note that is long enough to wrap".to_string(),
            ));
            let _ = screen(&mut app, ColorMode::True, w, h);
            type_text(&mut app, "\u{4e2d}\u{6587} text");
            let _ = screen(&mut app, ColorMode::Ansi256, w, h);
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
}
