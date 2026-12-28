//! The state of the chat screen. Keys, mouse wheel turns and events of the
//! model thread go in; the state changes and a list of effects comes out. No
//! drawing and no terminal here, so every rule is a plain unit test.

use super::clean::{clean, clean_keep_tabs};
use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEvent, MouseEventKind};
use std::path::PathBuf;

/// Lines one turn of the mouse wheel scrolls.
const WHEEL_LINES: usize = 3;

/// Entries of the input history that are kept.
const HISTORY_LIMIT: usize = 200;

/// A slash command of the input box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Command {
    /// The name with its slash, such as `/help`.
    pub name: &'static str,
    /// One line for the popup and for `/help`.
    pub help: &'static str,
    /// Whether text may follow the name.
    pub takes_argument: bool,
}

/// Every slash command, in the order of the popup.
pub const COMMANDS: [Command; 7] = [
    Command {
        name: "/help",
        help: "show the commands and keys",
        takes_argument: false,
    },
    Command {
        name: "/clear",
        help: "start a new conversation",
        takes_argument: false,
    },
    Command {
        name: "/system",
        help: "set the system message and start over",
        takes_argument: true,
    },
    Command {
        name: "/compare",
        help: "answer each message with the base model and the adapter",
        takes_argument: false,
    },
    Command {
        name: "/stats",
        help: "show speed and context use",
        takes_argument: false,
    },
    Command {
        name: "/save",
        help: "save the conversation as Markdown: /save FILE",
        takes_argument: true,
    },
    Command {
        name: "/quit",
        help: "leave the chat",
        takes_argument: false,
    },
];

/// Who wrote a reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Who {
    /// The model of the chat.
    Model,
    /// The base model, in `/compare`.
    Base,
    /// The model with the adapter, in `/compare`.
    Adapter,
}

/// How far a reply has got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyState {
    /// Tokens still arrive.
    Streaming,
    /// The model ended the reply.
    Done,
    /// The reader stopped it.
    Stopped,
}

/// One block of the conversation.
#[derive(Debug, Clone, PartialEq)]
pub enum Entry {
    /// A message of the user.
    User(String),
    /// A reply of the model.
    Reply {
        /// Who wrote it.
        who: Who,
        /// The text so far.
        text: String,
        /// How far it has got.
        state: ReplyState,
    },
    /// A grey note of the program.
    Notice(String),
    /// A red line: a failed turn.
    Error(String),
}

/// What the header shows.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Header {
    /// The model's name.
    pub model: String,
    /// Its parameter count, when known.
    pub parameters: Option<u64>,
    /// The adapter's name, with `--lora`.
    pub adapter: Option<String>,
    /// The GPU and the backend.
    pub device: String,
    /// The most tokens the context holds, when the config says.
    pub context_limit: Option<usize>,
}

/// What one finished reply measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplyStats {
    /// New tokens of the reply.
    pub new_tokens: usize,
    /// Tokens after the prompt per second; `None` when no decode step ran.
    pub tokens_per_second: Option<f32>,
    /// Decode steps the speed counts.
    pub decode_steps: usize,
    /// Seconds those steps took.
    pub decode_seconds: f32,
    /// Seconds the whole reply took, from the prompt to the last token.
    pub seconds: f32,
    /// Prompt and new tokens now in the context.
    pub context_tokens: usize,
    /// Whether the reader ended the reply before the model did.
    pub stopped: bool,
}

/// A message from the model thread to the screen.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A reply starts.
    Begin(Who),
    /// New text of a reply.
    Delta(Who, String),
    /// A reply ended, or was stopped.
    Done(Who, ReplyStats),
    /// Sets the retained conversation token count after a rolled-back turn.
    Context(usize),
    /// A grey line.
    Notice(String),
    /// A red line; the turn failed.
    Error(String),
    /// The turn is over, whatever happened in it.
    TurnEnd,
    /// `/compare` is now on or off.
    Compare(bool),
}

/// Whether a character that arrives with Control and Alt together is text.
// AltGr arrives that way on Windows and types the character; on other platforms the chord is a
// shortcut such as Ctrl+Alt+C.
fn control_alt_is_text(windows: bool) -> bool {
    windows
}

/// Something the screen asks the world to do.
#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    /// Answer this message.
    Ask(String),
    /// End the running reply between two tokens.
    Stop,
    /// Start a new conversation and drop the KV cache.
    Clear,
    /// Set the system message (or remove it) and start a new conversation.
    System(Option<String>),
    /// Turn `/compare` on or off and start a new conversation.
    Compare(bool),
    /// Write the conversation as Markdown to this file.
    Save(PathBuf),
    /// Draw the whole screen again.
    Redraw,
    /// Leave the chat.
    Quit,
}

/// One row of the command palette (Ctrl-P).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaletteRow {
    /// The name: a slash command, or the name of a key action.
    pub name: &'static str,
    /// What it does, or the key that does it.
    pub help: &'static str,
    /// Whether choosing the row runs a slash command.
    pub is_command: bool,
    /// Whether text may follow the command.
    pub takes_argument: bool,
}

/// The palette that Ctrl-P opens: the same commands as the slash list, in a
/// box with a search line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Palette {
    /// What was typed into the search line.
    pub query: String,
    /// The highlighted row.
    pub row: usize,
}

/// Ticks (100 ms each) during which a first Esc waits for the second.
const ESC_WINDOW: usize = 50;

/// The whole state of the screen.
#[derive(Debug, Clone)]
pub struct App {
    /// What the header shows.
    pub header: Header,
    /// The conversation.
    pub entries: Vec<Entry>,
    /// The input box, one char per item.
    buffer: Vec<char>,
    /// The cursor, as an index into `buffer`.
    cursor: usize,
    /// Messages sent before, oldest first.
    history: Vec<String>,
    /// The history entry shown in the input box, if any.
    history_at: Option<usize>,
    /// What was typed before the walk through the history began.
    draft: String,
    /// Lines the view is above the end of the conversation; 0 follows it.
    pub scroll: usize,
    /// Lines of the conversation view, set by the last drawing.
    pub page: usize,
    /// Whether a reply is being made.
    pub busy: bool,
    /// Whether the adapter can be compared with the base model.
    pub can_compare: bool,
    /// Whether `/compare` is on.
    pub compare: bool,
    /// The system message, if any.
    pub system: Option<String>,
    /// Tokens of the speed of the last reply.
    pub last_tokens_per_second: Option<f32>,
    /// Prompt and new tokens in the context after the last reply.
    pub context_tokens: usize,
    /// Replies finished so far.
    pub replies: usize,
    /// New tokens of all replies so far.
    pub tokens_generated: usize,
    /// Decode steps of all replies so far.
    decode_steps: usize,
    /// Seconds of those steps.
    decode_seconds: f32,
    /// The row of the slash popup that Enter and Tab take.
    pub popup_row: usize,
    /// Whether Esc closed the popup for the text typed so far.
    popup_closed: bool,
    /// One Ctrl-C on an empty input has been seen.
    quit_armed: bool,
    /// A short line for the status bar, until the next key.
    pub hint: Option<String>,
    /// The command palette, while it is open.
    pub palette: Option<Palette>,
    /// What each finished reply measured, by index into `entries`.
    pub metas: std::collections::HashMap<usize, ReplyStats>,
    /// The tick of a first Esc on a running reply; a second one within
    /// [`ESC_WINDOW`] ticks stops it.
    esc_armed_at: Option<usize>,
    /// Frames drawn, for the spinner.
    pub ticks: usize,
}

impl App {
    /// An empty conversation.
    pub fn new(header: Header, can_compare: bool, system: Option<String>) -> Self {
        let header = Header {
            model: clean(&header.model),
            adapter: header.adapter.as_deref().map(clean),
            device: clean(&header.device),
            ..header
        };
        let system = system.as_deref().map(clean);
        Self {
            header,
            entries: Vec::new(),
            buffer: Vec::new(),
            cursor: 0,
            history: Vec::new(),
            history_at: None,
            draft: String::new(),
            scroll: 0,
            page: 20,
            busy: false,
            can_compare,
            compare: false,
            system,
            last_tokens_per_second: None,
            context_tokens: 0,
            replies: 0,
            tokens_generated: 0,
            decode_steps: 0,
            decode_seconds: 0.0,
            popup_row: 0,
            popup_closed: false,
            quit_armed: false,
            hint: None,
            palette: None,
            metas: std::collections::HashMap::new(),
            esc_armed_at: None,
            ticks: 0,
        }
    }

    /// The text of the input box.
    pub fn input(&self) -> String {
        self.buffer.iter().collect()
    }

    /// The cursor as a char index into [`App::input`].
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Replaces the input box, with the cursor at its end.
    pub fn set_input(&mut self, text: &str) {
        self.buffer = clean(text).chars().collect();
        self.cursor = self.buffer.len();
        self.popup_row = 0;
        self.popup_closed = false;
    }

    /// The commands the popup lists: the input starts with a slash, holds no
    /// space yet and Esc has not closed the list.
    pub fn popup(&self) -> Vec<Command> {
        let text = self.input();
        if self.popup_closed || !text.starts_with('/') || text.contains(char::is_whitespace) {
            return Vec::new();
        }
        let typed = text.to_lowercase();
        COMMANDS
            .iter()
            .filter(|c| self.can_compare || c.name != "/compare")
            .filter(|c| c.name.starts_with(&typed))
            .copied()
            .collect()
    }

    /// Whether the next Ctrl-C on an empty input quits.
    pub fn quit_armed(&self) -> bool {
        self.quit_armed
    }

    /// Whether a second Esc now stops the running reply.
    pub fn esc_armed(&self) -> bool {
        self.busy
            && self
                .esc_armed_at
                .is_some_and(|at| self.ticks.saturating_sub(at) <= ESC_WINDOW)
    }

    /// The rows of the palette that match what was typed.
    pub fn palette_rows(&self) -> Vec<PaletteRow> {
        let Some(palette) = &self.palette else {
            return Vec::new();
        };
        let query = palette.query.trim().to_lowercase();
        let mut rows: Vec<PaletteRow> = COMMANDS
            .iter()
            .filter(|c| self.can_compare || c.name != "/compare")
            .map(|c| PaletteRow {
                name: c.name,
                help: c.help,
                is_command: true,
                takes_argument: c.takes_argument,
            })
            .collect();
        rows.push(PaletteRow {
            name: "Newline",
            help: "shift+enter, alt+enter or ctrl+j",
            is_command: false,
            takes_argument: false,
        });
        rows.retain(|r| {
            r.name.to_lowercase().contains(&query) || r.help.to_lowercase().contains(&query)
        });
        rows
    }

    /// Average tokens per second over all replies.
    pub fn average_tokens_per_second(&self) -> Option<f32> {
        (self.decode_steps > 0 && self.decode_seconds > 0.0)
            .then_some(self.decode_steps as f32 / self.decode_seconds)
    }

    /// Takes a key press.
    pub fn on_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        self.on_key_on(key, cfg!(windows))
    }

    /// Takes a key press on a platform: `windows` is whether Control with Alt
    /// can be AltGr there.
    fn on_key_on(&mut self, key: KeyEvent, windows: bool) -> Vec<Effect> {
        if key.kind == KeyEventKind::Release {
            return Vec::new();
        }
        let was_armed = std::mem::take(&mut self.quit_armed);
        let esc_was_armed = self.esc_armed();
        self.esc_armed_at = None;
        self.hint = None;
        if self.palette.is_some() {
            return self.on_palette_key(key);
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        match key.code {
            KeyCode::Char(c) if ctrl && alt && control_alt_is_text(windows) => {
                self.insert(c);
                Vec::new()
            }
            KeyCode::Char(c) if ctrl => self.on_control(c, was_armed),
            KeyCode::Char(c) if !alt => {
                self.insert(c);
                Vec::new()
            }
            KeyCode::Enter if alt || shift => {
                self.insert('\n');
                Vec::new()
            }
            KeyCode::Enter => self.on_enter(),
            KeyCode::Esc => self.on_escape(esc_was_armed),
            KeyCode::Tab => {
                self.complete_popup();
                Vec::new()
            }
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.buffer.remove(self.cursor);
                    self.edited();
                }
                Vec::new()
            }
            KeyCode::Delete => {
                if self.cursor < self.buffer.len() {
                    self.buffer.remove(self.cursor);
                    self.edited();
                }
                Vec::new()
            }
            KeyCode::Left => {
                self.cursor = self.cursor.saturating_sub(1);
                Vec::new()
            }
            KeyCode::Right => {
                self.cursor = (self.cursor + 1).min(self.buffer.len());
                Vec::new()
            }
            KeyCode::Home => {
                self.cursor = 0;
                Vec::new()
            }
            KeyCode::End => {
                self.cursor = self.buffer.len();
                Vec::new()
            }
            KeyCode::Up => {
                self.on_up();
                Vec::new()
            }
            KeyCode::Down => {
                self.on_down();
                Vec::new()
            }
            KeyCode::PageUp => {
                self.scroll_up(self.page.saturating_sub(1).max(1));
                Vec::new()
            }
            KeyCode::PageDown => {
                self.scroll_down(self.page.saturating_sub(1).max(1));
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// Takes text pasted into the terminal: it goes into the input box as it
    /// is, with its line breaks.
    pub fn on_paste(&mut self, text: &str) {
        self.quit_armed = false;
        let text = clean(&text.replace('\r', ""));
        for c in text.chars() {
            self.buffer.insert(self.cursor, c);
            self.cursor += 1;
        }
        self.edited();
    }

    /// Takes a mouse event: only the wheel does anything.
    pub fn on_mouse(&mut self, mouse: MouseEvent) {
        match mouse.kind {
            MouseEventKind::ScrollUp => self.scroll_up(WHEEL_LINES),
            MouseEventKind::ScrollDown => self.scroll_down(WHEEL_LINES),
            _ => {}
        }
    }

    /// Scrolls towards older text.
    pub fn scroll_up(&mut self, lines: usize) {
        self.scroll = self.scroll.saturating_add(lines);
    }

    /// Scrolls towards the newest text.
    pub fn scroll_down(&mut self, lines: usize) {
        self.scroll = self.scroll.saturating_sub(lines);
    }

    fn on_control(&mut self, c: char, was_armed: bool) -> Vec<Effect> {
        match c.to_ascii_lowercase() {
            'c' => {
                if self.busy {
                    return vec![Effect::Stop];
                }
                if !self.buffer.is_empty() {
                    self.set_input("");
                    return Vec::new();
                }
                if was_armed {
                    return vec![Effect::Quit];
                }
                self.quit_armed = true;
                self.hint = Some("press Ctrl-C again to quit".to_string());
                Vec::new()
            }
            'a' => {
                self.cursor = 0;
                Vec::new()
            }
            'e' => {
                self.cursor = self.buffer.len();
                Vec::new()
            }
            'u' => {
                self.buffer.drain(..self.cursor);
                self.cursor = 0;
                self.edited();
                Vec::new()
            }
            'w' => {
                let mut start = self.cursor;
                while start > 0
                    && self
                        .buffer
                        .get(start - 1)
                        .is_some_and(|c| c.is_whitespace())
                {
                    start -= 1;
                }
                while start > 0
                    && self
                        .buffer
                        .get(start - 1)
                        .is_some_and(|c| !c.is_whitespace())
                {
                    start -= 1;
                }
                self.buffer.drain(start..self.cursor);
                self.cursor = start;
                self.edited();
                Vec::new()
            }
            'j' => {
                self.insert('\n');
                Vec::new()
            }
            'l' => vec![Effect::Redraw],
            'd' => vec![Effect::Quit],
            'p' => {
                self.palette = Some(Palette::default());
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn on_escape(&mut self, was_armed: bool) -> Vec<Effect> {
        if self.busy {
            if was_armed {
                return vec![Effect::Stop];
            }
            self.esc_armed_at = Some(self.ticks);
            return Vec::new();
        }
        if !self.popup().is_empty() {
            self.popup_closed = true;
        } else if self.scroll > 0 {
            self.scroll = 0;
        }
        Vec::new()
    }

    fn on_palette_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let rows = self.palette_rows();
        let Some(palette) = self.palette.as_mut() else {
            return Vec::new();
        };
        let count = rows.len().max(1);
        match key.code {
            KeyCode::Esc => self.palette = None,
            KeyCode::Char('d') if ctrl => return vec![Effect::Quit],
            KeyCode::Char('c' | 'p') if ctrl => self.palette = None,
            KeyCode::Up => palette.row = (palette.row + count - 1) % count,
            KeyCode::Down => palette.row = (palette.row + 1) % count,
            KeyCode::Char('n') if ctrl => palette.row = (palette.row + 1) % count,
            KeyCode::Backspace => {
                palette.query.pop();
                palette.row = 0;
            }
            KeyCode::Char(c) if !ctrl => {
                palette.query.push(c);
                palette.row = 0;
            }
            KeyCode::Enter => {
                let row = rows
                    .get(palette.row.min(rows.len().saturating_sub(1)))
                    .cloned();
                self.palette = None;
                if let Some(row) = row.filter(|r| r.is_command) {
                    if row.takes_argument {
                        self.set_input(&format!("{} ", row.name));
                    } else {
                        self.set_input(row.name);
                        return self.on_enter();
                    }
                }
            }
            _ => {}
        }
        Vec::new()
    }

    fn on_up(&mut self) {
        let rows = self.popup().len();
        if rows > 0 {
            self.popup_row = (self.popup_row + rows - 1) % rows;
            return;
        }
        if self.history.is_empty() {
            return;
        }
        let at = match self.history_at {
            None => {
                self.draft = self.input();
                self.history.len() - 1
            }
            Some(at) => at.saturating_sub(1),
        };
        self.show_history(Some(at));
    }

    fn on_down(&mut self) {
        let rows = self.popup().len();
        if rows > 0 {
            self.popup_row = (self.popup_row + 1) % rows;
            return;
        }
        match self.history_at {
            None => {}
            Some(at) if at + 1 < self.history.len() => self.show_history(Some(at + 1)),
            Some(_) => self.show_history(None),
        }
    }

    fn show_history(&mut self, at: Option<usize>) {
        let text = match at {
            Some(at) => self.history.get(at).cloned().unwrap_or_default(),
            None => std::mem::take(&mut self.draft),
        };
        self.set_input(&text);
        self.history_at = at;
    }

    fn insert(&mut self, c: char) {
        for c in clean(c.encode_utf8(&mut [0; 4])).chars() {
            self.buffer.insert(self.cursor, c);
            self.cursor += 1;
        }
        self.edited();
    }

    /// The text changed: the popup opens again and the history walk ends.
    fn edited(&mut self) {
        self.popup_closed = false;
        self.popup_row = 0;
        self.history_at = None;
    }

    /// Writes the highlighted command into the input box.
    // Returns whether it did.
    fn complete_popup(&mut self) -> bool {
        let rows = self.popup();
        let Some(command) = rows.get(self.popup_row.min(rows.len().saturating_sub(1))) else {
            return false;
        };
        let text = if command.takes_argument {
            format!("{} ", command.name)
        } else {
            command.name.to_string()
        };
        self.set_input(&text);
        true
    }

    fn on_enter(&mut self) -> Vec<Effect> {
        // A half-typed command is completed first; one without an argument
        // then runs, as if its name had been typed in full.
        let rows = self.popup();
        if let Some(command) = rows.get(self.popup_row.min(rows.len().saturating_sub(1))) {
            if self.input() != command.name {
                self.complete_popup();
                if command.takes_argument {
                    return Vec::new();
                }
            }
        }
        let text = self.input().trim().to_string();
        if text.is_empty() {
            return Vec::new();
        }
        if let Some(command) = text.strip_prefix('/') {
            return self.run_command(&text, command);
        }
        if self.busy {
            self.hint = Some("wait for the reply, or press Esc twice to stop it".to_string());
            return Vec::new();
        }
        self.remember(&text);
        self.set_input("");
        self.entries.push(Entry::User(text.clone()));
        self.busy = true;
        self.scroll = 0;
        vec![Effect::Ask(text)]
    }

    fn remember(&mut self, text: &str) {
        if self.history.last().map(String::as_str) != Some(text) {
            self.history.push(text.to_string());
            if self.history.len() > HISTORY_LIMIT {
                self.history.remove(0);
            }
        }
        self.history_at = None;
        self.draft.clear();
    }

    fn run_command(&mut self, text: &str, command: &str) -> Vec<Effect> {
        let (name, argument) = match command.split_once(char::is_whitespace) {
            Some((name, rest)) => (name, rest.trim()),
            None => (command, ""),
        };
        let name = format!("/{}", name.to_lowercase());
        let name = if name == "/exit" {
            "/quit".to_string()
        } else {
            name
        };
        let changes_conversation = matches!(name.as_str(), "/clear" | "/system" | "/compare");
        if self.busy && changes_conversation {
            self.hint = Some("wait for the reply, or press Esc twice to stop it".to_string());
            return Vec::new();
        }
        if !COMMANDS.iter().any(|c| c.name == name) {
            self.remember(text);
            self.set_input("");
            self.entries.push(Entry::Error(format!(
                "unknown command {name}; /help lists the commands"
            )));
            return Vec::new();
        }
        self.remember(text);
        self.set_input("");
        self.scroll = 0;
        match name.as_str() {
            "/help" => {
                self.entries
                    .push(Entry::Notice(help_text(self.can_compare)));
                Vec::new()
            }
            "/clear" => {
                self.new_conversation();
                self.entries
                    .push(Entry::Notice("new conversation".to_string()));
                vec![Effect::Clear]
            }
            "/system" => {
                if argument.is_empty() {
                    let line = match &self.system {
                        Some(system) => format!("system message: {system}"),
                        None => "no system message; /system TEXT sets one".to_string(),
                    };
                    self.entries.push(Entry::Notice(line));
                    return Vec::new();
                }
                self.system = Some(argument.to_string());
                self.new_conversation();
                self.entries.push(Entry::Notice(format!(
                    "system message set, new conversation: {argument}"
                )));
                vec![Effect::System(Some(argument.to_string()))]
            }
            "/compare" => {
                if !self.can_compare {
                    self.entries.push(Entry::Error(
                        "/compare needs an adapter: start the chat with --lora".to_string(),
                    ));
                    return Vec::new();
                }
                // The model thread answers with `Event::Compare`, after it
                // has loaded the base model.
                self.busy = true;
                vec![Effect::Compare(!self.compare)]
            }
            "/stats" => {
                self.entries.push(Entry::Notice(self.stats_text()));
                Vec::new()
            }
            "/save" => {
                if argument.is_empty() {
                    self.entries
                        .push(Entry::Error("usage: /save FILE".to_string()));
                    return Vec::new();
                }
                vec![Effect::Save(PathBuf::from(argument))]
            }
            _ => vec![Effect::Quit],
        }
    }

    fn new_conversation(&mut self) {
        self.entries.clear();
        self.metas.clear();
        self.context_tokens = 0;
        self.last_tokens_per_second = None;
    }

    /// The lines `/stats` shows.
    pub fn stats_text(&self) -> String {
        let speed = |v: Option<f32>| v.map_or("none yet".to_string(), |v| format!("{v:.1} tok/s"));
        let context = match self.header.context_limit {
            Some(limit) => format!("{} of {limit} tokens", self.context_tokens),
            None => format!("{} tokens", self.context_tokens),
        };
        let messages = self
            .entries
            .iter()
            .filter(|e| matches!(e, Entry::User(_)))
            .count();
        format!(
            "messages        {messages}\nreplies         {}\ntokens made     {}\nlast speed      {}\naverage speed   {}\ncontext         {context}\ndevice          {}",
            self.replies,
            self.tokens_generated,
            speed(self.last_tokens_per_second),
            speed(self.average_tokens_per_second()),
            self.header.device,
        )
    }

    /// Takes a message of the model thread.
    pub fn on_event(&mut self, event: Event) {
        match event {
            Event::Begin(who) => self.entries.push(Entry::Reply {
                who,
                text: String::new(),
                state: ReplyState::Streaming,
            }),
            Event::Delta(who, delta) => {
                let delta = clean_keep_tabs(&delta);
                if let Some(text) = self.streaming_text(who) {
                    text.push_str(&delta);
                } else {
                    self.entries.push(Entry::Reply {
                        who,
                        text: delta,
                        state: ReplyState::Streaming,
                    });
                }
            }
            Event::Done(who, stats) => {
                let state = if stats.stopped {
                    ReplyState::Stopped
                } else {
                    ReplyState::Done
                };
                if let Some(at) = self.finish(who, state) {
                    self.metas.insert(at, stats);
                }
                self.replies += 1;
                self.tokens_generated += stats.new_tokens;
                self.decode_steps += stats.decode_steps;
                self.decode_seconds += stats.decode_seconds;
                self.last_tokens_per_second = stats.tokens_per_second;
                self.context_tokens = stats.context_tokens;
            }
            Event::Context(tokens) => self.context_tokens = tokens,
            Event::Notice(text) => self.entries.push(Entry::Notice(clean(&text))),
            Event::Error(text) => {
                // A reply that failed before its first token leaves no empty block.
                if matches!(
                    self.entries.last(),
                    Some(Entry::Reply { text, state: ReplyState::Streaming, .. }) if text.is_empty()
                ) {
                    self.entries.pop();
                }
                self.entries.push(Entry::Error(clean(&text)));
            }
            Event::TurnEnd => {
                self.busy = false;
                for who in [Who::Model, Who::Base, Who::Adapter] {
                    self.finish(who, ReplyState::Done);
                }
            }
            Event::Compare(on) => {
                self.busy = false;
                self.compare = on;
                self.new_conversation();
                let line = if on {
                    "compare is on: each message is answered by the base model and with the adapter, in a new conversation"
                } else {
                    "compare is off: new conversation"
                };
                self.entries.push(Entry::Notice(line.to_string()));
            }
        }
    }

    /// Marks the reply of `who` that is streaming as ended.
    fn finish(&mut self, who: Who, state: ReplyState) -> Option<usize> {
        let at = self.entries.iter().rposition(
            |e| matches!(e, Entry::Reply { who: w, state: ReplyState::Streaming, .. } if *w == who),
        )?;
        if let Some(Entry::Reply { state: s, .. }) = self.entries.get_mut(at) {
            *s = state;
        }
        Some(at)
    }

    fn streaming_text(&mut self, who: Who) -> Option<&mut String> {
        self.entries.iter_mut().rev().find_map(|e| match e {
            Entry::Reply {
                who: w,
                text,
                state: ReplyState::Streaming,
            } if *w == who => Some(text),
            _ => None,
        })
    }

    /// Tells the screen how `/save` went.
    pub fn on_saved(&mut self, result: Result<(PathBuf, usize), String>) {
        match result {
            Ok((path, messages)) => self.entries.push(Entry::Notice(clean(&format!(
                "saved {messages} messages to {}",
                path.display()
            )))),
            Err(e) => self
                .entries
                .push(Entry::Error(clean(&format!("cannot save: {e}")))),
        }
        self.scroll = 0;
    }
}

/// The text of `/help`.
pub fn help_text(can_compare: bool) -> String {
    let mut lines = vec!["commands".to_string()];
    for c in COMMANDS
        .iter()
        .filter(|c| can_compare || c.name != "/compare")
    {
        lines.push(format!("  {:<9} {}", c.name, c.help));
    }
    lines.extend(
        [
            "keys",
            "  enter       send            shift-enter new line (also alt-enter, ctrl-j)",
            "  esc esc     stop a reply    ctrl-c      stop, clear, then quit",
            "  ctrl-p      command list    ctrl-d      quit",
            "  up, down    earlier messages",
            "  pgup, pgdn  scroll (or the mouse wheel)",
        ]
        .map(String::from),
    );
    lines.join("\n")
}

/// The conversation as Markdown, for `/save`.
pub fn markdown(header: &Header, entries: &[Entry]) -> String {
    let mut out = String::from("# Ferrotensor chat\n\n");
    out.push_str(&format!("- model: {}\n", header.model));
    if let Some(adapter) = &header.adapter {
        out.push_str(&format!("- adapter: {adapter}\n"));
    }
    if !header.device.is_empty() {
        out.push_str(&format!("- device: {}\n", header.device));
    }
    for entry in entries {
        match entry {
            Entry::User(text) => out.push_str(&format!("\n## You\n\n{text}\n")),
            Entry::Reply { who, text, state } => {
                let name = match who {
                    Who::Model => "Ferrotensor",
                    Who::Base => "Base model",
                    Who::Adapter => "With the adapter",
                };
                let stopped = if *state == ReplyState::Stopped {
                    " (stopped)"
                } else {
                    ""
                };
                out.push_str(&format!("\n## {name}{stopped}\n\n{text}\n"));
            }
            Entry::Notice(_) | Entry::Error(_) => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> App {
        let header = Header {
            model: "SmolLM2-135M-Instruct".into(),
            parameters: Some(134_515_008),
            adapter: None,
            device: "NVIDIA A10G (Vulkan)".into(),
            context_limit: Some(8192),
        };
        App::new(header, false, None)
    }

    fn press(app: &mut App, code: KeyCode) -> Vec<Effect> {
        app.on_key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    fn ctrl(app: &mut App, c: char) -> Vec<Effect> {
        app.on_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL))
    }

    fn type_text(app: &mut App, text: &str) {
        for c in text.chars() {
            press(app, KeyCode::Char(c));
        }
    }

    fn stats(tokens: usize) -> ReplyStats {
        ReplyStats {
            new_tokens: tokens,
            tokens_per_second: Some(40.0),
            decode_steps: tokens - 1,
            decode_seconds: (tokens - 1) as f32 / 40.0,
            seconds: tokens as f32 / 40.0,
            context_tokens: 100 + tokens,
            stopped: false,
        }
    }

    #[test]
    fn typing_and_editing_change_the_input_and_the_cursor() {
        let mut app = app();
        type_text(&mut app, "helo");
        press(&mut app, KeyCode::Left);
        press(&mut app, KeyCode::Char('l'));
        assert_eq!(app.input(), "hello");
        assert_eq!(app.cursor(), 4);
        press(&mut app, KeyCode::Backspace);
        assert_eq!(app.input(), "helo");
        press(&mut app, KeyCode::Home);
        press(&mut app, KeyCode::Delete);
        assert_eq!(app.input(), "elo");
        assert_eq!(app.cursor(), 0);
        press(&mut app, KeyCode::End);
        ctrl(&mut app, 'w');
        assert_eq!(app.input(), "");
    }

    #[test]
    fn ctrl_w_removes_one_word_and_ctrl_u_the_text_before_the_cursor() {
        let mut app = app();
        type_text(&mut app, "say hi there");
        ctrl(&mut app, 'w');
        assert_eq!(app.input(), "say hi ");
        ctrl(&mut app, 'u');
        assert_eq!(app.input(), "");
        assert_eq!(app.cursor(), 0);
    }

    #[test]
    fn enter_sends_the_message_and_marks_the_screen_busy() {
        let mut app = app();
        type_text(&mut app, "hi");
        let effects = press(&mut app, KeyCode::Enter);
        assert_eq!(effects, vec![Effect::Ask("hi".to_string())]);
        assert_eq!(app.entries, vec![Entry::User("hi".to_string())]);
        assert_eq!(app.input(), "");
        assert!(app.busy);
    }

    #[test]
    fn enter_on_an_empty_input_does_nothing() {
        let mut app = app();
        type_text(&mut app, "   ");
        assert_eq!(press(&mut app, KeyCode::Enter), Vec::new());
        assert!(app.entries.is_empty());
        assert!(!app.busy);
    }

    #[test]
    fn enter_while_a_reply_streams_keeps_the_text_and_says_why() {
        let mut app = app();
        type_text(&mut app, "one");
        press(&mut app, KeyCode::Enter);
        type_text(&mut app, "two");
        assert_eq!(press(&mut app, KeyCode::Enter), Vec::new());
        assert_eq!(app.input(), "two");
        assert_eq!(app.entries.len(), 1);
        assert_eq!(
            app.hint.as_deref(),
            Some("wait for the reply, or press Esc twice to stop it")
        );
    }

    #[test]
    fn alt_enter_and_ctrl_j_add_a_line_break() {
        let mut app = app();
        type_text(&mut app, "a");
        app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT));
        type_text(&mut app, "b");
        ctrl(&mut app, 'j');
        type_text(&mut app, "c");
        assert_eq!(app.input(), "a\nb\nc");
        assert!(app.entries.is_empty());
    }

    #[test]
    fn a_paste_keeps_its_line_breaks_and_does_not_send() {
        let mut app = app();
        app.on_paste("first\r\nsecond");
        assert_eq!(app.input(), "first\nsecond");
        assert!(app.entries.is_empty());
    }

    #[test]
    fn ctrl_c_stops_a_streaming_reply_at_once() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        assert_eq!(ctrl(&mut app, 'c'), vec![Effect::Stop]);
        assert!(!app.quit_armed());
    }

    #[test]
    fn a_first_esc_arms_and_a_second_esc_stops_the_reply() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        assert!(!app.esc_armed());
        assert_eq!(press(&mut app, KeyCode::Esc), Vec::new());
        assert!(app.esc_armed());
        assert_eq!(press(&mut app, KeyCode::Esc), vec![Effect::Stop]);
    }

    #[test]
    fn another_key_or_five_seconds_disarm_the_first_esc() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        press(&mut app, KeyCode::Esc);
        press(&mut app, KeyCode::Char('x'));
        assert!(!app.esc_armed());
        assert_eq!(press(&mut app, KeyCode::Esc), Vec::new());
        app.ticks += 51;
        assert!(!app.esc_armed());
        assert_eq!(press(&mut app, KeyCode::Esc), Vec::new());
        assert!(app.esc_armed());
    }

    #[test]
    fn ctrl_d_quits() {
        let mut app = app();
        assert_eq!(ctrl(&mut app, 'd'), vec![Effect::Quit]);
    }

    #[test]
    fn ctrl_p_opens_the_palette_and_typing_filters_it() {
        let mut app = app();
        assert_eq!(ctrl(&mut app, 'p'), Vec::new());
        assert!(app.palette.is_some());
        let names: Vec<&str> = app.palette_rows().iter().map(|r| r.name).collect();
        assert_eq!(
            names,
            vec!["/help", "/clear", "/system", "/stats", "/save", "/quit", "Newline"]
        );
        type_text(&mut app, "sav");
        let names: Vec<&str> = app.palette_rows().iter().map(|r| r.name).collect();
        assert_eq!(names, vec!["/save"]);
        // Keys go to the palette, not to the input box.
        assert_eq!(app.input(), "");
        press(&mut app, KeyCode::Esc);
        assert!(app.palette.is_none());
    }

    #[test]
    fn the_palette_runs_a_command_or_fills_in_one_that_needs_text() {
        let mut app = app();
        ctrl(&mut app, 'p');
        type_text(&mut app, "stats");
        press(&mut app, KeyCode::Enter);
        assert!(app.palette.is_none());
        assert!(matches!(app.entries.last(), Some(Entry::Notice(t)) if t.starts_with("messages")));
        ctrl(&mut app, 'p');
        type_text(&mut app, "system");
        assert_eq!(press(&mut app, KeyCode::Enter), Vec::new());
        assert_eq!(app.input(), "/system ");
        ctrl(&mut app, 'p');
        type_text(&mut app, "quit");
        app.on_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(app.palette.is_none());
        ctrl(&mut app, 'p');
        type_text(&mut app, "quit");
        assert_eq!(press(&mut app, KeyCode::Enter), vec![Effect::Quit]);
    }

    #[test]
    fn the_palette_keeps_compare_for_an_adapter_and_moves_with_the_arrows() {
        let mut app = App::new(Header::default(), true, None);
        ctrl(&mut app, 'p');
        assert!(app.palette_rows().iter().any(|r| r.name == "/compare"));
        press(&mut app, KeyCode::Up);
        let last = app.palette_rows().len() - 1;
        assert_eq!(app.palette.as_ref().map(|p| p.row), Some(last));
        press(&mut app, KeyCode::Down);
        assert_eq!(app.palette.as_ref().map(|p| p.row), Some(0));
    }

    #[test]
    fn a_finished_reply_keeps_its_stats_for_the_meta_line() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "Hello".into()));
        app.on_event(Event::Done(Who::Model, stats(5)));
        assert_eq!(app.metas.get(&1).map(|m| m.new_tokens), Some(5));
        app.on_event(Event::TurnEnd);
        type_text(&mut app, "/clear");
        press(&mut app, KeyCode::Enter);
        assert!(app.metas.is_empty());
    }

    #[test]
    fn a_character_typed_with_altgr_lands_in_the_input() {
        let mut app = app();
        let altgr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        for c in ['@', '{', '\u{20ac}'] {
            app.on_key_on(KeyEvent::new(KeyCode::Char(c), altgr), true);
        }
        assert_eq!(app.input(), "@{\u{20ac}");
    }

    #[test]
    fn control_with_alt_is_text_on_windows_only() {
        let both = KeyModifiers::CONTROL | KeyModifiers::ALT;
        let mut win = app();
        win.on_key_on(KeyEvent::new(KeyCode::Char('@'), both), true);
        assert_eq!(win.input(), "@", "AltGr types its character on Windows");
        let mut other = app();
        other.on_key_on(KeyEvent::new(KeyCode::Char('@'), both), false);
        assert_eq!(other.input(), "", "elsewhere Control with Alt is no text");
        // Ctrl+Alt+C acts as Ctrl+C did at c21a9a0.
        let mut typed = app();
        type_text(&mut typed, "hi");
        typed.on_key_on(KeyEvent::new(KeyCode::Char('c'), both), false);
        assert!(!typed.input().contains('c'), "Ctrl+Alt+C types no c");
        let mut plain = app();
        type_text(&mut plain, "hi");
        let ctrl = KeyModifiers::CONTROL;
        let expected = plain.on_key_on(KeyEvent::new(KeyCode::Char('c'), ctrl), false);
        let mut chord = app();
        type_text(&mut chord, "hi");
        let got = chord.on_key_on(KeyEvent::new(KeyCode::Char('c'), both), false);
        assert_eq!(got, expected, "the effects of Ctrl+C");
        assert_eq!(chord.input(), plain.input());
    }

    #[test]
    fn control_alone_keeps_its_shortcuts() {
        let mut app = app();
        app.on_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL));
        assert!(app.palette.is_some(), "Ctrl-P opens the command list");
        app.on_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(app.palette.is_none());
        app.on_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE));
        app.on_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        assert_eq!(app.input(), "", "Ctrl-U still clears to the start");
    }

    #[test]
    fn a_key_release_changes_nothing() {
        let mut app = app();
        let mut release = KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE);
        release.kind = KeyEventKind::Release;
        assert!(app.on_key(release).is_empty());
        assert_eq!(app.input(), "");
        let mut enter = KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE);
        app.on_key(KeyEvent::new(KeyCode::Char('h'), KeyModifiers::NONE));
        enter.kind = KeyEventKind::Release;
        assert!(
            app.on_key(enter).is_empty(),
            "a released Enter sends nothing"
        );
        assert_eq!(app.input(), "h");
    }

    #[test]
    fn clean_replaces_controls_and_bidi_overrides_and_spreads_tabs() {
        assert_eq!(clean("a\x1b[2Jb"), "a\u{fffd}[2Jb");
        assert_eq!(clean("\x1b]52;c;QUJD\x07"), "\u{fffd}]52;c;QUJD\u{fffd}");
        assert_eq!(clean("a\u{9b}b\x7fc\u{85}"), "a\u{fffd}b\u{fffd}c\u{fffd}");
        assert_eq!(
            clean("a\u{202a}b\u{202e}c\u{2066}d\u{2069}e"),
            "a\u{fffd}b\u{fffd}c\u{fffd}d\u{fffd}e"
        );
        assert_eq!(clean("a\tb\nc"), "a    b\nc");
        assert_eq!(clean("a\rb"), "a\u{fffd}b");
        let plain = "Привет 你好 مرحبا नमस्ते 😀 ñ \u{200d}\u{200b}\u{2028}";
        assert_eq!(clean(plain), plain);
    }

    #[test]
    fn a_paste_with_controls_enters_the_input_clean_and_still_drops_carriage_returns() {
        let mut app = app();
        app.on_paste("a\x1b[2Jb\r\nc\u{9b}");
        assert_eq!(app.input(), "a\u{fffd}[2Jb\nc\u{fffd}");
    }

    #[test]
    fn ctrl_c_twice_on_an_empty_input_quits() {
        let mut app = app();
        assert_eq!(ctrl(&mut app, 'c'), Vec::new());
        assert!(app.quit_armed());
        assert_eq!(app.hint.as_deref(), Some("press Ctrl-C again to quit"));
        assert_eq!(ctrl(&mut app, 'c'), vec![Effect::Quit]);
    }

    #[test]
    fn ctrl_c_on_a_typed_input_clears_it_and_any_other_key_disarms_the_quit() {
        let mut app = app();
        type_text(&mut app, "draft");
        assert_eq!(ctrl(&mut app, 'c'), Vec::new());
        assert_eq!(app.input(), "");
        assert!(!app.quit_armed());
        ctrl(&mut app, 'c');
        assert!(app.quit_armed());
        press(&mut app, KeyCode::Char('x'));
        assert!(!app.quit_armed());
        press(&mut app, KeyCode::Backspace);
        assert_eq!(ctrl(&mut app, 'c'), Vec::new());
        assert!(app.quit_armed());
    }

    #[test]
    fn a_reply_that_streams_in_pieces_ends_with_its_stats() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "Hel".into()));
        app.on_event(Event::Delta(Who::Model, "lo!".into()));
        assert_eq!(
            app.entries[1],
            Entry::Reply {
                who: Who::Model,
                text: "Hello!".into(),
                state: ReplyState::Streaming
            }
        );
        app.on_event(Event::Done(Who::Model, stats(21)));
        app.on_event(Event::TurnEnd);
        assert_eq!(
            app.entries[1],
            Entry::Reply {
                who: Who::Model,
                text: "Hello!".into(),
                state: ReplyState::Done
            }
        );
        assert!(!app.busy);
        assert_eq!(app.last_tokens_per_second, Some(40.0));
        assert_eq!(app.context_tokens, 121);
        assert_eq!(app.replies, 1);
        assert_eq!(app.tokens_generated, 21);
        assert_eq!(app.average_tokens_per_second(), Some(40.0));
    }

    #[test]
    fn the_history_walks_back_and_forward_and_returns_the_draft() {
        let mut app = app();
        for text in ["one", "two"] {
            type_text(&mut app, text);
            press(&mut app, KeyCode::Enter);
            app.on_event(Event::TurnEnd);
        }
        type_text(&mut app, "dra");
        press(&mut app, KeyCode::Up);
        assert_eq!(app.input(), "two");
        press(&mut app, KeyCode::Up);
        assert_eq!(app.input(), "one");
        press(&mut app, KeyCode::Up);
        assert_eq!(app.input(), "one");
        press(&mut app, KeyCode::Down);
        assert_eq!(app.input(), "two");
        press(&mut app, KeyCode::Down);
        assert_eq!(app.input(), "dra");
        press(&mut app, KeyCode::Down);
        assert_eq!(app.input(), "dra");
    }

    #[test]
    fn page_keys_and_the_wheel_scroll_and_a_new_message_returns_to_the_end() {
        let mut app = app();
        app.page = 11;
        press(&mut app, KeyCode::PageUp);
        assert_eq!(app.scroll, 10);
        press(&mut app, KeyCode::PageUp);
        assert_eq!(app.scroll, 20);
        press(&mut app, KeyCode::PageDown);
        assert_eq!(app.scroll, 10);
        let wheel = |kind| MouseEvent {
            kind,
            column: 5,
            row: 5,
            modifiers: KeyModifiers::NONE,
        };
        app.on_mouse(wheel(MouseEventKind::ScrollUp));
        assert_eq!(app.scroll, 13);
        app.on_mouse(wheel(MouseEventKind::ScrollDown));
        app.on_mouse(wheel(MouseEventKind::ScrollDown));
        assert_eq!(app.scroll, 7);
        press(&mut app, KeyCode::PageDown);
        press(&mut app, KeyCode::PageDown);
        assert_eq!(app.scroll, 0);
        app.scroll = 9;
        press(&mut app, KeyCode::Esc);
        assert_eq!(app.scroll, 0);
        app.scroll = 9;
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        assert_eq!(app.scroll, 0);
    }

    #[test]
    fn a_slash_opens_the_popup_and_tab_completes_the_first_match() {
        let mut app = app();
        type_text(&mut app, "/");
        let names: Vec<_> = app.popup().iter().map(|c| c.name).collect();
        assert_eq!(
            names,
            ["/help", "/clear", "/system", "/stats", "/save", "/quit"]
        );
        type_text(&mut app, "s");
        let names: Vec<_> = app.popup().iter().map(|c| c.name).collect();
        assert_eq!(names, ["/system", "/stats", "/save"]);
        press(&mut app, KeyCode::Down);
        press(&mut app, KeyCode::Tab);
        assert_eq!(app.input(), "/stats");
        type_text(&mut app, " x");
        assert!(app.popup().is_empty());
    }

    #[test]
    fn esc_closes_the_popup_until_the_text_changes() {
        let mut app = app();
        type_text(&mut app, "/c");
        assert_eq!(app.popup().len(), 1);
        press(&mut app, KeyCode::Esc);
        assert!(app.popup().is_empty());
        press(&mut app, KeyCode::Char('l'));
        assert_eq!(app.popup().len(), 1);
    }

    #[test]
    fn enter_on_a_half_typed_command_runs_the_highlighted_one() {
        let mut app = app();
        type_text(&mut app, "/cl");
        let effects = press(&mut app, KeyCode::Enter);
        assert_eq!(effects, vec![Effect::Clear]);
        assert_eq!(app.input(), "");
        let mut app = self::app();
        type_text(&mut app, "/sys");
        assert_eq!(press(&mut app, KeyCode::Enter), Vec::new());
        assert_eq!(app.input(), "/system ");
    }

    #[test]
    fn clear_starts_over_and_asks_the_model_thread_to_drop_its_cache() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        app.on_event(Event::Done(Who::Model, stats(5)));
        app.on_event(Event::TurnEnd);
        type_text(&mut app, "/clear");
        assert_eq!(press(&mut app, KeyCode::Enter), vec![Effect::Clear]);
        assert_eq!(app.entries, vec![Entry::Notice("new conversation".into())]);
        assert_eq!(app.context_tokens, 0);
    }

    #[test]
    fn system_sets_the_message_and_starts_over() {
        let mut app = app();
        type_text(&mut app, "/system Answer in one line.");
        let effects = press(&mut app, KeyCode::Enter);
        assert_eq!(
            effects,
            vec![Effect::System(Some("Answer in one line.".into()))]
        );
        assert_eq!(app.system.as_deref(), Some("Answer in one line."));
        type_text(&mut app, "/system");
        assert_eq!(press(&mut app, KeyCode::Enter), Vec::new());
        assert_eq!(
            app.entries.last(),
            Some(&Entry::Notice("system message: Answer in one line.".into()))
        );
    }

    #[test]
    fn compare_needs_an_adapter() {
        let mut app = app();
        type_text(&mut app, "/compare");
        assert_eq!(press(&mut app, KeyCode::Enter), Vec::new());
        assert_eq!(
            app.entries.last(),
            Some(&Entry::Error(
                "/compare needs an adapter: start the chat with --lora".into()
            ))
        );
        assert!(app.popup().is_empty());
        type_text(&mut app, "/c");
        let names: Vec<_> = app.popup().iter().map(|c| c.name).collect();
        assert_eq!(names, ["/clear"]);
    }

    #[test]
    fn compare_with_an_adapter_waits_for_the_model_thread() {
        let mut app = app();
        app.can_compare = true;
        type_text(&mut app, "/compare");
        assert_eq!(press(&mut app, KeyCode::Enter), vec![Effect::Compare(true)]);
        assert!(app.busy);
        assert!(!app.compare);
        app.on_event(Event::Compare(true));
        assert!(app.compare);
        assert!(!app.busy);
        type_text(&mut app, "/compare");
        assert_eq!(
            press(&mut app, KeyCode::Enter),
            vec![Effect::Compare(false)]
        );
    }

    #[test]
    fn two_replies_in_compare_stream_into_their_own_blocks() {
        let mut app = app();
        app.can_compare = true;
        app.on_event(Event::Compare(true));
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        app.on_event(Event::Begin(Who::Base));
        app.on_event(Event::Delta(Who::Base, "Hello.".into()));
        app.on_event(Event::Done(Who::Base, stats(4)));
        app.on_event(Event::Begin(Who::Adapter));
        app.on_event(Event::Delta(Who::Adapter, "Yo!".into()));
        let tail = &app.entries[app.entries.len() - 2..];
        assert_eq!(
            tail[0],
            Entry::Reply {
                who: Who::Base,
                text: "Hello.".into(),
                state: ReplyState::Done
            }
        );
        assert_eq!(
            tail[1],
            Entry::Reply {
                who: Who::Adapter,
                text: "Yo!".into(),
                state: ReplyState::Streaming
            }
        );
    }

    #[test]
    fn a_failed_turn_adds_one_red_line_and_frees_the_input() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Error("the message does not fit".into()));
        app.on_event(Event::TurnEnd);
        assert_eq!(
            app.entries,
            vec![
                Entry::User("hi".into()),
                Entry::Error("the message does not fit".into())
            ]
        );
        assert!(!app.busy);
    }

    #[test]
    fn a_stopped_reply_keeps_its_text() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "Hel".into()));
        let stopped = ReplyStats {
            stopped: true,
            ..stats(2)
        };
        app.on_event(Event::Done(Who::Model, stopped));
        app.on_event(Event::TurnEnd);
        assert_eq!(
            app.entries[1],
            Entry::Reply {
                who: Who::Model,
                text: "Hel".into(),
                state: ReplyState::Stopped
            }
        );
    }

    #[test]
    fn unknown_commands_and_a_missing_save_name_are_red_lines() {
        let mut app = app();
        type_text(&mut app, "/dance");
        press(&mut app, KeyCode::Enter);
        assert_eq!(
            app.entries.last(),
            Some(&Entry::Error(
                "unknown command /dance; /help lists the commands".into()
            ))
        );
        type_text(&mut app, "/save");
        press(&mut app, KeyCode::Enter);
        assert_eq!(
            app.entries.last(),
            Some(&Entry::Error("usage: /save FILE".into()))
        );
        type_text(&mut app, "/save talk.md");
        assert_eq!(
            press(&mut app, KeyCode::Enter),
            vec![Effect::Save(PathBuf::from("talk.md"))]
        );
    }

    #[test]
    fn quit_and_exit_leave_and_ctrl_l_redraws() {
        for name in ["/quit", "/exit"] {
            let mut app = app();
            type_text(&mut app, name);
            assert_eq!(press(&mut app, KeyCode::Enter), vec![Effect::Quit]);
        }
        let mut app = app();
        assert_eq!(ctrl(&mut app, 'l'), vec![Effect::Redraw]);
    }

    #[test]
    fn commands_that_change_the_conversation_wait_for_a_streaming_reply() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        type_text(&mut app, "/clear");
        assert_eq!(press(&mut app, KeyCode::Enter), Vec::new());
        assert_eq!(app.entries.len(), 1);
        assert_eq!(app.input(), "/clear");
        app.set_input("/stats");
        assert_eq!(press(&mut app, KeyCode::Enter), Vec::new());
        assert!(matches!(app.entries.last(), Some(Entry::Notice(_))));
    }

    #[test]
    fn stats_list_the_counts_and_the_context() {
        let mut app = app();
        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        app.on_event(Event::Done(Who::Model, stats(21)));
        app.on_event(Event::TurnEnd);
        assert_eq!(
            app.stats_text(),
            "messages        1\nreplies         1\ntokens made     21\nlast speed      40.0 tok/s\naverage speed   40.0 tok/s\ncontext         121 of 8192 tokens\ndevice          NVIDIA A10G (Vulkan)"
        );
    }

    #[test]
    fn the_markdown_of_a_conversation_names_each_voice() {
        let header = Header {
            model: "SmolLM2-135M-Instruct".into(),
            adapter: Some("pirate".into()),
            device: "NVIDIA A10G (Vulkan)".into(),
            ..Header::default()
        };
        let entries = vec![
            Entry::User("hi".into()),
            Entry::Reply {
                who: Who::Base,
                text: "Hello.".into(),
                state: ReplyState::Done,
            },
            Entry::Reply {
                who: Who::Adapter,
                text: "Ahoy".into(),
                state: ReplyState::Stopped,
            },
            Entry::Error("ignored".into()),
        ];
        assert_eq!(
            markdown(&header, &entries),
            "# Ferrotensor chat\n\n- model: SmolLM2-135M-Instruct\n- adapter: pirate\n- device: NVIDIA A10G (Vulkan)\n\n## You\n\nhi\n\n## Base model\n\nHello.\n\n## With the adapter (stopped)\n\nAhoy\n"
        );
    }

    #[test]
    fn markdown_preserves_tabs_in_replies_while_scrubbing_controls() {
        let mut app = app();
        app.on_event(Event::Begin(Who::Model));
        app.on_event(Event::Delta(Who::Model, "col1\tcol2\x1b[31m\n".to_string()));
        app.on_event(Event::TurnEnd);
        let md = markdown(&app.header, &app.entries);
        assert!(md.contains("col1\tcol2\u{fffd}[31m"), "{md:?}");
    }

    #[test]
    fn a_rolled_back_compare_turn_restores_context_tokens_and_shows_notice() {
        let mut app = app();
        app.can_compare = true;
        app.on_event(Event::Compare(true));

        type_text(&mut app, "hi");
        press(&mut app, KeyCode::Enter);
        app.on_event(Event::Begin(Who::Base));
        app.on_event(Event::Delta(Who::Base, "Hello.".into()));
        app.on_event(Event::Done(Who::Base, stats(4)));
        app.on_event(Event::Begin(Who::Adapter));
        app.on_event(Event::Delta(Who::Adapter, "Yo!".into()));
        app.on_event(Event::Done(Who::Adapter, stats(6)));
        app.on_event(Event::TurnEnd);
        assert_eq!(app.context_tokens, 106);

        type_text(&mut app, "again");
        press(&mut app, KeyCode::Enter);
        app.on_event(Event::Begin(Who::Base));
        app.on_event(Event::Delta(Who::Base, "Part".into()));
        let stopped = ReplyStats {
            stopped: true,
            ..stats(50)
        };
        app.on_event(Event::Done(Who::Base, stopped));
        assert_eq!(app.context_tokens, 150);

        let note = "turn left out of the conversation to keep both models on the same messages";
        app.on_event(Event::Context(106));
        app.on_event(Event::Notice(note.into()));
        app.on_event(Event::TurnEnd);

        assert!(!app.busy);
        assert_eq!(app.context_tokens, 106);
        assert!(app.stats_text().contains("106 of 8192 tokens"));
        assert_eq!(app.entries.last(), Some(&Entry::Notice(note.into())));
    }
}
