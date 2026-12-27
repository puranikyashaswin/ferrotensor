//! The full-screen chat of `ferrotensor chat`, opened when stdin and stdout
//! are terminals.
//!
//! Two threads share the work. The thread that owns the model (the one that
//! runs `chat`) waits for jobs and streams replies as events: see
//! [`session`]. A second thread owns the terminal: it reads keys and the
//! mouse, keeps the [`state::App`] and draws it with ratatui. A reply is
//! stopped between two tokens through a flag that both share.

mod clean;
mod session;
mod state;
mod theme;
mod view;

use crate::chat::ChatArgs;
use crate::plan::ModelShape;
use crate::{Loaded, Result};
use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    Event as TermEvent, KeyboardEnhancementFlags, PopKeyboardEnhancementFlags,
    PushKeyboardEnhancementFlags,
};
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, supports_keyboard_enhancement, EnterAlternateScreen,
    LeaveAlternateScreen,
};
use crossterm::{cursor, execute};
use ferrotensor_graph::lfm::Lfm2Model;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use session::{Job, Lane};
use state::{markdown, App, Effect, Entry, Event, Header};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant};
use theme::Theme;

/// The longest the screen waits for a key before it looks for model events.
const FRAME: Duration = Duration::from_millis(33);

/// Time between two steps of the spinner.
const SPINNER_STEP: Duration = Duration::from_millis(100);

/// Whether the terminal is in the screen's mode (raw, alternate screen).
static SCREEN_OPEN: AtomicBool = AtomicBool::new(false);

/// Whether `Screen::open` pushed the keyboard flags that `restore` must pop.
static KEYS_ENHANCED: AtomicBool = AtomicBool::new(false);

/// Whether `Screen::open` turned bracketed paste on, which `restore` must then turn off.
// A terminal that refuses it (the legacy Windows console) leaves it false.
static PASTE_ON: AtomicBool = AtomicBool::new(false);

/// Opens the screen and runs the chat until the user leaves it.
///
/// # Errors
/// When the terminal cannot be set up or drawn to, or the screen thread
/// stops.
pub(crate) async fn run(args: &ChatArgs, base: Loaded, model: Lfm2Model) -> Result<()> {
    let header = header_of(args, &base);
    let app = App::new(header, args.lora.is_some(), args.system.clone());
    let primary = Lane::new(base, model, args.sampling.sampler()?);
    let (job_tx, job_rx) = mpsc::channel();
    let (event_tx, event_rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let screen = {
        let cancel = Arc::clone(&cancel);
        let theme = Theme::detect();
        std::thread::Builder::new()
            .name("chat-screen".to_string())
            .spawn(move || run_screen(app, &theme, &job_tx, &event_rx, &cancel))?
    };
    session::serve(job_rx, event_tx, cancel, args, primary).await;
    match screen.join() {
        Ok(result) => Ok(result?),
        Err(_) => Err("the chat screen stopped unexpectedly".into()),
    }
}

/// What the header shows for this model.
fn header_of(args: &ChatArgs, base: &Loaded) -> Header {
    let shape = ModelShape::from_config(String::new(), &base.config);
    Header {
        model: path_tail(&args.model.model, 1),
        parameters: Some(shape.parameters()),
        adapter: args.lora.as_deref().map(|p| path_tail(p, 2)),
        device: base.ctx.adapter_info(),
        context_limit: base.config.max_position_embeddings,
    }
}

/// The last `parts` components of `path`, joined with a slash.
fn path_tail(path: &Path, parts: usize) -> String {
    let names: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(name) => Some(name.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    let from = names.len().saturating_sub(parts);
    let tail = names[from..].join("/");
    if tail.is_empty() {
        path.display().to_string()
    } else {
        tail
    }
}

type Term = Terminal<CrosstermBackend<io::Stdout>>;

/// The terminal in the screen's mode.
// Dropping it restores the terminal.
struct Screen {
    terminal: Term,
}

impl Screen {
    fn open() -> io::Result<Self> {
        install_panic_hook();
        enable_raw_mode()?;
        let mut out = io::stdout();
        SCREEN_OPEN.store(true, Ordering::SeqCst);
        let entered = enter_modes(|mode| match mode {
            Mode::AlternateScreen => execute!(out, EnterAlternateScreen),
            Mode::Mouse => execute!(out, EnableMouseCapture),
            Mode::Paste => execute!(out, EnableBracketedPaste),
        });
        match entered {
            Ok(paste) => PASTE_ON.store(paste, Ordering::SeqCst),
            Err(e) => {
                restore()?;
                return Err(e);
            }
        }
        // Terminals that report keys in full tell Shift+Enter from Enter. The
        // others still have Ctrl-J and Alt+Enter, so a failure here is no error.
        if matches!(supports_keyboard_enhancement(), Ok(true)) {
            let pushed = execute!(
                out,
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            );
            KEYS_ENHANCED.store(matches!(pushed, Ok(())), Ordering::SeqCst);
        }
        match Terminal::new(CrosstermBackend::new(out)) {
            Ok(terminal) => Ok(Self { terminal }),
            Err(e) => {
                restore()?;
                Err(e)
            }
        }
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        if let Err(e) = restore() {
            log::warn!("cannot restore the terminal: {e}");
        }
    }
}

/// Puts the terminal back: raw mode off, alternate screen left, mouse and paste modes off, cursor
/// shown.
// It does nothing when that is already done.
fn restore() -> io::Result<()> {
    if !SCREEN_OPEN.swap(false, Ordering::SeqCst) {
        return Ok(());
    }
    let keys = KEYS_ENHANCED.swap(false, Ordering::SeqCst);
    let paste = PASTE_ON.swap(false, Ordering::SeqCst);
    restore_steps(keys, paste, |step| match step {
        Step::PopKeys => execute!(io::stdout(), PopKeyboardEnhancementFlags),
        Step::RawOff => disable_raw_mode(),
        Step::PasteOff => execute!(io::stdout(), DisableBracketedPaste),
        Step::MouseOff => execute!(io::stdout(), DisableMouseCapture),
        Step::LeaveScreen => execute!(io::stdout(), LeaveAlternateScreen),
        Step::ShowCursor => execute!(io::stdout(), cursor::Show),
    })
}

/// One step of putting the terminal back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    PopKeys,
    RawOff,
    PasteOff,
    MouseOff,
    LeaveScreen,
    ShowCursor,
}

/// Runs the steps of `restore` through `run`: the keyboard flags only when `keys` is set and the
/// paste mode only when `paste` is set.
///
/// # Errors
/// The error of the first step that failed.
// Every step runs even when an earlier one failed, so a terminal that refuses one step is still
// left out of raw mode and the alternate screen.
fn restore_steps(
    keys: bool,
    paste: bool,
    mut run: impl FnMut(Step) -> io::Result<()>,
) -> io::Result<()> {
    let mut first = Ok(());
    let mut note = |result: io::Result<()>| {
        if first.is_ok() {
            first = result;
        }
    };
    if keys {
        note(run(Step::PopKeys));
    }
    note(run(Step::RawOff));
    if paste {
        note(run(Step::PasteOff));
    }
    note(run(Step::MouseOff));
    note(run(Step::LeaveScreen));
    note(run(Step::ShowCursor));
    first
}

/// A terminal mode the screen turns on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    AlternateScreen,
    Mouse,
    Paste,
}

/// Turns the modes of the screen on through `turn_on`.
///
/// # Errors
/// The error of the alternate screen or the mouse mode.
// The alternate screen and the mouse are needed, so their failure is an error. Bracketed paste is
// not: a legacy Windows console refuses it, and the screen then opens with paste unbracketed.
// Returns whether paste was turned on.
fn enter_modes(mut turn_on: impl FnMut(Mode) -> io::Result<()>) -> io::Result<bool> {
    turn_on(Mode::AlternateScreen)?;
    turn_on(Mode::Mouse)?;
    Ok(turn_on(Mode::Paste).is_ok())
}

/// Makes a panic on any thread restore the terminal before its message is
/// printed, so the message is not lost with the alternate screen.
fn install_panic_hook() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if let Err(e) = restore() {
                log::warn!("cannot restore the terminal: {e}");
            }
            previous(info);
        }));
    });
}

/// The screen thread: set the terminal up, run the loop, restore.
fn run_screen(
    mut app: App,
    theme: &Theme,
    jobs: &Sender<Job>,
    events: &Receiver<Event>,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let mut screen = Screen::open()?;
    let result = event_loop(&mut screen.terminal, &mut app, theme, jobs, events, cancel);
    // A reply that still runs ends at its next token.
    cancel.store(true, Ordering::Relaxed);
    drop(screen);
    result
}

fn event_loop(
    terminal: &mut Term,
    app: &mut App,
    theme: &Theme,
    jobs: &Sender<Job>,
    events: &Receiver<Event>,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let mut dirty = true;
    let mut last_step = Instant::now();
    loop {
        if !SCREEN_OPEN.load(Ordering::SeqCst) {
            // A panic elsewhere has restored the terminal already.
            return Ok(());
        }
        if dirty {
            terminal.draw(|frame| view::draw(frame, app, theme))?;
            dirty = false;
        }
        if event::poll(FRAME)? {
            loop {
                let effects = match event::read()? {
                    TermEvent::Key(key) => app.on_key(key),
                    TermEvent::Mouse(mouse) => {
                        app.on_mouse(mouse);
                        Vec::new()
                    }
                    TermEvent::Paste(text) => {
                        app.on_paste(&text);
                        Vec::new()
                    }
                    _ => Vec::new(),
                };
                dirty = true;
                for effect in effects {
                    if apply(effect, app, jobs, cancel, terminal)? {
                        return Ok(());
                    }
                }
                if !event::poll(Duration::ZERO)? {
                    break;
                }
            }
        }
        loop {
            match events.try_recv() {
                Ok(event) => {
                    app.on_event(event);
                    dirty = true;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return Err(io::Error::other("the model thread stopped"));
                }
            }
        }
        if app.busy && last_step.elapsed() >= SPINNER_STEP {
            app.ticks = app.ticks.wrapping_add(1);
            last_step = Instant::now();
            dirty = true;
        }
    }
}

/// Writes `text` to a new file `path`, refusing to overwrite an existing file.
fn save_markdown(path: &Path, text: &str) -> std::result::Result<(), String> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| {
            if e.kind() == io::ErrorKind::AlreadyExists {
                format!(
                    "{} already exists; choose another file name",
                    path.display()
                )
            } else {
                format!("{}: {e}", path.display())
            }
        })?;
    if let Err(e) = io::Write::write_all(&mut file, text.as_bytes()).and_then(|()| file.sync_all())
    {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(format!("{}: {e}", path.display()));
    }
    Ok(())
}

/// Carries out one effect.
// Returns whether the screen ends.
fn apply(
    effect: Effect,
    app: &mut App,
    jobs: &Sender<Job>,
    cancel: &AtomicBool,
    terminal: &mut Term,
) -> io::Result<bool> {
    let gone = |_| io::Error::other("the model thread stopped");
    match effect {
        Effect::Ask(text) => jobs.send(Job::Ask(text)).map_err(gone)?,
        Effect::Stop => cancel.store(true, Ordering::Relaxed),
        Effect::Clear => jobs.send(Job::Clear).map_err(gone)?,
        Effect::System(text) => jobs.send(Job::System(text)).map_err(gone)?,
        Effect::Compare(on) => jobs.send(Job::Compare(on)).map_err(gone)?,
        Effect::Save(path) => {
            let messages = app
                .entries
                .iter()
                .filter(|e| matches!(e, Entry::User(_) | Entry::Reply { .. }))
                .count();
            let text = markdown(&app.header, &app.entries);
            let saved = save_markdown(&path, &text).map(|()| (path.clone(), messages));
            app.on_saved(saved);
        }
        Effect::Redraw => terminal.clear()?,
        Effect::Quit => return Ok(true),
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn the_screen_opens_when_the_terminal_refuses_bracketed_paste() {
        let mut tried = Vec::new();
        let paste = enter_modes(|mode| {
            tried.push(mode);
            if mode == Mode::Paste {
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "Bracketed paste not implemented in the legacy Windows API.",
                ))
            } else {
                Ok(())
            }
        });
        assert_eq!(paste.ok(), Some(false));
        assert_eq!(tried, [Mode::AlternateScreen, Mode::Mouse, Mode::Paste]);
    }

    #[test]
    fn every_restore_step_runs_when_one_fails_and_the_first_error_is_returned() {
        let all = [
            Step::PopKeys,
            Step::RawOff,
            Step::PasteOff,
            Step::MouseOff,
            Step::LeaveScreen,
            Step::ShowCursor,
        ];
        for failing in all {
            let mut ran = Vec::new();
            let result = restore_steps(true, true, |step| {
                ran.push(step);
                if step == failing {
                    Err(io::Error::other(format!("{step:?} failed")))
                } else {
                    Ok(())
                }
            });
            assert_eq!(ran, all, "every step runs when {failing:?} fails");
            let message = result.err().map(|e| e.to_string());
            assert_eq!(message, Some(format!("{failing:?} failed")));
        }
    }

    #[test]
    fn the_first_error_wins_when_several_steps_fail() {
        let mut ran = 0;
        let result = restore_steps(true, true, |step| {
            ran += 1;
            Err(io::Error::other(format!("{step:?}")))
        });
        assert_eq!(ran, 6);
        assert_eq!(
            result.err().map(|e| e.to_string()).as_deref(),
            Some("PopKeys")
        );
    }

    #[test]
    fn the_keyboard_and_paste_steps_run_only_when_they_were_turned_on() {
        let mut ran = Vec::new();
        let result = restore_steps(false, false, |step| {
            ran.push(step);
            Ok(())
        });
        assert!(result.is_ok());
        assert_eq!(
            ran,
            [
                Step::RawOff,
                Step::MouseOff,
                Step::LeaveScreen,
                Step::ShowCursor
            ]
        );
    }

    #[test]
    fn paste_is_reported_on_when_the_terminal_takes_it() {
        assert_eq!(enter_modes(|_| Ok(())).ok(), Some(true));
    }

    #[test]
    fn a_refused_alternate_screen_or_mouse_still_fails_the_open() {
        for needed in [Mode::AlternateScreen, Mode::Mouse] {
            let result = enter_modes(|mode| {
                if mode == needed {
                    Err(io::Error::other("refused"))
                } else {
                    Ok(())
                }
            });
            assert!(result.is_err(), "{needed:?}");
        }
    }

    #[test]
    fn the_header_names_use_the_last_parts_of_a_path() {
        let model = PathBuf::from("/models/SmolLM2-135M-Instruct");
        assert_eq!(path_tail(&model, 1), "SmolLM2-135M-Instruct");
        let adapter = PathBuf::from("/work/outputs/run/lora_adapters.safetensors");
        assert_eq!(path_tail(&adapter, 2), "run/lora_adapters.safetensors");
        assert_eq!(path_tail(&PathBuf::from("/"), 1), "/");
    }

    #[test]
    fn save_markdown_writes_a_new_file_and_refuses_an_existing_one() -> io::Result<()> {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor_chat_tui_save_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("chat.md");

        assert_eq!(save_markdown(&path, "first\tcol\n"), Ok(()));
        assert_eq!(std::fs::read_to_string(&path)?, "first\tcol\n");

        let refused = save_markdown(&path, "second\n");
        assert!(
            matches!(&refused, Err(err) if err.contains("already exists")),
            "{refused:?}"
        );
        assert_eq!(std::fs::read_to_string(&path)?, "first\tcol\n");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
