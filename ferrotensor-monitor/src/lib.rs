//! Terminal dashboard for Ferrotensor training runs (`ferrotensor-cli monitor`):
//! live host CPU and RAM stats, measured training progress read from a run's
//! `training_state.json`, and measured GPU peak memory read from a sibling
//! `memory_report.json` when available.

mod memory_report;

use anyhow::Result;
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{prelude::*, widgets::*};
use std::io;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use sysinfo::System;

pub use memory_report::MEMORY_REPORT_FILE_NAME;

const NOT_MEASURED: &str = "not measured";
const NO_CHECKPOINT: &str = "no checkpoint";

const LOGO: &str = r#"
██████╗ ██╗   ██╗███████╗████████╗██╗   ██╗
██╔══██╗██║   ██║██╔════╝╚══██╔══╝╚██╗ ██╔╝
██████╔╝██║   ██║███████╗   ██║    ╚████╔╝ 
██╔══██╗██║   ██║╚════██║   ██║     ╚██╔╝  
██║  ██║╚██████╔╝███████║   ██║      ██║   
╚═╝  ╚═╝ ╚═════╝ ╚══════╝   ╚═╝      ╚═╝   
"#;

// ─────────────────────────────────────────────────────────────────────────────
// App State
// ─────────────────────────────────────────────────────────────────────────────

/// Tabs of the terminal UI.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum CurrentTab {
    /// System overview with CPU, memory and GPU.
    Dashboard,
    /// Training progress read from `training_state.json`.
    Training,
    /// Informational chat panel.
    Chat,
    /// Observed model details from the active training state.
    Models,
}

/// Whether keystrokes navigate or edit a text field.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum InputMode {
    /// Keys act as commands.
    Normal,
    /// Keys are typed into the active field.
    Editing,
}

/// Training settings mirrored from `training_state.json` when available.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrainingConfig {
    /// Path or name of the model from `training_state.json`, if present.
    pub model_name: String,
    /// Epochs text mirrored from `training_state.json`, if present.
    pub epochs: String,
    /// Batch size text mirrored from `training_state.json`, if present.
    pub batch_size: String,
    /// Learning rate text mirrored from `training_state.json`, if present.
    pub learning_rate: String,
}

/// Latest measured training progress read from `training_state.json`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainingStats {
    /// Completed epochs reported in `training_state.json`.
    pub epoch: Option<usize>,
    /// Current optimizer step reported in `training_state.json`.
    pub current_step: Option<usize>,
    /// Total planned optimizer steps reported in `training_state.json`.
    pub total_steps: Option<usize>,
    /// Lowest logged training loss (`best_loss`) reported in `training_state.json`.
    pub best_loss: Option<f64>,
    /// Sequences per batch reported in `training_state.json`.
    pub batch_size: Option<usize>,
    /// Peak learning rate reported in `training_state.json`.
    pub lr: Option<f32>,
    /// Trained module selection (`train_modules`) reported in `training_state.json`.
    pub train_modules: Option<String>,
    /// Training task (`task`) reported in `training_state.json`.
    pub task: Option<String>,
    /// Measured accuracy percentage, if available (`TrainingState` does not carry it).
    pub accuracy: Option<f64>,
    /// Measured ETA in seconds, if available (`TrainingState` does not carry it).
    pub eta_seconds: Option<f64>,
    /// Measured throughput in tokens/sec, if available (`TrainingState` does not carry it).
    pub tokens_per_sec: Option<f64>,
}

/// State of the terminal UI.
pub struct App {
    /// Set to false to exit the main loop.
    pub running: bool,
    /// Tab currently shown.
    pub active_tab: CurrentTab,
    /// System information handle used for CPU and memory readings.
    pub sys: System,
    /// Whether the help overlay is shown.
    pub show_help: bool,

    // System history for sparklines
    /// Recent CPU usage samples for the sparkline.
    pub cpu_history: Vec<u64>,
    /// Recent memory usage samples for the sparkline.
    pub ram_history: Vec<u64>,

    // Measured GPU metrics (never simulated)
    /// Measured GPU utilization percentage, if available.
    pub gpu_usage: Option<f64>,
    /// Measured tracked GPU peak memory as `(used_gib, capacity_gib)`, if available.
    pub gpu_memory_gib: Option<(f64, Option<f64>)>,
    /// Measured tracked GPU peak memory in MiB from `memory_report.json`, if available.
    pub gpu_memory_peak_mib: Option<f64>,

    // Chat state
    /// Text currently typed in the chat box.
    pub chat_input: String,
    /// Messages shown in the chat tab.
    pub chat_history: Vec<ChatMessage>,
    /// Scroll offset of the chat view.
    pub chat_scroll: usize,

    // Training state
    /// Training settings mirrored from `training_state.json`.
    pub training_config: TrainingConfig,
    /// Description of where training state is read from.
    pub state_source: String,
    /// Index of the focused training field.
    pub active_input: usize,
    /// Current input mode.
    pub input_mode: InputMode,
    /// Whether a real training run reported in `training_state.json` is active.
    pub is_training: bool,
    /// Whether display updates for an active run are paused.
    pub training_paused: bool,
    /// Measured `(step, best_loss)` points read from `training_state.json`.
    pub loss_history: Vec<(f64, f64)>,
    /// Measured `(step, accuracy)` points, if ever provided by a real source.
    pub accuracy_history: Vec<(f64, f64)>,
    /// Latest measured training progress numbers.
    pub training_stats: TrainingStats,

    // Models
    /// Observed models from the active training state.
    pub available_models: Vec<ModelInfo>,
    /// Index of the selected model.
    pub selected_model: usize,
    /// Path of the training state JSON file that is polled for progress.
    pub state_path: PathBuf,
    /// Optional explicit path to `memory_report.json`; when `None`, the
    /// sibling `memory_report.json` beside `state_path` is checked.
    pub memory_report_path: Option<PathBuf>,

    last_recorded_step: Option<usize>,
}

/// One message in the chat tab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    /// Name of the sender.
    pub sender: String,
    /// Message text.
    pub content: String,
    /// Time the message was created, formatted `HH:MM UTC`.
    pub timestamp: String,
    /// Whether the sender is still typing.
    pub is_typing: bool,
}

/// A model entry shown in the models tab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    /// Model name or path.
    pub name: String,
    /// Model size as display text.
    pub size: String,
    /// Status as display text.
    pub status: String,
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

impl App {
    /// Creates the app state with live host system readings and unmeasured GPU/training fields.
    pub fn new() -> Self {
        let mut sys = System::new_all();
        sys.refresh_all();

        let now = clock_label();

        Self {
            running: true,
            active_tab: CurrentTab::Dashboard,
            sys,
            show_help: false,

            cpu_history: vec![0; 60],
            ram_history: vec![0; 60],
            gpu_usage: None,
            gpu_memory_gib: None,
            gpu_memory_peak_mib: None,

            chat_input: String::new(),
            chat_history: vec![ChatMessage {
                sender: "System".to_string(),
                content: "Ferrotensor Monitor initialized. Inference is not attached in monitor mode; run `ferrotensor chat --model DIR` for interactive chat.".to_string(),
                timestamp: now,
                is_typing: false,
            }],
            chat_scroll: 0,

            training_config: TrainingConfig::default(),
            state_source: NO_CHECKPOINT.to_string(),
            active_input: 0,
            input_mode: InputMode::Normal,
            is_training: false,
            training_paused: false,
            loss_history: Vec::new(),
            accuracy_history: Vec::new(),
            training_stats: TrainingStats::default(),

            available_models: Vec::new(),
            selected_model: 0,
            state_path: std::env::var("FERROTENSOR_MONITOR_STATE_PATH")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("outputs/training_state.json")),
            memory_report_path: match std::env::var("FERROTENSOR_MONITOR_MEMORY_REPORT_PATH") {
                Ok(s) if !s.trim().is_empty() => Some(PathBuf::from(s)),
                Ok(_) | Err(_) => None,
            },
            last_recorded_step: None,
        }
    }

    /// Resolves the `memory_report.json` path to poll: explicit override if set,
    /// otherwise the sibling `memory_report.json` beside `state_path`.
    fn effective_memory_report_path(&self) -> Option<(PathBuf, bool)> {
        if let Some(path) = &self.memory_report_path {
            return Some((path.clone(), true));
        }
        self.state_path
            .parent()
            .map(|dir| (dir.join(MEMORY_REPORT_FILE_NAME), false))
    }

    /// Refreshes measured tracked GPU peak memory from `memory_report.json`.
    /// A sibling report beside `training_state.json` is shown only when a state
    /// is loaded and the report is not older than that state file.
    fn refresh_memory_report(&mut self, state_loaded: bool) {
        self.gpu_usage = None;
        self.gpu_memory_gib = None;
        self.gpu_memory_peak_mib = None;

        let Some((path, is_explicit)) = self.effective_memory_report_path() else {
            return;
        };
        if !is_explicit {
            if !state_loaded {
                return;
            }
            let state_mtime = match std::fs::metadata(&self.state_path).and_then(|m| m.modified()) {
                Ok(t) => t,
                Err(_) => return,
            };
            let report_mtime = match std::fs::metadata(&path).and_then(|m| m.modified()) {
                Ok(t) => t,
                Err(_) => return,
            };
            if report_mtime < state_mtime {
                return;
            }
        }
        if let Some(report) = memory_report::load_memory_report(&path) {
            let peak_mib = report.peak_bytes as f64 / (1024.0 * 1024.0);
            let peak_gib = report.peak_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            self.gpu_memory_peak_mib = Some(peak_mib);
            self.gpu_memory_gib = Some((peak_gib, None));
        }
    }

    /// Refreshes host CPU/RAM readings, `training_state.json`, and `memory_report.json`.
    pub fn on_tick(&mut self) {
        self.sys.refresh_cpu_all();
        self.sys.refresh_memory();

        let cpus = self.sys.cpus();
        let cpu_avg = if !cpus.is_empty() {
            cpus.iter().map(|c| c.cpu_usage()).sum::<f32>() / cpus.len() as f32
        } else {
            0.0
        };
        self.cpu_history.push(cpu_avg as u64);
        if self.cpu_history.len() > 60 {
            self.cpu_history.remove(0);
        }

        let total_mem = self.sys.total_memory();
        let ram_pct = if total_mem > 0 {
            (self.sys.used_memory() as f64 / total_mem as f64 * 100.0) as u64
        } else {
            0
        };
        self.ram_history.push(ram_pct);
        if self.ram_history.len() > 60 {
            self.ram_history.remove(0);
        }

        let state_loaded =
            match ferrotensor_trainer::checkpoint::TrainingState::load(&self.state_path) {
                Ok(state) => {
                    self.state_source = "training_state.json".to_string();
                    self.is_training = state.total_steps > 0 && state.step < state.total_steps;
                    self.training_paused = false;

                    let best_loss = state
                        .best_loss
                        .map(f64::from)
                        .filter(|loss| loss.is_finite());

                    self.training_stats = TrainingStats {
                        epoch: Some(state.epoch),
                        current_step: Some(state.step),
                        total_steps: Some(state.total_steps),
                        best_loss,
                        batch_size: Some(state.batch_size),
                        lr: Some(state.lr),
                        train_modules: (!state.train_modules.is_empty())
                            .then(|| state.train_modules.clone()),
                        task: (!state.task.is_empty()).then(|| state.task.clone()),
                        accuracy: None,
                        eta_seconds: None,
                        tokens_per_sec: None,
                    };

                    self.training_config = TrainingConfig {
                        model_name: state.model_path.clone(),
                        epochs: state.epoch.to_string(),
                        batch_size: state.batch_size.to_string(),
                        learning_rate: state.lr.to_string(),
                    };

                    // Reset chart history when a new run starts from a smaller step.
                    if self
                        .last_recorded_step
                        .is_some_and(|prev| state.step < prev)
                    {
                        self.loss_history.clear();
                        self.last_recorded_step = None;
                    }

                    if let Some(loss) = best_loss {
                        if self.last_recorded_step != Some(state.step) {
                            self.loss_history.push((state.step as f64, loss));
                            if self.loss_history.len() > 200 {
                                self.loss_history.remove(0);
                            }
                            self.last_recorded_step = Some(state.step);
                        }
                    }

                    if !state.model_path.is_empty() {
                        let status = if self.is_training {
                            format!("Active ({}, {})", state.task, state.train_modules)
                        } else {
                            format!("Observed ({}, {})", state.task, state.train_modules)
                        };
                        self.available_models = vec![ModelInfo {
                            name: state.model_path,
                            size: NOT_MEASURED.to_string(),
                            status,
                        }];
                        self.selected_model = 0;
                    } else {
                        self.available_models.clear();
                        self.selected_model = 0;
                    }
                    true
                }
                Err(_) if self.state_path.exists() => {
                    // Keep the last good values across a transient mid-write read.
                    self.state_source == "training_state.json"
                }
                Err(_) => {
                    self.state_source = NO_CHECKPOINT.to_string();
                    self.is_training = false;
                    self.training_paused = false;
                    self.training_stats = TrainingStats::default();
                    self.training_config = TrainingConfig::default();
                    self.loss_history.clear();
                    self.last_recorded_step = None;
                    self.available_models.clear();
                    self.selected_model = 0;
                    false
                }
            };

        self.refresh_memory_report(state_loaded);
    }

    /// Moves focus to the next training field, wrapping after four.
    pub fn next_input(&mut self) {
        self.active_input = (self.active_input + 1) % 4;
    }

    /// Toggles pause only when a real training run is active; never starts simulated training.
    pub fn toggle_training(&mut self) {
        if self.is_training {
            self.training_paused = !self.training_paused;
        }
    }

    /// Clears the active and paused flags.
    pub fn stop_training(&mut self) {
        self.is_training = false;
        self.training_paused = false;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Main Loop
// ─────────────────────────────────────────────────────────────────────────────

/// Runs the terminal UI until the user quits.
pub fn run() -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut app = App::new();
    app.on_tick();
    let tick_rate = Duration::from_millis(100);
    let mut last_tick = std::time::Instant::now();

    loop {
        terminal.draw(|f| ui(f, &app))?;

        let timeout = tick_rate
            .checked_sub(last_tick.elapsed())
            .unwrap_or(Duration::ZERO);

        if crossterm::event::poll(timeout)? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match key.code {
                        KeyCode::Char('?') => {
                            app.show_help = !app.show_help;
                            continue;
                        }
                        KeyCode::Esc if app.show_help => {
                            app.show_help = false;
                            continue;
                        }
                        _ => {}
                    }

                    if app.show_help {
                        continue;
                    }

                    match app.active_tab {
                        CurrentTab::Dashboard => match key.code {
                            KeyCode::Char('q') => app.running = false,
                            KeyCode::Tab => app.active_tab = CurrentTab::Training,
                            KeyCode::Char('1') => app.active_tab = CurrentTab::Dashboard,
                            KeyCode::Char('2') => app.active_tab = CurrentTab::Training,
                            KeyCode::Char('3') => app.active_tab = CurrentTab::Chat,
                            KeyCode::Char('4') => app.active_tab = CurrentTab::Models,
                            _ => {}
                        },
                        CurrentTab::Training => match key.code {
                            KeyCode::Char('q') => app.running = false,
                            KeyCode::Tab => app.active_tab = CurrentTab::Chat,
                            KeyCode::Char('1') => app.active_tab = CurrentTab::Dashboard,
                            KeyCode::Char('2') => app.active_tab = CurrentTab::Training,
                            KeyCode::Char('3') => app.active_tab = CurrentTab::Chat,
                            KeyCode::Char('4') => app.active_tab = CurrentTab::Models,
                            _ => {}
                        },
                        CurrentTab::Chat => match key.code {
                            KeyCode::Char('q') if app.chat_input.is_empty() => app.running = false,
                            KeyCode::Tab => app.active_tab = CurrentTab::Models,
                            KeyCode::Char('1') if app.chat_input.is_empty() => {
                                app.active_tab = CurrentTab::Dashboard
                            }
                            KeyCode::Char('2') if app.chat_input.is_empty() => {
                                app.active_tab = CurrentTab::Training
                            }
                            KeyCode::Char('3') if app.chat_input.is_empty() => {
                                app.active_tab = CurrentTab::Chat
                            }
                            KeyCode::Char('4') if app.chat_input.is_empty() => {
                                app.active_tab = CurrentTab::Models
                            }
                            KeyCode::Char(c) => app.chat_input.push(c),
                            KeyCode::Backspace => {
                                app.chat_input.pop();
                            }
                            KeyCode::Enter if !app.chat_input.is_empty() => {
                                let now = clock_label();
                                let msg = std::mem::take(&mut app.chat_input);
                                app.chat_history.push(ChatMessage {
                                    sender: "You".to_string(),
                                    content: msg,
                                    timestamp: now.clone(),
                                    is_typing: false,
                                });
                                app.chat_history.push(ChatMessage {
                                    sender: "System".to_string(),
                                    content: "No inference model is attached in monitor mode. Run `ferrotensor chat --model DIR`.".to_string(),
                                    timestamp: now,
                                    is_typing: false,
                                });
                            }
                            KeyCode::Up => {
                                app.chat_scroll = app.chat_scroll.saturating_add(1);
                            }
                            KeyCode::Down => {
                                app.chat_scroll = app.chat_scroll.saturating_sub(1);
                            }
                            _ => {}
                        },
                        CurrentTab::Models => match key.code {
                            KeyCode::Char('q') => app.running = false,
                            KeyCode::Tab => app.active_tab = CurrentTab::Dashboard,
                            KeyCode::Char('1') => app.active_tab = CurrentTab::Dashboard,
                            KeyCode::Char('2') => app.active_tab = CurrentTab::Training,
                            KeyCode::Char('3') => app.active_tab = CurrentTab::Chat,
                            KeyCode::Char('4') => app.active_tab = CurrentTab::Models,
                            KeyCode::Down | KeyCode::Char('j')
                                if !app.available_models.is_empty() =>
                            {
                                app.selected_model =
                                    (app.selected_model + 1) % app.available_models.len();
                            }
                            KeyCode::Up | KeyCode::Char('k')
                                if !app.available_models.is_empty() =>
                            {
                                app.selected_model = if app.selected_model > 0 {
                                    app.selected_model - 1
                                } else {
                                    app.available_models.len() - 1
                                };
                            }
                            _ => {}
                        },
                    }
                }
            }
        }

        if last_tick.elapsed() >= tick_rate {
            app.on_tick();
            last_tick = std::time::Instant::now();
        }

        if !app.running {
            break;
        }
    }

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// UI Rendering
// ─────────────────────────────────────────────────────────────────────────────

fn ui(f: &mut Frame<'_>, app: &App) {
    let main_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Header
            Constraint::Min(0),    // Content
            Constraint::Length(3), // Footer
        ])
        .split(f.area());

    draw_header(f, main_chunks[0], app);

    match app.active_tab {
        CurrentTab::Dashboard => draw_dashboard(f, main_chunks[1], app),
        CurrentTab::Training => draw_training(f, main_chunks[1], app),
        CurrentTab::Chat => draw_chat(f, main_chunks[1], app),
        CurrentTab::Models => draw_models(f, main_chunks[1], app),
    }

    draw_footer(f, main_chunks[2], app);

    if app.show_help {
        draw_help_overlay(f);
    }
}

fn draw_header(f: &mut Frame<'_>, area: Rect, app: &App) {
    let titles = ["[1] Dashboard", "[2] Training", "[3] Chat", "[4] Models"];
    let tabs = Tabs::new(titles.iter().map(|s| Line::from(*s)).collect::<Vec<_>>())
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Rgb(0, 255, 255)))
                .title(Span::styled(
                    " FERROTENSOR MONITOR ",
                    Style::default()
                        .fg(Color::Rgb(255, 0, 128))
                        .add_modifier(Modifier::BOLD),
                )),
        )
        .highlight_style(
            Style::default()
                .fg(Color::Rgb(255, 215, 0))
                .add_modifier(Modifier::BOLD),
        )
        .select(match app.active_tab {
            CurrentTab::Dashboard => 0,
            CurrentTab::Training => 1,
            CurrentTab::Chat => 2,
            CurrentTab::Models => 3,
        });
    f.render_widget(tabs, area);
}

fn format_gpu_memory(gpu_memory_gib: Option<(f64, Option<f64>)>) -> String {
    match gpu_memory_gib {
        None => NOT_MEASURED.to_string(),
        Some((used_gib, Some(total_gib))) => {
            let used_mib = used_gib * 1024.0;
            format!(
                "{used_mib:.1} MiB ({used_gib:.2} / {total_gib:.2} GiB tracked peak, first steps)"
            )
        }
        Some((used_gib, None)) => {
            let used_mib = used_gib * 1024.0;
            format!("{used_mib:.1} MiB ({used_gib:.2} GiB tracked peak, first steps)")
        }
    }
}

fn format_gpu_memory_compact(gpu_memory_gib: Option<(f64, Option<f64>)>) -> String {
    match gpu_memory_gib {
        None => NOT_MEASURED.to_string(),
        Some((used_gib, Some(total_gib))) => {
            let used_mib = used_gib * 1024.0;
            format!("{used_mib:.1} MiB ({used_gib:.2}/{total_gib:.2} GiB)")
        }
        Some((used_gib, None)) => {
            let used_mib = used_gib * 1024.0;
            format!("{used_mib:.1} MiB ({used_gib:.2} GiB)")
        }
    }
}

fn draw_footer(f: &mut Frame<'_>, area: Rect, app: &App) {
    let status = if app.is_training {
        let step_str = match (
            app.training_stats.current_step,
            app.training_stats.total_steps,
        ) {
            (Some(step), Some(total)) => format!("{step}/{total}"),
            (Some(step), None) => step.to_string(),
            _ => NOT_MEASURED.to_string(),
        };
        let epoch_str = app
            .training_stats
            .epoch
            .map_or_else(|| NOT_MEASURED.to_string(), |e| e.to_string());
        let loss_str = app
            .training_stats
            .best_loss
            .map_or_else(|| NOT_MEASURED.to_string(), |l| format!("{l:.4}"));
        let acc_str = app
            .training_stats
            .accuracy
            .map_or_else(|| NOT_MEASURED.to_string(), |a| format!("{a:.1}%"));
        let eta_str = app
            .training_stats
            .eta_seconds
            .map_or_else(|| NOT_MEASURED.to_string(), format_duration);
        let tps_str = app
            .training_stats
            .tokens_per_sec
            .map_or_else(|| NOT_MEASURED.to_string(), |t| format!("{t:.0} tok/s"));
        format!(
            " TRAINING | Step {step_str} | Epoch {epoch_str} | Loss: {loss_str} | Acc: {acc_str} | ETA: {eta_str} | Tok/s: {tps_str} "
        )
    } else {
        let gpu_usage_str = app
            .gpu_usage
            .map_or_else(|| NOT_MEASURED.to_string(), |u| format!("{u:.0}%"));
        let gpu_mem_str = format_gpu_memory_compact(app.gpu_memory_gib);
        format!(
            " GPU: {gpu_usage_str} | GPU mem: {gpu_mem_str} | RAM: {:.1}/{:.1} GiB | [?] Help | [q] Quit ",
            app.sys.used_memory() as f64 / 1024.0 / 1024.0 / 1024.0,
            app.sys.total_memory() as f64 / 1024.0 / 1024.0 / 1024.0
        )
    };

    let style = if app.is_training {
        if app.training_paused {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(Color::Rgb(0, 255, 128))
                .add_modifier(Modifier::BOLD)
        }
    } else {
        Style::default().fg(Color::Rgb(128, 128, 128))
    };

    let footer = Paragraph::new(status).style(style).block(
        Block::default()
            .borders(Borders::TOP)
            .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
    );
    f.render_widget(footer, area);
}

fn draw_dashboard(f: &mut Frame<'_>, area: Rect, app: &App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(8), // Logo + GPU
            Constraint::Min(0),    // System stats
        ])
        .split(area);

    let top_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(chunks[0]);

    let logo = Paragraph::new(LOGO.trim())
        .style(Style::default().fg(Color::Rgb(255, 0, 128)))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
        );
    f.render_widget(logo, top_chunks[0]);

    let backend_label = NOT_MEASURED;
    let usage_label = app
        .gpu_usage
        .map_or_else(|| NOT_MEASURED.to_string(), |u| format!("{u:.0}%"));
    let memory_label = format_gpu_memory(app.gpu_memory_gib);

    let gpu_text = vec![
        Line::from(vec![
            Span::styled("GPU:   ", Style::default().fg(Color::Gray)),
            Span::styled(backend_label, Style::default().fg(Color::Rgb(0, 255, 255))),
        ]),
        Line::from(""),
        Line::from(vec![
            Span::styled("Usage: ", Style::default().fg(Color::Gray)),
            Span::styled(usage_label, Style::default().fg(Color::Rgb(0, 255, 128))),
        ]),
        Line::from(vec![
            Span::styled("VRAM:  ", Style::default().fg(Color::Gray)),
            Span::styled(memory_label, Style::default().fg(Color::Rgb(255, 215, 0))),
        ]),
    ];
    let gpu_block = Paragraph::new(gpu_text).block(
        Block::default()
            .title(" GPU Info ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
    );
    f.render_widget(gpu_block, top_chunks[1]);

    let bottom_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(chunks[1]);

    let cpu_avg = app.cpu_history.last().copied().unwrap_or(0);
    let cpu_spark = Sparkline::default()
        .block(
            Block::default()
                .title(format!(" CPU ({cpu_avg:>3}%) "))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
        )
        .data(&app.cpu_history)
        .max(100)
        .style(Style::default().fg(Color::Rgb(0, 255, 128)));
    f.render_widget(cpu_spark, bottom_chunks[0]);

    let ram_pct = app.ram_history.last().copied().unwrap_or(0);
    let ram_spark = Sparkline::default()
        .block(
            Block::default()
                .title(format!(" RAM ({ram_pct:>3}%) "))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
        )
        .data(&app.ram_history)
        .max(100)
        .style(Style::default().fg(Color::Rgb(255, 0, 255)));
    f.render_widget(ram_spark, bottom_chunks[1]);
}

fn draw_training(f: &mut Frame<'_>, area: Rect, app: &App) {
    let chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(38), Constraint::Min(0)])
        .split(area);

    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Metrics source
            Constraint::Min(12),   // Measured training state fields
            Constraint::Length(3), // Progress
        ])
        .split(chunks[0]);

    let source = Paragraph::new(app.state_source.as_str()).block(
        Block::default()
            .title(" Metrics Source ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
    );
    f.render_widget(source, left_chunks[0]);

    let stats = &app.training_stats;
    let step_val = match (stats.current_step, stats.total_steps) {
        (Some(step), Some(total)) => format!("{step} / {total}"),
        (Some(step), None) => step.to_string(),
        _ => NOT_MEASURED.to_string(),
    };
    let epoch_val = stats
        .epoch
        .map_or_else(|| NOT_MEASURED.to_string(), |v| v.to_string());
    let loss_val = stats
        .best_loss
        .map_or_else(|| NOT_MEASURED.to_string(), |v| format!("{v:.4}"));
    let batch_val = stats
        .batch_size
        .map_or_else(|| NOT_MEASURED.to_string(), |v| v.to_string());
    let lr_val = stats
        .lr
        .map_or_else(|| NOT_MEASURED.to_string(), |v| v.to_string());
    let modules_val = stats
        .train_modules
        .as_deref()
        .unwrap_or(NOT_MEASURED)
        .to_string();
    let task_val = stats.task.as_deref().unwrap_or(NOT_MEASURED).to_string();
    let acc_val = stats
        .accuracy
        .map_or_else(|| NOT_MEASURED.to_string(), |v| format!("{v:.1}%"));
    let tps_val = stats
        .tokens_per_sec
        .map_or_else(|| NOT_MEASURED.to_string(), |v| format!("{v:.1} tok/s"));
    let eta_val = stats
        .eta_seconds
        .map_or_else(|| NOT_MEASURED.to_string(), format_duration);

    let stat_rows = [
        ("Step:       ", step_val),
        ("Epoch:      ", epoch_val),
        ("Best Loss:  ", loss_val),
        ("Batch Size: ", batch_val),
        ("LR:         ", lr_val),
        ("Modules:    ", modules_val),
        ("Task:       ", task_val),
        ("Accuracy:   ", acc_val),
        ("Throughput: ", tps_val),
        ("ETA:        ", eta_val),
    ];

    let state_lines: Vec<Line<'_>> = stat_rows
        .into_iter()
        .map(|(label, value)| {
            let value_color = if value == NOT_MEASURED {
                Color::DarkGray
            } else {
                Color::Rgb(0, 255, 255)
            };
            Line::from(vec![
                Span::styled(label, Style::default().fg(Color::Gray)),
                Span::styled(value, Style::default().fg(value_color)),
            ])
        })
        .collect();

    let state_panel = Paragraph::new(state_lines).block(
        Block::default()
            .title(" Training State ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
    );
    f.render_widget(state_panel, left_chunks[1]);

    if let (Some(step), Some(total)) = (stats.current_step, stats.total_steps) {
        if total > 0 {
            let progress = (step as f64 / total as f64).clamp(0.0, 1.0);
            let gauge = Gauge::default()
                .block(
                    Block::default()
                        .title(" Progress ")
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
                )
                .gauge_style(Style::default().fg(Color::Rgb(0, 255, 128)))
                .ratio(progress)
                .label(format!("{:.1}% ({step}/{total})", progress * 100.0));
            f.render_widget(gauge, left_chunks[2]);
        } else {
            let unmeasured = Paragraph::new(NOT_MEASURED)
                .style(Style::default().fg(Color::DarkGray))
                .block(
                    Block::default()
                        .title(" Progress ")
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
                );
            f.render_widget(unmeasured, left_chunks[2]);
        }
    } else {
        let unmeasured = Paragraph::new(NOT_MEASURED)
            .style(Style::default().fg(Color::DarkGray))
            .block(
                Block::default()
                    .title(" Progress ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
            );
        f.render_widget(unmeasured, left_chunks[2]);
    }

    let chart_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(chunks[1]);

    if app.loss_history.is_empty() {
        let empty_loss = Paragraph::new(NOT_MEASURED)
            .style(Style::default().fg(Color::DarkGray))
            .block(
                Block::default()
                    .title(" Training Loss ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
            );
        f.render_widget(empty_loss, chart_chunks[0]);
    } else {
        let loss_dataset = Dataset::default()
            .name("Best Loss")
            .marker(symbols::Marker::Braille)
            .style(Style::default().fg(Color::Rgb(255, 0, 128)))
            .data(&app.loss_history);

        let x_max = app
            .loss_history
            .iter()
            .map(|d| d.0)
            .fold(1.0_f64, f64::max)
            .max(1.0);
        let max_loss = app.loss_history.iter().map(|d| d.1).fold(0.0_f64, f64::max);
        let y_max = if max_loss > 0.0 { max_loss * 1.1 } else { 1.0 };

        let loss_chart = Chart::new(vec![loss_dataset])
            .block(
                Block::default()
                    .title(" Training Loss ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
            )
            .x_axis(
                Axis::default()
                    .bounds([0.0, x_max])
                    .labels(vec![Span::raw("0"), Span::raw(format!("{x_max:.0}"))]),
            )
            .y_axis(
                Axis::default()
                    .bounds([0.0, y_max])
                    .labels(vec![Span::raw("0"), Span::raw(format!("{y_max:.2}"))]),
            );
        f.render_widget(loss_chart, chart_chunks[0]);
    }

    if app.accuracy_history.is_empty() {
        let empty_acc = Paragraph::new(NOT_MEASURED)
            .style(Style::default().fg(Color::DarkGray))
            .block(
                Block::default()
                    .title(" Accuracy ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
            );
        f.render_widget(empty_acc, chart_chunks[1]);
    } else {
        let acc_dataset = Dataset::default()
            .name("Accuracy")
            .marker(symbols::Marker::Braille)
            .style(Style::default().fg(Color::Rgb(0, 255, 128)))
            .data(&app.accuracy_history);

        let x_max = app
            .accuracy_history
            .iter()
            .map(|d| d.0)
            .fold(1.0_f64, f64::max)
            .max(1.0);

        let acc_chart = Chart::new(vec![acc_dataset])
            .block(
                Block::default()
                    .title(" Accuracy (%) ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
            )
            .x_axis(
                Axis::default()
                    .bounds([0.0, x_max])
                    .labels(vec![Span::raw("0"), Span::raw(format!("{x_max:.0}"))]),
            )
            .y_axis(
                Axis::default()
                    .bounds([0.0, 100.0])
                    .labels(vec![Span::raw("0"), Span::raw("100")]),
            );
        f.render_widget(acc_chart, chart_chunks[1]);
    }
}

fn draw_chat(f: &mut Frame<'_>, area: Rect, app: &App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(0), Constraint::Length(3)])
        .split(area);

    let messages: Vec<ListItem<'_>> = app
        .chat_history
        .iter()
        .map(|m| {
            let prefix = if m.sender == "You" { ">" } else { "<" };
            let color = match m.sender.as_str() {
                "You" => Color::Rgb(0, 255, 255),
                "System" => Color::Rgb(128, 128, 128),
                _ => Color::Rgb(0, 255, 128),
            };
            let content = if m.is_typing {
                format!(
                    "{} {} [{}] {} ...",
                    prefix, m.sender, m.timestamp, m.content
                )
            } else {
                format!("{} {} [{}] {}", prefix, m.sender, m.timestamp, m.content)
            };
            ListItem::new(content).style(Style::default().fg(color))
        })
        .collect();

    let list = List::new(messages).block(
        Block::default()
            .title(" Chat History ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
    );
    f.render_widget(list, chunks[0]);

    let input = Paragraph::new(app.chat_input.as_str())
        .style(Style::default().fg(Color::Rgb(255, 215, 0)))
        .block(
            Block::default()
                .title(" Message (monitor mode is read-only) ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
        );
    f.render_widget(input, chunks[1]);
}

fn draw_models(f: &mut Frame<'_>, area: Rect, app: &App) {
    let chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);

    if app.available_models.is_empty() {
        let empty_list = Paragraph::new("No model observed (no checkpoint loaded).")
            .style(Style::default().fg(Color::DarkGray))
            .block(
                Block::default()
                    .title(" Observed Models ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
            );
        f.render_widget(empty_list, chunks[0]);

        let details = vec![
            Line::from(vec![
                Span::styled("Model:  ", Style::default().fg(Color::Gray)),
                Span::styled(NOT_MEASURED, Style::default().fg(Color::DarkGray)),
            ]),
            Line::from(vec![
                Span::styled("Size:   ", Style::default().fg(Color::Gray)),
                Span::styled(NOT_MEASURED, Style::default().fg(Color::DarkGray)),
            ]),
            Line::from(vec![
                Span::styled("Status: ", Style::default().fg(Color::Gray)),
                Span::styled(NO_CHECKPOINT, Style::default().fg(Color::DarkGray)),
            ]),
        ];
        let detail_block = Paragraph::new(details).block(
            Block::default()
                .title(" Model Details ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
        );
        f.render_widget(detail_block, chunks[1]);
        return;
    }

    let items: Vec<ListItem<'_>> = app
        .available_models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let style = if i == app.selected_model {
                Style::default()
                    .fg(Color::Rgb(0, 255, 255))
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::White)
            };
            let line = Line::from(vec![
                Span::styled(if i == app.selected_model { "> " } else { "  " }, style),
                Span::styled(&m.name, style),
                Span::styled(format!(" ({}) ", m.size), Style::default().fg(Color::Gray)),
                Span::styled(&m.status, Style::default().fg(Color::Rgb(0, 255, 128))),
            ]);
            ListItem::new(line)
        })
        .collect();

    let list = List::new(items).block(
        Block::default()
            .title(" Observed Models ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
    );
    f.render_widget(list, chunks[0]);

    let selected = app
        .available_models
        .get(app.selected_model)
        .or_else(|| app.available_models.first());

    let details = match selected {
        Some(model) => vec![
            Line::from(vec![Span::styled(
                &model.name,
                Style::default()
                    .fg(Color::Rgb(255, 215, 0))
                    .add_modifier(Modifier::BOLD),
            )]),
            Line::from(""),
            Line::from(vec![
                Span::styled("Size:   ", Style::default().fg(Color::Gray)),
                Span::raw(&model.size),
            ]),
            Line::from(vec![
                Span::styled("Status: ", Style::default().fg(Color::Gray)),
                Span::styled(&model.status, Style::default().fg(Color::Rgb(0, 255, 128))),
            ]),
        ],
        None => Vec::new(),
    };
    let detail_block = Paragraph::new(details).block(
        Block::default()
            .title(" Model Details ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Rgb(64, 64, 64))),
    );
    f.render_widget(detail_block, chunks[1]);
}

fn draw_help_overlay(f: &mut Frame<'_>) {
    let area = f.area();
    let block = Block::default()
        .title(" Keyboard Shortcuts ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Rgb(255, 215, 0)))
        .style(Style::default().bg(Color::Rgb(16, 16, 24)));

    let help_text = vec![
        Line::from(""),
        Line::from(vec![
            Span::styled("  [1-4]  ", Style::default().fg(Color::Cyan)),
            Span::raw("Switch tabs"),
        ]),
        Line::from(vec![
            Span::styled("  [Tab]  ", Style::default().fg(Color::Cyan)),
            Span::raw("Next tab"),
        ]),
        Line::from(vec![
            Span::styled("  [q]    ", Style::default().fg(Color::Cyan)),
            Span::raw("Quit"),
        ]),
        Line::from(vec![
            Span::styled("  [?]    ", Style::default().fg(Color::Cyan)),
            Span::raw("Toggle help"),
        ]),
        Line::from(""),
        Line::from(vec![Span::styled(
            "Data Sources:",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )]),
        Line::from(vec![
            Span::styled("  State  ", Style::default().fg(Color::Cyan)),
            Span::raw("FERROTENSOR_MONITOR_STATE_PATH"),
        ]),
        Line::from(vec![
            Span::styled("  Memory ", Style::default().fg(Color::Cyan)),
            Span::raw("FERROTENSOR_MONITOR_MEMORY_REPORT_PATH"),
        ]),
        Line::from(""),
    ];

    let popup_area = centered_rect(54, 55, area);
    f.render_widget(Clear, popup_area);
    let help = Paragraph::new(help_text).block(block);
    f.render_widget(help, popup_area);
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let popup_layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(popup_layout[1])[1]
}

fn format_duration(seconds: f64) -> String {
    let clamped = seconds.max(0.0);
    let mins = (clamped / 60.0) as u64;
    let secs = (clamped % 60.0) as u64;
    format!("{mins}:{secs:02}")
}

/// The current UTC time of day as `HH:MM UTC`. A system clock set before the Unix
/// epoch reads as `00:00 UTC`.
fn clock_label() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since_epoch| since_epoch.as_secs())
        .unwrap_or(0);
    format_utc_clock(secs)
}

/// Formats seconds since the Unix epoch as the UTC time of day, `HH:MM UTC`.
fn format_utc_clock(epoch_secs: u64) -> String {
    let minute_of_day = epoch_secs % 86_400 / 60;
    format!("{:02}:{:02} UTC", minute_of_day / 60, minute_of_day % 60)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use ferrotensor_trainer::checkpoint::TrainingState;
    use ratatui::backend::TestBackend;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "ferrotensor-monitor-test-{label}-{}-{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            if let Err(err) = std::fs::remove_dir_all(&self.path) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    eprintln!("cleanup {} failed: {err}", self.path.display());
                }
            }
        }
    }

    fn test_app(state_path: PathBuf) -> App {
        let mut app = App::new();
        app.state_path = state_path;
        app.memory_report_path = None;
        app
    }

    fn render_lines(app: &App, width: u16, height: u16) -> Vec<String> {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).expect("create test terminal");
        terminal.draw(|f| ui(f, app)).expect("draw frame");
        let buf = terminal.backend().buffer();
        (0..height)
            .map(|y| {
                let mut row = String::with_capacity(usize::from(width));
                for x in 0..width {
                    row.push_str(buf[(x, y)].symbol());
                }
                row
            })
            .collect()
    }

    fn find_line<'a>(lines: &'a [String], needle: &str) -> &'a str {
        lines
            .iter()
            .find(|line| line.contains(needle))
            .map(String::as_str)
            .unwrap_or_else(|| {
                panic!(
                    "expected rendered UI to contain {needle:?}, got:\n{}",
                    lines.join("\n")
                )
            })
    }

    #[test]
    fn utc_clock_formats_fixed_inputs() {
        assert_eq!(format_utc_clock(0), "00:00 UTC");
        assert_eq!(format_utc_clock(59), "00:00 UTC");
        assert_eq!(format_utc_clock(60), "00:01 UTC");
        assert_eq!(format_utc_clock(9 * 3600 + 5 * 60), "09:05 UTC");
        assert_eq!(format_utc_clock(86_399), "23:59 UTC");
        // 2026-11-17 12:01:31 UTC
        assert_eq!(format_utc_clock(1_794_916_891), "12:01 UTC");
        // The time of day repeats every 86,400 seconds.
        assert_eq!(format_utc_clock(86_400), "00:00 UTC");
        assert_eq!(
            format_utc_clock(3 * 86_400 + 13 * 3600 + 7 * 60),
            "13:07 UTC"
        );
    }

    #[test]
    fn unmeasured_ui_shows_not_measured_and_never_fabricates_gpu_or_metal() {
        let dir = TempDir::new("unmeasured");
        let mut app = test_app(dir.join("training_state.json"));

        for _ in 0..5 {
            app.on_tick();
        }

        assert_eq!(app.state_source, "no checkpoint");
        assert!(!app.is_training);
        assert!(app.gpu_usage.is_none());
        assert!(app.gpu_memory_gib.is_none());
        assert!(app.gpu_memory_peak_mib.is_none());
        assert!(app.loss_history.is_empty());
        assert!(app.accuracy_history.is_empty());
        assert_eq!(app.training_stats, TrainingStats::default());

        // Dashboard tab
        app.active_tab = CurrentTab::Dashboard;
        let dash_lines = render_lines(&app, 120, 32);
        let dash_text = dash_lines.join("\n");
        assert!(!dash_text.contains("Metal"), "found Metal:\n{dash_text}");
        assert!(!dash_text.contains("Apple"), "found Apple:\n{dash_text}");

        for label in ["GPU:   ", "Usage: ", "VRAM:  "] {
            let line = find_line(&dash_lines, label);
            let after_label = line.split_once(label).map_or("", |(_, rest)| rest);
            let field_val = after_label.split('│').next().unwrap_or("");
            assert!(
                field_val.contains("not measured"),
                "{label} should show not measured: {line}"
            );
            assert!(
                !field_val.chars().any(|c| c.is_ascii_digit()),
                "{label} must not contain fabricated digits: {line}"
            );
        }

        let footer = find_line(&dash_lines, "GPU mem:");
        assert!(
            footer.contains("GPU: not measured | GPU mem: not measured"),
            "footer must report unmeasured GPU metrics: {footer}"
        );

        // Training tab
        app.active_tab = CurrentTab::Training;
        let train_lines = render_lines(&app, 120, 32);
        let train_text = train_lines.join("\n");
        assert!(train_text.contains("no checkpoint"));
        assert!(!train_text.contains("simulated"));
        assert!(!train_text.contains("Metal"));

        for label in [
            "Step:       ",
            "Epoch:      ",
            "Best Loss:  ",
            "Batch Size: ",
            "LR:         ",
            "Modules:    ",
            "Task:       ",
            "Accuracy:   ",
            "Throughput: ",
            "ETA:        ",
        ] {
            let line = find_line(&train_lines, label);
            let after_label = line.split_once(label).map_or("", |(_, rest)| rest);
            let field_val = after_label.split('│').next().unwrap_or("");
            assert!(
                field_val.contains("not measured"),
                "{label} should show not measured: {line}"
            );
            assert!(
                !field_val.chars().any(|c| c.is_ascii_digit()),
                "{label} must not contain fabricated digits: {line}"
            );
        }

        // Chat tab
        app.active_tab = CurrentTab::Chat;
        let chat_text = render_lines(&app, 120, 32).join("\n");
        assert!(
            !chat_text.contains("Metal"),
            "found Metal in chat:\n{chat_text}"
        );
        assert!(
            !chat_text.contains("Ready for inference"),
            "chat must not claim fake loaded inference:\n{chat_text}"
        );

        // Models tab
        app.active_tab = CurrentTab::Models;
        let models_text = render_lines(&app, 120, 32).join("\n");
        assert!(!models_text.contains("Metal"));
        assert!(!models_text.contains("Llama-3-8B"));
        assert!(!models_text.contains("Ready"));
        assert!(models_text.contains("not measured"));
    }

    #[test]
    fn ticking_with_is_training_and_no_state_file_never_fabricates_metrics() {
        let dir = TempDir::new("no-sim-fallback");
        let mut app = test_app(dir.join("missing_training_state.json"));

        for _ in 0..25 {
            app.is_training = true;
            app.training_paused = false;
            app.on_tick();

            assert_eq!(app.state_source, "no checkpoint");
            assert!(!app.is_training);
            assert!(app.loss_history.is_empty());
            assert!(app.accuracy_history.is_empty());
            assert_eq!(app.training_stats, TrainingStats::default());
            assert!(app.gpu_usage.is_none());
            assert!(app.gpu_memory_gib.is_none());
            assert!(app.gpu_memory_peak_mib.is_none());
        }

        // Even if is_training is forced true before drawing with empty stats,
        // rendering must still show "not measured" and never fabricate numbers.
        app.is_training = true;
        app.active_tab = CurrentTab::Training;
        let lines = render_lines(&app, 160, 32);
        let footer = find_line(&lines, "TRAINING |");
        assert!(footer.contains("Step not measured"));
        assert!(footer.contains("Epoch not measured"));
        assert!(footer.contains("Loss: not measured"));
        assert!(footer.contains("Acc: not measured"));
        assert!(footer.contains("ETA: not measured"));
        assert!(footer.contains("Tok/s: not measured"));
        assert!(!footer.chars().any(|c| c.is_ascii_digit()));
    }

    #[test]
    fn real_training_state_loads_renders_accurately_and_deduplicates_steps() {
        let dir = TempDir::new("real-state");
        let state_path = dir.join("training_state.json");

        let mut state = TrainingState::new(100);
        state.step = 12;
        state.epoch = 2;
        state.best_loss = Some(1.4321);
        state.batch_size = 4;
        state.lr = 0.0002;
        state.train_modules = "lora".to_string();
        state.task = "sft".to_string();
        state.model_path = "/models/smollm2-135m".to_string();
        state.save(&state_path).expect("save training state");

        let mut app = test_app(state_path.clone());
        for _ in 0..5 {
            app.on_tick();
        }

        assert_eq!(app.state_source, "training_state.json");
        assert!(app.is_training);
        assert_eq!(app.training_stats.current_step, Some(12));
        assert_eq!(app.training_stats.total_steps, Some(100));
        assert_eq!(app.training_stats.epoch, Some(2));
        assert_eq!(app.training_stats.batch_size, Some(4));
        assert_eq!(app.training_stats.lr, Some(0.0002));
        assert_eq!(app.training_stats.train_modules.as_deref(), Some("lora"));
        assert_eq!(app.training_stats.task.as_deref(), Some("sft"));
        assert!(app.training_stats.accuracy.is_none());
        assert!(app.training_stats.eta_seconds.is_none());
        assert!(app.training_stats.tokens_per_sec.is_none());
        let recorded_loss = app.training_stats.best_loss.expect("best_loss present");
        assert!((recorded_loss - 1.4321).abs() < 1e-4);

        // Repeated ticks without advancing `step` must not duplicate points.
        assert_eq!(app.loss_history.len(), 1);
        assert_eq!(app.loss_history[0].0, 12.0);

        app.active_tab = CurrentTab::Training;
        let lines = render_lines(&app, 130, 32);
        let text = lines.join("\n");
        assert!(text.contains("training_state.json"));
        let field_val = |label: &str| -> String {
            let line = find_line(&lines, label);
            let after = line.split_once(label).map_or("", |(_, rest)| rest);
            after.split('│').next().unwrap_or("").trim().to_string()
        };
        assert_eq!(field_val("Step:       "), "12 / 100");
        assert_eq!(field_val("Epoch:      "), "2");
        assert_eq!(field_val("Best Loss:  "), "1.4321");
        assert_eq!(field_val("Batch Size: "), "4");
        assert_eq!(field_val("LR:         "), "0.0002");
        assert_eq!(field_val("Modules:    "), "lora");
        assert_eq!(field_val("Task:       "), "sft");
        assert_eq!(field_val("Accuracy:   "), "not measured");
        assert_eq!(field_val("Throughput: "), "not measured");
        assert_eq!(field_val("ETA:        "), "not measured");
        assert!(text.contains("12.0% (12/100)"));

        // Models tab should display the real model_path from training_state.json.
        app.active_tab = CurrentTab::Models;
        let models_text = render_lines(&app, 120, 32).join("\n");
        assert!(models_text.contains("/models/smollm2-135m"));
        assert!(models_text.contains("not measured"));

        // Advancing step appends exactly one new point even across multiple ticks.
        state.step = 13;
        state.best_loss = Some(1.25);
        state.save(&state_path).expect("save advanced state");
        for _ in 0..4 {
            app.on_tick();
        }
        assert_eq!(app.loss_history.len(), 2);
        assert_eq!(app.loss_history[1].0, 13.0);
        assert!((app.loss_history[1].1 - 1.25).abs() < 1e-4);

        // Transient truncated write keeps last good values until the file disappears.
        std::fs::write(&state_path, "{ truncated").expect("write truncated state");
        app.on_tick();
        assert_eq!(app.state_source, "training_state.json");
        assert_eq!(app.training_stats.current_step, Some(13));
        assert_eq!(app.loss_history.len(), 2);

        // Removing training_state.json resets both stats and loss history cleanly.
        std::fs::remove_file(&state_path).expect("remove training state");
        app.on_tick();
        assert_eq!(app.state_source, "no checkpoint");
        assert!(!app.is_training);
        assert!(app.loss_history.is_empty());
        assert_eq!(app.training_stats, TrainingStats::default());
        app.active_tab = CurrentTab::Training;
        let gone_lines = render_lines(&app, 130, 32);
        assert!(find_line(&gone_lines, "Step:       ").contains("not measured"));
        assert!(find_line(&gone_lines, "Best Loss:  ").contains("not measured"));

        // Restarting a run from an earlier step resets the loss history cleanly.
        state.step = 1;
        state.best_loss = Some(2.1);
        state.save(&state_path).expect("save restarted state");
        app.on_tick();
        assert_eq!(app.loss_history.len(), 1);
        assert_eq!(app.loss_history[0].0, 1.0);
    }

    #[test]
    fn reads_sibling_memory_report_and_recovers_when_absent_or_malformed() {
        let dir = TempDir::new("memory-report");
        let state_path = dir.join("training_state.json");
        let report_path = dir.join(MEMORY_REPORT_FILE_NAME);

        // Payload matching MemoryRecorder::to_json() output.
        let report_json = r#"{
  "note": "Counts the buffers Ferrotensor allocated through wgpu.",
  "sync_note": "The report waits for the GPU at each sample point.",
  "reports": [
    {
      "label": "after model load",
      "peak": { "live_bytes": 134217728, "logical_bytes": 134217728, "pool_slack_bytes": 0, "pool_idle_bytes": 0, "awaiting_gpu_bytes": 0, "categories": {}, "largest": [] },
      "overall_peak": { "live_bytes": 134217728, "logical_bytes": 134217728, "pool_slack_bytes": 0, "pool_idle_bytes": 0, "awaiting_gpu_bytes": 0, "categories": {}, "largest": [] },
      "live": { "live_bytes": 134217728, "logical_bytes": 134217728, "pool_slack_bytes": 0, "pool_idle_bytes": 0, "awaiting_gpu_bytes": 0, "categories": {}, "largest": [] },
      "peak_held_bytes": 134217728,
      "overall_peak_held_bytes": 134217728,
      "peak_awaiting_gpu_bytes": 0,
      "overall_peak_awaiting_gpu_bytes": 0,
      "peak_total_bytes": 134217728,
      "overall_peak_total_bytes": 134217728,
      "pool_cap_bytes": 1073741824
    },
    {
      "label": "optimizer step 1",
      "peak": { "live_bytes": 536870912, "logical_bytes": 536870912, "pool_slack_bytes": 0, "pool_idle_bytes": 0, "awaiting_gpu_bytes": 0, "categories": {}, "largest": [] },
      "overall_peak": { "live_bytes": 536870912, "logical_bytes": 536870912, "pool_slack_bytes": 0, "pool_idle_bytes": 0, "awaiting_gpu_bytes": 0, "categories": {}, "largest": [] },
      "live": { "live_bytes": 268435456, "logical_bytes": 268435456, "pool_slack_bytes": 0, "pool_idle_bytes": 0, "awaiting_gpu_bytes": 0, "categories": {}, "largest": [] },
      "peak_held_bytes": 536870912,
      "overall_peak_held_bytes": 536870912,
      "peak_awaiting_gpu_bytes": 0,
      "overall_peak_awaiting_gpu_bytes": 0,
      "peak_total_bytes": 536870912,
      "overall_peak_total_bytes": 536870912,
      "pool_cap_bytes": 1073741824
    }
  ]
}"#;
        std::fs::write(&report_path, report_json).expect("write memory_report.json");

        // Without training_state.json, a sibling memory_report.json is ignored so
        // an older run's report is never shown as live data.
        let mut app = test_app(state_path.clone());
        app.on_tick();
        assert!(app.gpu_memory_peak_mib.is_none());
        assert!(app.gpu_memory_gib.is_none());

        // Write training_state.json, then refresh report so report mtime >= state mtime.
        let mut state = TrainingState::new(10);
        state.step = 2;
        state.save(&state_path).expect("save training state");
        std::fs::write(&report_path, report_json).expect("rewrite memory_report.json");
        app.on_tick();

        assert!(app.gpu_usage.is_none());
        assert_eq!(app.gpu_memory_peak_mib, Some(512.0));
        assert_eq!(app.gpu_memory_gib, Some((0.5, None)));

        app.active_tab = CurrentTab::Dashboard;
        let lines = render_lines(&app, 140, 32);
        assert!(find_line(&lines, "GPU:   ").contains("not measured"));
        assert!(find_line(&lines, "Usage: ").contains("not measured"));
        assert!(
            find_line(&lines, "VRAM:  ").contains("512.0 MiB (0.50 GiB tracked peak, first steps)")
        );
        assert!(find_line(&lines, "TRAINING |").contains("Step 2/10"));
        assert!(!lines.join("\n").contains("Metal"));

        // Malformed JSON resets GPU metrics cleanly to "not measured".
        std::fs::write(&report_path, "{ malformed json").expect("write malformed report");
        app.on_tick();
        assert!(app.gpu_memory_gib.is_none());
        assert!(app.gpu_memory_peak_mib.is_none());
        let lines = render_lines(&app, 120, 32);
        assert!(find_line(&lines, "GPU:   ").contains("not measured"));
        assert!(find_line(&lines, "VRAM:  ").contains("not measured"));

        // Oversized (> 1 MiB) report is rejected without unbounded parsing.
        let huge = format!("{{\"reports\": [{}]}}", "0,".repeat(600_000));
        std::fs::write(&report_path, huge).expect("write oversized report");
        app.on_tick();
        assert!(app.gpu_memory_gib.is_none());

        // Empty reports array stays unmeasured.
        std::fs::write(&report_path, r#"{"reports": []}"#).expect("write empty reports");
        app.on_tick();
        assert!(app.gpu_memory_gib.is_none());

        // Absent report and state stay unmeasured.
        std::fs::remove_file(&report_path).expect("remove report");
        std::fs::remove_file(&state_path).expect("remove state");
        app.on_tick();
        assert!(!app.is_training);
        assert!(app.gpu_memory_gib.is_none());

        // Explicit memory_report_path override works independently of state_path
        // and renders compact peak memory in the idle footer.
        let custom_path = dir.join("custom_memory_report.json");
        std::fs::write(
            &custom_path,
            r#"{"reports": [{"label": "step 1", "overall_peak_total_bytes": 1073741824}]}"#,
        )
        .expect("write custom memory report");
        app.memory_report_path = Some(custom_path);
        app.on_tick();
        assert_eq!(app.gpu_memory_peak_mib, Some(1024.0));
        assert_eq!(app.gpu_memory_gib, Some((1.0, None)));
        let idle_lines = render_lines(&app, 140, 32);
        assert!(find_line(&idle_lines, "GPU mem:").contains("1024.0 MiB (1.00 GiB)"));
    }
}
