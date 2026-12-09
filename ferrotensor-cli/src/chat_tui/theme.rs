//! Colours of the chat screen: the values of opencode's classic dark theme
//! (MIT licence, github.com/anomalyco/opencode, theme/assets/opencode.json):
//! near-black background, #141414 panels, a peach accent. One dark theme; on a
//! terminal with 256 or only 16 colours the nearest named colours stand in,
//! and with `NO_COLOR` set the screen uses no colour at all, only bold, dim
//! and reversed text.

use ratatui::style::{Color, Modifier, Style};

/// How many colours the terminal takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    /// 24-bit colour.
    True,
    /// The 256-colour palette.
    Ansi256,
    /// The 16 named colours.
    Ansi16,
    /// No colour: `NO_COLOR` is set, or the terminal is `dumb`.
    Mono,
}

impl ColorMode {
    /// The mode for these environment variables, read through `get`.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Self {
        if get("NO_COLOR").is_some_and(|v| !v.is_empty()) {
            return Self::Mono;
        }
        let term = get("TERM").unwrap_or_default();
        if term == "dumb" {
            return Self::Mono;
        }
        let colorterm = get("COLORTERM").unwrap_or_default().to_lowercase();
        if colorterm.contains("truecolor") || colorterm.contains("24bit") {
            Self::True
        } else if term.contains("256color") {
            Self::Ansi256
        } else {
            Self::Ansi16
        }
    }
}

/// The colours and styles the view uses.
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    /// How many colours this theme was made for.
    pub mode: ColorMode,
    background: Color,
    panel: Color,
    selected: Color,
    text: Color,
    muted: Color,
    accent: Color,
    error: Color,
    code: Color,
}

impl Theme {
    /// The theme for the terminal this process runs in.
    pub fn detect() -> Self {
        Self::new(ColorMode::from_env(|name| std::env::var(name).ok()))
    }

    /// The theme for `mode`.
    pub fn new(mode: ColorMode) -> Self {
        match mode {
            ColorMode::True => Self {
                mode,
                background: Color::Rgb(0x0a, 0x0a, 0x0a),
                panel: Color::Rgb(0x14, 0x14, 0x14),
                selected: Color::Rgb(0x1e, 0x1e, 0x1e),
                text: Color::Rgb(0xee, 0xee, 0xee),
                muted: Color::Rgb(0x80, 0x80, 0x80),
                accent: Color::Rgb(0xfa, 0xb2, 0x83),
                error: Color::Rgb(0xe0, 0x6c, 0x75),
                code: Color::Rgb(0x7f, 0xd8, 0x8f),
            },
            ColorMode::Ansi256 => Self {
                mode,
                background: Color::Indexed(232),
                panel: Color::Indexed(234),
                selected: Color::Indexed(236),
                text: Color::Indexed(255),
                muted: Color::Indexed(244),
                accent: Color::Indexed(216),
                error: Color::Indexed(168),
                code: Color::Indexed(114),
            },
            // The terminal's own colours: no background is painted, so a
            // light terminal stays readable.
            ColorMode::Ansi16 => Self {
                mode,
                background: Color::Reset,
                panel: Color::Reset,
                selected: Color::Reset,
                text: Color::Reset,
                muted: Color::DarkGray,
                accent: Color::Yellow,
                error: Color::Red,
                code: Color::Cyan,
            },
            ColorMode::Mono => Self {
                mode,
                background: Color::Reset,
                panel: Color::Reset,
                selected: Color::Reset,
                text: Color::Reset,
                muted: Color::Reset,
                accent: Color::Reset,
                error: Color::Reset,
                code: Color::Reset,
            },
        }
    }

    fn mono(&self) -> bool {
        self.mode == ColorMode::Mono
    }

    /// Whether this theme paints a background of its own.
    pub fn paints_background(&self) -> bool {
        matches!(self.mode, ColorMode::True | ColorMode::Ansi256)
    }

    /// Plain text on the screen background.
    pub fn base(&self) -> Style {
        Style::new().fg(self.text).bg(self.background)
    }

    /// Plain text on a raised panel (the user's messages, the input box).
    pub fn panel(&self) -> Style {
        Style::new().fg(self.text).bg(self.panel)
    }

    /// Less important text.
    pub fn muted(&self) -> Style {
        let style = Style::new().fg(self.muted).bg(self.background);
        if self.mono() {
            style.add_modifier(Modifier::DIM)
        } else {
            style
        }
    }

    /// Less important text on a panel.
    pub fn muted_panel(&self) -> Style {
        let style = Style::new().fg(self.muted).bg(self.panel);
        if self.mono() {
            style.add_modifier(Modifier::DIM)
        } else {
            style
        }
    }

    /// The warm accent: bars, the name, the cursor.
    pub fn accent(&self) -> Style {
        Style::new()
            .fg(self.accent)
            .bg(self.background)
            .add_modifier(Modifier::BOLD)
    }

    /// The accent on a panel.
    pub fn accent_panel(&self) -> Style {
        Style::new()
            .fg(self.accent)
            .bg(self.panel)
            .add_modifier(Modifier::BOLD)
    }

    /// A failed turn.
    pub fn error(&self) -> Style {
        Style::new()
            .fg(self.error)
            .bg(self.background)
            .add_modifier(Modifier::BOLD)
    }

    /// Bold text.
    pub fn bold(&self) -> Style {
        self.base().add_modifier(Modifier::BOLD)
    }

    /// Code in a reply.
    pub fn code(&self) -> Style {
        Style::new().fg(self.code).bg(self.background)
    }

    /// The highlighted row of the command popup.
    pub fn selected(&self) -> Style {
        let style = Style::new()
            .fg(self.accent)
            .bg(if self.paints_background() {
                self.selected
            } else {
                Color::Reset
            })
            .add_modifier(Modifier::BOLD);
        if self.paints_background() {
            style
        } else {
            style.add_modifier(Modifier::REVERSED)
        }
    }

    /// A row of the command popup that is not highlighted.
    pub fn popup(&self) -> Style {
        Style::new().fg(self.text).bg(self.panel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn mode(vars: &[(&str, &str)]) -> ColorMode {
        let vars: HashMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        ColorMode::from_env(|name| vars.get(name).cloned())
    }

    #[test]
    fn the_environment_picks_the_color_mode() {
        assert_eq!(
            mode(&[("COLORTERM", "truecolor"), ("TERM", "xterm-256color")]),
            ColorMode::True
        );
        assert_eq!(mode(&[("COLORTERM", "24bit")]), ColorMode::True);
        assert_eq!(mode(&[("TERM", "xterm-256color")]), ColorMode::Ansi256);
        assert_eq!(mode(&[("TERM", "xterm")]), ColorMode::Ansi16);
        assert_eq!(mode(&[("TERM", "linux")]), ColorMode::Ansi16);
        assert_eq!(mode(&[]), ColorMode::Ansi16);
        assert_eq!(mode(&[("TERM", "dumb")]), ColorMode::Mono);
    }

    #[test]
    fn no_color_wins_when_it_is_not_empty() {
        let truecolor = [("COLORTERM", "truecolor")];
        assert_eq!(mode(&[("NO_COLOR", "1"), truecolor[0]]), ColorMode::Mono);
        assert_eq!(mode(&[("NO_COLOR", ""), truecolor[0]]), ColorMode::True);
    }

    #[test]
    fn only_the_richer_themes_paint_a_background() {
        assert!(Theme::new(ColorMode::True).paints_background());
        assert!(Theme::new(ColorMode::Ansi256).paints_background());
        assert!(!Theme::new(ColorMode::Ansi16).paints_background());
        assert!(!Theme::new(ColorMode::Mono).paints_background());
    }

    #[test]
    fn the_mono_theme_has_no_color_in_any_style() {
        let theme = Theme::new(ColorMode::Mono);
        for style in [
            theme.base(),
            theme.panel(),
            theme.muted(),
            theme.muted_panel(),
            theme.accent(),
            theme.accent_panel(),
            theme.error(),
            theme.bold(),
            theme.code(),
            theme.selected(),
            theme.popup(),
        ] {
            assert_eq!(style.fg, Some(Color::Reset));
            assert_eq!(style.bg, Some(Color::Reset));
        }
    }

    #[test]
    fn the_16_color_theme_uses_only_named_colors() {
        let theme = Theme::new(ColorMode::Ansi16);
        for style in [theme.muted(), theme.accent(), theme.error(), theme.code()] {
            let named = |c: Option<Color>| {
                matches!(
                    c,
                    Some(Color::Reset | Color::DarkGray | Color::Yellow | Color::Red | Color::Cyan)
                )
            };
            assert!(named(style.fg) && named(style.bg), "{style:?}");
        }
    }
}
