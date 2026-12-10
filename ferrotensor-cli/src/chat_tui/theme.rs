//! Colours of the chat screen: the values of a well known dark terminal theme
//! (MIT licence): near-black background, #141414 panels, a blue accent for the
//! user and a warm one for the tuned model. One dark theme; on a
//! terminal with 256 or only 16 colours the nearest named colours stand in,
//! and with `NO_COLOR` set the screen uses no colour at all, only bold, dim
//! and reversed text.

use ratatui::style::{Color, Modifier, Style};
use std::ffi::OsString;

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
    pub fn from_env(get: impl Fn(&str) -> Option<OsString>) -> Self {
        // A value that is not Unicode still counts as set: the names are
        // looked up with `var_os`, and the text is compared as lossy UTF-8.
        if get("NO_COLOR").is_some_and(|v| !v.is_empty()) {
            return Self::Mono;
        }
        let term = get("TERM")
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        if term == "dumb" {
            return Self::Mono;
        }
        let colorterm = get("COLORTERM")
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        // Windows Terminal sets no COLORTERM, but it sets WT_SESSION and draws
        // 24-bit colour.
        let windows_terminal = get("WT_SESSION").is_some_and(|v| !v.is_empty());
        if colorterm.contains("truecolor") || colorterm.contains("24bit") || windows_terminal {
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
    prompt: Color,
    selected: Color,
    text: Color,
    muted: Color,
    accent: Color,
    tuned: Color,
    error: Color,
    warning: Color,
    code: Color,
}

impl Theme {
    /// The theme for the terminal this process runs in.
    pub fn detect() -> Self {
        Self::new(ColorMode::from_env(|name| std::env::var_os(name)))
    }

    /// The theme for `mode`.
    pub fn new(mode: ColorMode) -> Self {
        match mode {
            ColorMode::True => Self {
                mode,
                background: Color::Rgb(0x08, 0x08, 0x08),
                panel: Color::Rgb(0x14, 0x14, 0x14),
                prompt: Color::Rgb(0x0f, 0x0f, 0x0f),
                selected: Color::Rgb(0x20, 0x20, 0x20),
                text: Color::Rgb(0xff, 0xff, 0xff),
                muted: Color::Rgb(0x80, 0x80, 0x80),
                accent: Color::Rgb(0x76, 0x99, 0xfe),
                tuned: Color::Rgb(0xec, 0xb0, 0x81),
                error: Color::Rgb(0xef, 0x6c, 0x6c),
                warning: Color::Rgb(0xf5, 0xa7, 0x42),
                code: Color::Rgb(0x9e, 0xe7, 0x7a),
            },
            ColorMode::Ansi256 => Self {
                mode,
                background: Color::Indexed(232),
                panel: Color::Indexed(234),
                prompt: Color::Indexed(233),
                selected: Color::Indexed(236),
                text: Color::Indexed(255),
                muted: Color::Indexed(244),
                accent: Color::Indexed(111),
                tuned: Color::Indexed(216),
                error: Color::Indexed(203),
                warning: Color::Indexed(214),
                code: Color::Indexed(150),
            },
            // The terminal's own colours: no background is painted, so a
            // light terminal stays readable.
            ColorMode::Ansi16 => Self {
                mode,
                background: Color::Reset,
                panel: Color::Reset,
                prompt: Color::Reset,
                selected: Color::Reset,
                text: Color::Reset,
                muted: Color::DarkGray,
                accent: Color::Blue,
                tuned: Color::Yellow,
                error: Color::Red,
                warning: Color::Yellow,
                code: Color::Green,
            },
            ColorMode::Mono => Self {
                mode,
                background: Color::Reset,
                panel: Color::Reset,
                prompt: Color::Reset,
                selected: Color::Reset,
                text: Color::Reset,
                muted: Color::Reset,
                accent: Color::Reset,
                tuned: Color::Reset,
                error: Color::Reset,
                warning: Color::Reset,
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

    fn dim(&self, style: Style) -> Style {
        if self.mono() {
            style.add_modifier(Modifier::DIM)
        } else {
            style
        }
    }

    /// Plain text on the screen background.
    pub fn base(&self) -> Style {
        Style::new().fg(self.text).bg(self.background)
    }

    /// Plain text on a raised panel (the user's messages, the lists).
    pub fn panel(&self) -> Style {
        Style::new().fg(self.text).bg(self.panel)
    }

    /// Plain text in the input box, a little darker than a panel.
    pub fn prompt(&self) -> Style {
        Style::new().fg(self.text).bg(self.prompt)
    }

    /// Less important text.
    pub fn muted(&self) -> Style {
        self.dim(Style::new().fg(self.muted).bg(self.background))
    }

    /// Less important text on a panel.
    pub fn muted_panel(&self) -> Style {
        self.dim(Style::new().fg(self.muted).bg(self.panel))
    }

    /// Less important text in the input box.
    pub fn muted_prompt(&self) -> Style {
        self.dim(Style::new().fg(self.muted).bg(self.prompt))
    }

    /// The bar of the user's messages and the streaming cursor.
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

    /// The accent in the input box.
    pub fn accent_prompt(&self) -> Style {
        Style::new()
            .fg(self.accent)
            .bg(self.prompt)
            .add_modifier(Modifier::BOLD)
    }

    /// The warm colour of the model with the adapter in `/compare`.
    pub fn tuned(&self) -> Style {
        Style::new()
            .fg(self.tuned)
            .bg(self.background)
            .add_modifier(Modifier::BOLD)
    }

    /// A failed turn.
    pub fn error(&self) -> Style {
        Style::new()
            .fg(self.error)
            .bg(self.background)
            .add_modifier(Modifier::BOLD)
    }

    /// A warning: a first Esc waiting for the second, a full context.
    pub fn warning(&self) -> Style {
        Style::new()
            .fg(self.warning)
            .bg(self.background)
            .add_modifier(Modifier::BOLD)
    }

    /// A failed turn, in the input box.
    pub fn error_prompt(&self) -> Style {
        Style::new()
            .fg(self.error)
            .bg(self.prompt)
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

    /// The highlighted row of a list.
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

    /// A row of a list that is not highlighted.
    pub fn popup(&self) -> Style {
        Style::new().fg(self.text).bg(self.panel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn mode(vars: &[(&str, &str)]) -> ColorMode {
        let vars: HashMap<String, OsString> = vars
            .iter()
            .map(|(k, v)| ((*k).to_string(), OsString::from(v)))
            .collect();
        ColorMode::from_env(|name| vars.get(name).cloned())
    }

    /// A value that is not Unicode is still a value: `NO_COLOR` set to one
    /// turns the colours off, and an unreadable `TERM` is no 256-colour one.
    #[cfg(unix)]
    #[test]
    fn a_value_that_is_not_unicode_still_counts() {
        use std::os::unix::ffi::OsStringExt as _;
        let not_unicode = OsString::from_vec(vec![0x66, 0xff, 0x6f]);
        let with = |name: &'static str| {
            let value = not_unicode.clone();
            ColorMode::from_env(move |asked| (asked == name).then(|| value.clone()))
        };
        assert_eq!(with("NO_COLOR"), ColorMode::Mono);
        assert_eq!(with("TERM"), ColorMode::Ansi16);
        assert_eq!(with("COLORTERM"), ColorMode::Ansi16);
    }

    #[test]
    fn the_environment_picks_the_color_mode() {
        assert_eq!(
            mode(&[("COLORTERM", "truecolor"), ("TERM", "xterm-256color")]),
            ColorMode::True
        );
        assert_eq!(mode(&[("COLORTERM", "24bit")]), ColorMode::True);
        assert_eq!(
            mode(&[("WT_SESSION", "0c5ba2f1-3d0e-4a9b-8c1f-5e6d7a8b9c0d")]),
            ColorMode::True
        );
        assert_eq!(mode(&[("WT_SESSION", "")]), ColorMode::Ansi16);
        // NO_COLOR and a dumb terminal still win.
        assert_eq!(
            mode(&[("WT_SESSION", "x"), ("NO_COLOR", "1")]),
            ColorMode::Mono
        );
        assert_eq!(
            mode(&[("WT_SESSION", "x"), ("TERM", "dumb")]),
            ColorMode::Mono
        );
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
            theme.accent_prompt(),
            theme.prompt(),
            theme.muted_prompt(),
            theme.tuned(),
            theme.warning(),
            theme.error_prompt(),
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
        for style in [
            theme.muted(),
            theme.accent(),
            theme.tuned(),
            theme.warning(),
            theme.error(),
            theme.code(),
        ] {
            let named = |c: Option<Color>| {
                matches!(
                    c,
                    Some(
                        Color::Reset
                            | Color::DarkGray
                            | Color::Yellow
                            | Color::Red
                            | Color::Blue
                            | Color::Green
                    )
                )
            };
            assert!(named(style.fg) && named(style.bg), "{style:?}");
        }
    }
}
