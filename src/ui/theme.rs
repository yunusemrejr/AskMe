//! Cyberpunk Neon Minimalist Dark Theme Tokens & GTK 3 Stylesheet.
//!
//! Palette discipline (honoring the owner's explicit cyberpunk neon dark look
//! with simplicity and high professional legibility):
//! - Obsidian Ground `#090B10` · Elevated Pane `#0E121B` · Surface `#151B28`
//! - Hairline Border `#232D42` · Alabaster Ink `#E8EFFA` · Steel Meta `#8998B4`
//! - Primary Signal: Electric Cyan `#00E5FF`
//! - Secondary Signal: Hyper Magenta `#FF2A85`
//! - Text Match Accent: Signal Amber `#FFB800`

/// Canonical RGB tuples `(0.0..=1.0)` shared between CSS and Cairo pixel rendering.
pub const BG_GROUND: (f64, f64, f64) = (0.035, 0.043, 0.063);
pub const BG_PANEL: (f64, f64, f64) = (0.055, 0.071, 0.106);
pub const BG_SURFACE: (f64, f64, f64) = (0.082, 0.106, 0.157);
pub const BORDER_DIM: (f64, f64, f64) = (0.137, 0.176, 0.259);
pub const INK_MAIN: (f64, f64, f64) = (0.918, 0.945, 0.985);
pub const INK_MUTED: (f64, f64, f64) = (0.722, 0.780, 0.875);
pub const NEON_CYAN: (f64, f64, f64) = (0.0, 0.898, 1.0);
pub const NEON_MAGENTA: (f64, f64, f64) = (1.0, 0.165, 0.522);
pub const NEON_AMBER: (f64, f64, f64) = (1.0, 0.722, 0.0);

/// Complete GTK 3 application stylesheet for AskMe.
pub const CYBERPUNK_CSS: &str = r#"
* {
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    outline-color: #00E5FF;
}

window, .askme-window {
    background-color: #090B10;
    color: #E8EFFA;
}

window.drag-active {
    border: 2px solid #FF2A85;
}

/* Minimal Header Bar */
.askme-topbar {
    background-color: #0C1018;
    border-bottom: 1px solid #1E273A;
    padding: 8px 14px;
}

.askme-brand {
    font-size: 16px;
    font-weight: 700;
    color: #E8EFFA;
    letter-spacing: 0.6px;
}

.askme-counter {
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 12px;
    color: #B0C0DA;
    padding: 2px 4px;
}

/* Command-Bar Search Input */
.askme-search-bar {
    background-color: #0B0E15;
    border-bottom: 1px solid #1B2335;
    padding: 10px 14px;
}

entry.askme-search {
    background-color: #111622;
    color: #F0F6FF;
    caret-color: #00E5FF;
    border: 1px solid #26334B;
    border-radius: 3px;
    padding: 9px 14px;
    font-size: 14px;
    box-shadow: none;
}

entry.askme-search:focus {
    border-color: #00E5FF;
    background-color: #131A29;
    box-shadow: 0 0 0 1px rgba(0, 229, 255, 0.25);
}

/* Buttons */
button.askme-btn {
    background-image: none;
    background-color: #131926;
    color: #CBD7EB;
    border: 1px solid #253149;
    border-radius: 2px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 600;
    box-shadow: none;
    text-shadow: none;
}

button.askme-btn:hover {
    background-color: #192235;
    border-color: #00E5FF;
    color: #00E5FF;
}

button.askme-btn:active {
    background-color: #0F2533;
}

button.askme-btn-danger {
    background-color: transparent;
    border-color: transparent;
    color: #9AA9C2;
}

button.askme-btn-danger:hover {
    background-color: #21121D;
    border-color: #FF2A85;
    color: #FF2A85;
}

button.askme-btn-accent {
    background-color: #0D2733;
    border-color: #00E5FF;
    color: #00E5FF;
}

button.askme-btn-accent:hover {
    background-color: #113849;
    color: #FFFFFF;
}

/* Filter Bar */
button.askme-filter {
    background-image: none;
    background-color: transparent;
    color: #9FB0CC;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 4px 9px;
    font-size: 12px;
    font-weight: 600;
    box-shadow: none;
}

button.askme-filter:hover {
    color: #E8EFFA;
    border-bottom-color: #364766;
}

button.askme-filter-active {
    background-color: transparent;
    color: #00E5FF;
    border: none;
    border-bottom: 2px solid #00E5FF;
}

/* Split Master / Inspector Workbench */
paned > separator {
    background-color: #1D2638;
    min-width: 1px;
    min-height: 1px;
}

.askme-left-pane {
    background-color: #0B0F17;
}

.askme-right-pane {
    background-color: #0D111A;
}

/* Result List */
list.askme-list {
    background-color: #0B0F17;
}

list.askme-list row {
    background-color: transparent;
    border-bottom: 1px solid #161D2C;
    padding: 9px 12px;
}

list.askme-list row:hover {
    background-color: #121826;
}

list.askme-list row:selected {
    background-color: #131F2E;
    border-left: 2px solid #00E5FF;
}

.askme-row-title {
    font-size: 13px;
    font-weight: 700;
    color: #EDF3FC;
}

.askme-row-loc {
    font-family: "JetBrainsMono-Regular", "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    color: #00E5FF;
}

.askme-row-score {
    font-family: "JetBrainsMono-Regular", "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    font-weight: 700;
    color: #FF2A85;
}

.askme-row-snippet {
    font-size: 12px;
    color: #B4C3DC;
}

/* Inspector Header & Text Reader */
.askme-inspector-head {
    background-color: #0F1420;
    border-bottom: 1px solid #1D273A;
    padding: 10px 14px;
}

.askme-inspector-title {
    font-size: 14px;
    font-weight: 700;
    color: #F0F6FF;
}

.askme-inspector-meta {
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 12px;
    color: #A4B4CE;
}

.askme-inspector-reason {
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 12px;
    color: #22E6FF;
}

textview.askme-reader, textview.askme-reader text {
    background-color: #0B0E16;
    color: #DCE5F4;
    font-size: 13px;
    caret-color: #00E5FF;
}

textview.askme-reader-code, textview.askme-reader-code text {
    font-family: "JetBrainsMono-Regular", "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12.5px;
}

/* Media Player Controls Bar */
.askme-media-bar {
    background-color: #0E131E;
    border-top: 1px solid #1E283B;
    padding: 8px 12px;
}

.askme-timecode {
    font-family: "JetBrainsMono-Regular", "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    font-weight: 700;
    color: #00E5FF;
}

/* Bottom Status Hairline */
.askme-statusbar {
    background-color: #080A0F;
    border-top: 1px solid #1A2233;
    padding: 5px 14px;
}

.askme-status-text {
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 11.5px;
    color: #A8B8D2;
}

/* Minimal Scrollbars */
scrollbar {
    background-color: #0B0E15;
    border: none;
}

scrollbar slider {
    background-color: #243047;
    border-radius: 2px;
    min-width: 6px;
    min-height: 24px;
}

scrollbar slider:hover {
    background-color: #00E5FF;
}
"#;
