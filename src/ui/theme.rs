//! Optical Pinpoint Bench theme tokens and dual-theme GTK 3 stylesheet.
//!
//! Default: **Studio Light** (Archival Light-Table).
//! Toggleable: **Studio Dark** (`D` shortcut or header toggle button).
//!
//! Styling strictly uses valid GTK 3 CSS (no `letter-spacing`, no fractional
//! `px`, constant border widths on selection/drag/hover to prevent jitter,
//! crisp `:focus` rings, `6px` paned grip, `8px` scrollbar).

/// RGB color tuple in `0.0..=1.0` shared by Cairo vector rendering and theme logic.
pub type Rgb = (f64, f64, f64);

/// Complete Cairo + UI color palette for one theme polarity.
#[derive(Clone, Copy, Debug)]
pub struct ThemePalette {
    pub dark: bool,
    pub ground: Rgb,
    pub elevated: Rgb,
    pub rail: Rgb,
    pub border: Rgb,
    pub border_strong: Rgb,
    pub ink: Rgb,
    pub ink_secondary: Rgb,
    pub ink_muted: Rgb,
    pub accent: Rgb,
    pub pinpoint: Rgb,
    pub amber: Rgb,
    pub amber_tint: Rgb,
    /// Neutral dark viewing matte behind rendered images/video frames so colors read true.
    pub matte: Rgb,
    /// Subtle cobalt tone for secondary detected objects/regions on the viewing matte.
    pub subtle_box: Rgb,
}

/// Studio Light — Archival Light-Table (default).
pub const LIGHT_PALETTE: ThemePalette = ThemePalette {
    dark: false,
    ground: (0.957, 0.965, 0.976),           // #F4F6F9
    elevated: (1.000, 1.000, 1.000),         // #FFFFFF
    rail: (0.925, 0.937, 0.957),             // #ECEFF4
    border: (0.843, 0.871, 0.910),           // #D7DEE8
    border_strong: (0.722, 0.769, 0.835),    // #B8C4D5
    ink: (0.075, 0.098, 0.141),              // #131924
    ink_secondary: (0.2745, 0.3176, 0.3922), // #465164
    ink_muted: (0.294, 0.333, 0.388),        // #4B5563 (7.1:1 on #F4F6F9/#FFFFFF)
    accent: (0.114, 0.306, 0.847),           // #1D4ED8
    pinpoint: (0.863, 0.149, 0.149),         // #DC2626
    amber: (0.851, 0.467, 0.024),            // #D97706
    amber_tint: (0.996, 0.953, 0.780),       // #FEF3C7
    matte: (0.067, 0.075, 0.094),            // #111318
    subtle_box: (0.376, 0.647, 0.980),       // #60A5FA
};

/// Studio Dark — toggleable precision darkroom bench.
pub const DARK_PALETTE: ThemePalette = ThemePalette {
    dark: true,
    ground: (0.078, 0.094, 0.125),        // #141820
    elevated: (0.106, 0.125, 0.169),      // #1B202B
    rail: (0.063, 0.078, 0.106),          // #10141B
    border: (0.169, 0.200, 0.267),        // #2B3344
    border_strong: (0.247, 0.294, 0.384), // #3F4B62
    ink: (0.933, 0.949, 0.969),           // #EEF2F7
    ink_secondary: (0.796, 0.835, 0.882), // #CBD5E1
    ink_muted: (0.706, 0.761, 0.839),     // #B4C2D6 (9.0:1 on #141820/#1B202B)
    accent: (0.376, 0.647, 0.980),        // #60A5FA
    pinpoint: (0.973, 0.443, 0.443),      // #F87171
    amber: (0.961, 0.620, 0.043),         // #F59E0B
    amber_tint: (0.259, 0.125, 0.024),    // #422006
    matte: (0.067, 0.075, 0.094),         // #111318
    subtle_box: (0.376, 0.647, 0.980),    // #60A5FA
};

/// Returns the active Cairo palette for the selected polarity.
#[inline]
pub fn palette(dark: bool) -> &'static ThemePalette {
    if dark {
        &DARK_PALETTE
    } else {
        &LIGHT_PALETTE
    }
}

/// Returns `(passage_bg_hex, term_fg_hex, term_bg_hex)` for `GtkTextTag` highlights.
pub fn reader_highlight_hex(dark: bool) -> (&'static str, &'static str, &'static str) {
    if dark {
        ("#272113", "#FCD34D", "#4A3107")
    } else {
        ("#FEF3C7", "#92400E", "#FDE68A")
    }
}

/// Builds the complete valid GTK 3 CSS stylesheet for Studio Light or Studio Dark.
pub fn build_css(dark: bool) -> String {
    let (
        ground,
        elevated,
        rail,
        surface,
        hover_row,
        border,
        border_strong,
        ink,
        ink_sec,
        ink_muted,
        ghost_ink,
        accent,
        accent_hover,
        accent_tint,
        accent_text,
        pinpoint,
        pinpoint_tint,
        scroll_thumb,
        focus_ring,
        code_bg,
    ) = if dark {
        (
            "#141820", // ground
            "#1B202B", // elevated
            "#10141B", // rail
            "#222938", // surface
            "#1F2634", // hover_row
            "#2B3344", // border
            "#3F4B62", // border_strong
            "#EEF2F7", // ink
            "#CBD5E1", // ink_sec
            "#B4C2D6", // ink_muted
            "#9AA8BC", // ghost_ink
            "#60A5FA", // accent
            "#93C5FD", // accent_hover
            "#1E3A5F", // accent_tint
            "#0D1524", // accent_text (on solid accent btn)
            "#F87171", // pinpoint
            "#3B1D24", // pinpoint_tint
            "#3A4559", // scroll_thumb
            "#60A5FA", // focus_ring
            "#12161E", // code_bg
        )
    } else {
        (
            "#F4F6F9", // ground
            "#FFFFFF", // elevated
            "#ECEFF4", // rail
            "#E5EAF1", // surface
            "#F0F4FA", // hover_row
            "#D7DEE8", // border
            "#B8C4D5", // border_strong
            "#131924", // ink
            "#465164", // ink_sec
            "#4B5563", // ink_muted
            "#556275", // ghost_ink
            "#1D4ED8", // accent
            "#1E40AF", // accent_hover
            "#DBEAFE", // accent_tint
            "#FFFFFF", // accent_text
            "#DC2626", // pinpoint
            "#FEE2E2", // pinpoint_tint
            "#B8C4D5", // scroll_thumb
            "#1D4ED8", // focus_ring
            "#F8FAFC", // code_bg
        )
    };

    format!(
        r#"
* {{
    font-family: "Archivo", "Nunito Sans", "Lato", sans-serif;
    outline-color: {focus_ring};
    outline-style: solid;
    outline-width: 0px;
}}

button:focus,
entry:focus,
list.askme-list row:focus {{
    outline-width: 2px;
    outline-offset: -2px;
    outline-color: {focus_ring};
}}

window, .askme-window {{
    background-color: {ground};
    color: {ink};
    border: 2px solid transparent;
}}

window.drag-active, .askme-window.drag-active {{
    border: 2px solid {pinpoint};
}}

/* Header Bar */
.askme-topbar {{
    background-color: {rail};
    border-bottom: 1px solid {border};
    padding: 8px 14px;
}}

.askme-brand {{
    font-size: 16px;
    font-weight: 700;
    color: {ink};
}}

.askme-counter {{
    font-size: 12px;
    color: {ink_muted};
    padding: 2px 4px;
}}

.askme-simd-tag {{
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    color: {ink_sec};
    background-color: {surface};
    border: 1px solid {border};
    border-radius: 4px;
    padding: 2px 6px;
}}

/* Elevated Omni-Search Bar & Sieve Filters */
.askme-search-bar {{
    background-color: {elevated};
    border-bottom: 1px solid {border};
    padding: 10px 14px;
}}

entry.askme-search {{
    background-color: {ground};
    color: {ink};
    caret-color: {accent};
    border: 1px solid {border_strong};
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 14px;
    box-shadow: none;
    min-height: 26px;
}}

entry.askme-search:focus {{
    background-color: {elevated};
    border: 1px solid {accent};
    box-shadow: inset 0 0 0 1px {accent};
}}

.askme-search-meta {{
    font-size: 12px;
    color: {ink_muted};
    padding: 2px 2px;
}}

/* Standard Buttons */
button.askme-btn {{
    background-image: none;
    background-color: {elevated};
    color: {ink_sec};
    border: 1px solid {border};
    border-radius: 5px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 600;
    box-shadow: none;
    text-shadow: none;
}}

button.askme-btn:hover {{
    background-color: {surface};
    border: 1px solid {border_strong};
    color: {ink};
}}

button.askme-btn:active {{
    background-color: {accent_tint};
    border: 1px solid {accent};
    color: {accent};
}}

button.askme-btn-accent {{
    background-color: {accent};
    border: 1px solid {accent};
    color: {accent_text};
}}

button.askme-btn-accent:hover {{
    background-color: {accent_hover};
    border: 1px solid {accent_hover};
    color: {accent_text};
}}

button.askme-btn-danger {{
    background-image: none;
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 5px 9px;
    font-size: 12px;
    font-weight: 500;
    color: {ghost_ink};
    box-shadow: none;
    text-shadow: none;
}}

button.askme-btn-danger:hover {{
    background-color: {pinpoint_tint};
    border: 1px solid transparent;
    color: {pinpoint};
}}

button.askme-btn-ghost {{
    background-image: none;
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 5px 9px;
    font-size: 12px;
    font-weight: 500;
    color: {ghost_ink};
    box-shadow: none;
    text-shadow: none;
}}

button.askme-btn-ghost:hover {{
    background-color: {surface};
    border: 1px solid transparent;
    color: {ink};
}}

button.askme-btn-ghost:active {{
    background-color: {accent_tint};
    border: 1px solid transparent;
    color: {accent};
}}

button.askme-btn-stepper {{
    background-image: none;
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 3px 6px;
    font-size: 12px;
    font-weight: 600;
    color: {ink_sec};
    box-shadow: none;
    text-shadow: none;
    min-height: 22px;
}}

button.askme-btn-stepper:hover {{
    background-color: {surface};
    border: 1px solid transparent;
    color: {ink};
}}

button.askme-btn-stepper:active {{
    background-color: {accent_tint};
    border: 1px solid transparent;
    color: {accent};
}}

/* Sieve Filter Buttons */
button.askme-filter {{
    background-image: none;
    background-color: transparent;
    color: {ink_sec};
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
    box-shadow: none;
    text-shadow: none;
}}

button.askme-filter:hover {{
    background-color: {surface};
    color: {ink};
}}

button.askme-filter-active {{
    background-color: {accent_tint};
    border: 1px solid {accent};
    color: {accent};
}}

/* Split Paned Workbench */
paned > separator {{
    background-color: {border};
    background-image: none;
    min-width: 6px;
    min-height: 6px;
}}

paned > separator:hover {{
    background-color: {accent};
}}

.askme-left-pane {{
    background-color: {rail};
}}

.askme-right-pane {{
    background-color: {ground};
}}

/* Flat Clickable Match List */
list.askme-list {{
    background-color: {rail};
    padding-bottom: 18px;
}}

list.askme-list row {{
    background-color: {elevated};
    border-bottom: 1px solid {border};
    border-left: 0;
    padding: 9px 12px;
}}

list.askme-list row:hover {{
    background-color: {hover_row};
}}

list.askme-list row:selected {{
    background-color: {accent_tint};
    border-left: 0;
}}

.askme-row-title {{
    font-size: 13px;
    font-weight: 700;
    color: {ink};
}}

.askme-row-loc {{
    font-size: 11px;
    font-weight: 600;
    color: {accent};
}}

.askme-row-score {{
    font-size: 11px;
    font-weight: 600;
    color: {ink_sec};
}}

.askme-row-snippet {{
    font-size: 12px;
    color: {ink_sec};
}}

/* Honest Empty Search State */
.askme-empty-search {{
    background-color: {rail};
    padding: 28px 24px;
}}

.askme-empty-title {{
    font-size: 14px;
    font-weight: 700;
    color: {ink};
}}

.askme-empty-sub {{
    font-size: 12px;
    color: {ink_muted};
}}

/* Inspector Header */
.askme-inspector-head {{
    background-color: {elevated};
    border-bottom: 1px solid {border};
    padding: 10px 14px;
}}

.askme-inspector-title {{
    font-size: 15px;
    font-weight: 700;
    color: {ink};
}}

.askme-inspector-meta {{
    font-size: 12px;
    font-weight: 600;
    color: {ink_sec};
}}

.askme-hit-count {{
    font-size: 12px;
    font-weight: 600;
    color: {ink_muted};
    padding: 0px 2px;
}}

/* Document / Code Text Reader */
textview.askme-reader,
textview.askme-reader text {{
    background-color: {elevated};
    color: {ink};
    font-size: 13px;
    caret-color: {accent};
}}

textview.askme-reader-code,
textview.askme-reader-code text {{
    background-color: {code_bg};
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
}}

.askme-minimap {{
    background-color: {rail};
    border-left: 1px solid {border};
}}

/* Media Controls Bar */
.askme-media-bar {{
    background-color: {elevated};
    border-top: 1px solid {border};
    padding: 8px 12px;
}}

.askme-timecode {{
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    font-weight: 700;
    color: {ink};
}}

/* Footer Bar */
.askme-statusbar {{
    background-color: {rail};
    border-top: 1px solid {border};
    padding: 6px 14px;
}}

.askme-status-text {{
    font-size: 11px;
    color: {ink_muted};
}}

.askme-status-hint {{
    font-size: 11px;
    color: {ink_sec};
}}

/* Clean 8px Scrollbars */
scrollbar {{
    background-color: transparent;
    border: none;
}}

.askme-left-pane scrollbar {{
    background-color: {rail};
    border-left: 1px solid {border};
}}

scrollbar trough {{
    background-color: transparent;
    border: none;
}}

scrollbar slider {{
    background-color: {scroll_thumb};
    border-radius: 4px;
    min-width: 8px;
    min-height: 28px;
}}

scrollbar slider:hover {{
    background-color: {accent};
}}
"#
    )
}
