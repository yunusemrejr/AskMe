//! Native Linux GTK 3 Optical Pinpoint Bench GUI for AskMe.
//!
//! Features:
//! - Studio Light (Archival Light-Table) default + toggleable Studio Dark (`D` or header button)
//! - Flat individually clickable multi-match result stream from `AskMeIndex::search_matches`
//! - Asynchronous preview decoding guarded by monotonic `preview_gen` (zero main-thread stalls)
//! - Precision optical bounding-box overlay for query-matched hits & 2× Optical Loupe Zoom inset
//! - Multi-match clickable pin scrubber (video & audio) + 24px Document Match Minimap
//! - Full keyboard navigation, CapsLock-safe shortcuts, leak-free CSS theme switching & teardown

#![allow(unsafe_code)]

pub(crate) mod ffi;
pub(crate) mod pixel;
pub(crate) mod theme;

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_uint};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::ptr;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use crate::index::store::{default_index_path, load_index, save_index};
use crate::index::{AskMeIndex, SearchMatch};
use crate::index::sync::{Catalog, SyncReport};
use crate::ingest::media::decode_image_preview;
use crate::ingest::{format_timestamp, IngestProgress};
use crate::media::{
    load_document_visual_bgra, load_still_frame_bgra_exact, BgraFrame, MediaPlayer,
};
use crate::ml::{AskMeEncoder, Modality};
use crate::objects::position_bucket;
use crate::ui::ffi::*;
use crate::ui::pixel::{
    draw_doc_minimap, draw_drop_stage, draw_mascot, draw_modality_glyph, draw_pinpoint_overlays,
    draw_thumbnail_tile, draw_timeline_canvas, hit_test_minimap_match, hit_test_overlay_box,
    hit_test_timeline_pin, minimap_y_to_frac, timeline_x_to_sec, MascotState, OverlayBox,
};
use crate::ui::theme::{build_css, palette, reader_highlight_hex, ThemePalette};

extern "C" {
    fn gtk_scrolled_window_set_overlay_scrolling(
        sw: *mut GtkScrolledWindow,
        overlay_scrolling: gboolean,
    );
}

const PREVIEW_CACHE_MAX: usize = 24;
const SYNC_PREVIEW_MAX_BYTES: u64 = 6 * 1024 * 1024;
const MAX_ROW_FRESH_DECODES: usize = 8;

/// Optional startup configuration for launching the GUI.
/// Kept backward compatible with `src/main.rs`.
#[derive(Clone, Debug, Default)]
pub struct GuiOptions {
    /// Files or folders passed on the command line to ingest immediately.
    pub initial_paths: Vec<PathBuf>,
    /// Optional custom index file path.
    pub index_path: Option<PathBuf>,
    /// Optional initial search query pre-populated on startup.
    pub initial_query: Option<String>,
    /// Optional initial result row to select immediately after search.
    pub initial_select: Option<usize>,
    /// Window width override (default `1280`).
    pub width: Option<i32>,
    /// Window height override (default `800`).
    pub height: Option<i32>,
    /// Start muted (useful for automated screenshot verification).
    pub start_muted: bool,
}

/// The index as the window uses it: shared with the worker thread, so a job can start
/// from its content without blocking the window. Changing it copies only while shared.
struct SharedIndex(Arc<AskMeIndex>);

impl std::ops::Deref for SharedIndex {
    type Target = AskMeIndex;
    fn deref(&self) -> &AskMeIndex {
        &self.0
    }
}

impl std::ops::DerefMut for SharedIndex {
    fn deref_mut(&mut self) -> &mut AskMeIndex {
        Arc::make_mut(&mut self.0)
    }
}

/// A change to the index. Jobs run one at a time on a worker thread.
enum IndexJob {
    /// Add files and folders.
    Add(Vec<PathBuf>),
    /// Look for new, changed, and deleted files in everything added earlier.
    Sync,
    /// Take one file out of the index.
    Remove(PathBuf),
}

/// Outcome of an [`IndexJob`], drained safely on the GTK main thread.
struct IngestDone {
    /// The ready-to-search index, or `None` if nothing changed.
    index: Option<AskMeIndex>,
    catalog: Catalog,
    report: SyncReport,
    save_error: Option<String>,
}

/// Kind of asynchronous preview decode request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreviewKind {
    Image,
    DocumentVisual,
    VideoStill,
}

/// Completed background preview frame tagged with its monotonic `preview_gen` and cache key.
struct PreviewResult {
    gen: u64,
    key: String,
    kind: PreviewKind,
    frame: Option<BgraFrame>,
}

/// Owned per-row drawing payload freed cleanly via GLib `destroy_data`.
struct RowGlyphData {
    modality: Modality,
    dark_flag: Rc<Cell<bool>>,
    thumb: Option<BgraFrame>,
}

extern "C" fn drop_row_glyph_data(data: gpointer, _closure: gpointer) {
    if !data.is_null() {
        // SAFETY: allocated with `Box::into_raw(Box::new(RowGlyphData { .. }))`.
        unsafe { drop(Box::from_raw(data as *mut RowGlyphData)) };
    }
}

/// All live GUI state owned exclusively on the GTK main thread.
struct AppState {
    encoder: Arc<AskMeEncoder>,
    index: SharedIndex,
    index_path: PathBuf,
    matches: Vec<SearchMatch>,
    selected_idx: Option<usize>,
    modality_filter: Option<Modality>,
    modality_counts: [usize; 6],
    total_files_matched: usize,
    last_elapsed_us: u64,
    doc_show_text: bool,

    // Active visual overlay state
    player: MediaPlayer,
    static_image: Option<BgraFrame>,
    overlay_boxes: Vec<OverlayBox>,
    focused_box_idx: Option<usize>,
    last_visual_rect: (f64, f64, f64, f64),
    preview_loading: bool,

    // Bounded in-memory LRU preview cache (keyed by source, visual_ref, timestamp_ms)
    preview_cache: HashMap<String, BgraFrame>,
    preview_cache_order: VecDeque<String>,
    sync_initial_preview: bool,

    // Async preview generation guard
    preview_gen: u64,
    preview_done: Arc<Mutex<Option<PreviewResult>>>,

    // Theme & lifecycle
    dark_mode: bool,
    dark_flag: Rc<Cell<bool>>,
    installed_css: InstalledCss,
    timeout_id: guint,
    suppress_row_select: bool,
    tick: u64,
    drag_hover: bool,
    search_pulse_until: u64,
    ingesting: bool,
    ingest_progress: Option<Arc<IngestProgress>>,
    ingest_done: Arc<Mutex<Option<IngestDone>>>,
    job_queue: VecDeque<IndexJob>,
    /// Number of files that changed on disk since the last sync, once checked.
    pending_changes: Arc<Mutex<Option<usize>>>,
    pending_initial_query: Option<String>,
    pending_initial_select: Option<usize>,

    // GTK widgets
    window: *mut GtkWidget,
    mascot_canvas: *mut GtkWidget,
    counter_lbl: *mut GtkWidget,
    add_files_btn: *mut GtkWidget,
    clear_btn: *mut GtkWidget,
    sync_btn: *mut GtkWidget,
    remove_btn: *mut GtkWidget,
    theme_btn: *mut GtkWidget,
    search_bar: *mut GtkWidget,
    search_entry: *mut GtkWidget,
    filter_row: *mut GtkWidget,
    search_meta_lbl: *mut GtkWidget,
    filter_btns: Vec<(Option<Modality>, *mut GtkWidget)>,
    main_stack: *mut GtkWidget,
    drop_canvas: *mut GtkWidget,
    left_stack: *mut GtkWidget,
    result_list: *mut GtkWidget,
    empty_title_lbl: *mut GtkWidget,
    empty_sub_lbl: *mut GtkWidget,
    inspector_title: *mut GtkWidget,
    inspector_meta: *mut GtkWidget,
    doc_toggle_btn: *mut GtkWidget,
    hit_nav_box: *mut GtkWidget,
    hit_count_lbl: *mut GtkWidget,
    preview_stack: *mut GtkWidget,
    text_scroll: *mut GtkWidget,
    text_view: *mut GtkWidget,
    text_buf: *mut GtkTextBuffer,
    tag_passage: *mut GtkTextTag,
    tag_term: *mut GtkTextTag,
    doc_minimap: *mut GtkWidget,
    visual_canvas: *mut GtkWidget,
    timeline_canvas: *mut GtkWidget,
    audio_hero_canvas: *mut GtkWidget,
    media_bar: *mut GtkWidget,
    play_btn: *mut GtkWidget,
    mute_btn: *mut GtkWidget,
    time_lbl: *mut GtkWidget,
    status_lbl: *mut GtkWidget,
    shortcut_lbl: *mut GtkWidget,
}

const FILTER_LABELS: [&str; 6] = ["All", "Docs", "Code", "Image", "Audio", "Video"];
const FILTER_DEFS: [Option<Modality>; 6] = [
    None,
    Some(Modality::Document),
    Some(Modality::Code),
    Some(Modality::Image),
    Some(Modality::Audio),
    Some(Modality::Video),
];

const SYNC_TOOLTIP: &str = "Read new and changed files in your folders, and drop deleted ones (F5)";

/// Launches AskMe's native Linux GTK 3 Optical Pinpoint Bench application.
pub fn run_gui(opts: GuiOptions) {
    let start_dark = std::env::args().any(|a| a == "--dark");

    // SAFETY: called once on the main thread before any other GTK call.
    unsafe {
        gtk_init(ptr::null_mut(), ptr::null_mut());
    }
    let installed_css = InstalledCss::install(&build_css(start_dark));

    let encoder = Arc::new(AskMeEncoder::new());
    let index_path = opts.index_path.unwrap_or_else(default_index_path);
    let index = load_index(&index_path).unwrap_or_else(|_| AskMeIndex::new());

    let mut player = MediaPlayer::new();
    player.muted = opts.start_muted;

    let window = unsafe { gtk_window_new(GTK_WINDOW_TOPLEVEL) };
    let title_c = cstr("AskMe — Optical Pinpoint Bench");
    unsafe {
        gtk_window_set_title(window as *mut GtkWindow, title_c.as_ptr());
        gtk_window_set_default_size(
            window as *mut GtkWindow,
            opts.width.unwrap_or(1280),
            opts.height.unwrap_or(800),
        );
        gtk_widget_set_size_request(window, 920, 600);
        gtk_widget_add_events(window, GDK_KEY_PRESS_MASK);

        // Dynamic icon path: $HOME/.local/share/icons/... or ./assets/askme.svg
        let mut icon_candidates = Vec::with_capacity(2);
        if let Ok(home) = std::env::var("HOME") {
            icon_candidates.push(
                PathBuf::from(home).join(".local/share/icons/hicolor/scalable/apps/askme.svg"),
            );
        }
        icon_candidates.push(PathBuf::from("assets/askme.svg"));
        for candidate in icon_candidates {
            if candidate.is_file() {
                if let Some(s) = candidate.to_str() {
                    let ic = cstr(s);
                    let _ = gtk_window_set_icon_from_file(
                        window as *mut GtkWindow,
                        ic.as_ptr(),
                        ptr::null_mut(),
                    );
                }
                break;
            }
        }
    }
    add_class(window, "askme-window");

    let root = unsafe { gtk_box_new(GTK_ORIENTATION_VERTICAL, 0) };
    unsafe { gtk_container_add(window as *mut GtkContainer, root) };

    // --- 1. Header Bar ---
    let topbar = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10) };
    add_class(topbar, "askme-topbar");

    let mascot_canvas = unsafe { gtk_drawing_area_new() };
    unsafe { gtk_widget_set_size_request(mascot_canvas, 36, 32) };

    let brand_lbl = unsafe { gtk_label_new(cstr("AskMe").as_ptr()) };
    add_class(brand_lbl, "askme-brand");

    let counter_lbl = unsafe { gtk_label_new(cstr("0 files").as_ptr()) };
    add_class(counter_lbl, "askme-counter");

    let add_files_btn = unsafe { gtk_button_new_with_label(cstr("+ Files").as_ptr()) };
    add_class(add_files_btn, "askme-btn");
    add_class(add_files_btn, "askme-btn-accent");
    unsafe { gtk_widget_set_tooltip_text(add_files_btn, cstr("Add files (Ctrl+O)").as_ptr()) };

    let add_folder_btn = unsafe { gtk_button_new_with_label(cstr("+ Folder").as_ptr()) };
    add_class(add_folder_btn, "askme-btn");
    unsafe {
        gtk_widget_set_tooltip_text(
            add_folder_btn,
            cstr("Add folder recursively (Ctrl+Shift+O)").as_ptr(),
        )
    };

    let sync_btn = unsafe { gtk_button_new_with_label(cstr("Sync").as_ptr()) };
    add_class(sync_btn, "askme-btn");
    unsafe { gtk_widget_set_tooltip_text(sync_btn, cstr(SYNC_TOOLTIP).as_ptr()) };

    let clear_btn = unsafe { gtk_button_new_with_label(cstr("Clear").as_ptr()) };
    add_class(clear_btn, "askme-btn-danger");

    let theme_btn =
        unsafe { gtk_button_new_with_label(cstr(if start_dark { "Light" } else { "Dark" }).as_ptr()) };
    add_class(theme_btn, "askme-btn-ghost");
    unsafe {
        gtk_widget_set_margin_start(theme_btn, 8);
        gtk_widget_set_tooltip_text(theme_btn, cstr("Toggle Studio Light / Dark (D)").as_ptr())
    };

    unsafe {
        gtk_box_pack_start(topbar as *mut GtkBox, mascot_canvas, FALSE, FALSE, 0);
        gtk_box_pack_start(topbar as *mut GtkBox, brand_lbl, FALSE, FALSE, 2);
        gtk_box_pack_start(topbar as *mut GtkBox, counter_lbl, FALSE, FALSE, 6);
        gtk_box_pack_end(topbar as *mut GtkBox, theme_btn, FALSE, FALSE, 0);
        gtk_box_pack_end(topbar as *mut GtkBox, clear_btn, FALSE, FALSE, 0);
        gtk_box_pack_end(topbar as *mut GtkBox, sync_btn, FALSE, FALSE, 0);
        gtk_box_pack_end(topbar as *mut GtkBox, add_folder_btn, FALSE, FALSE, 0);
        gtk_box_pack_end(topbar as *mut GtkBox, add_files_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(root as *mut GtkBox, topbar, FALSE, FALSE, 0);
    }

    // --- 2. Elevated Omni-Search + Sieve Filter Bar ---
    let search_bar = unsafe { gtk_box_new(GTK_ORIENTATION_VERTICAL, 8) };
    add_class(search_bar, "askme-search-bar");

    let search_row = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10) };
    let search_entry = unsafe { gtk_entry_new() };
    add_class(search_entry, "askme-search");
    unsafe {
        gtk_widget_set_size_request(search_entry, -1, 44);
        gtk_entry_set_placeholder_text(
            search_entry as *mut GtkEntry,
            cstr("Search videos, documents, images, audio, and code…").as_ptr(),
        );
        gtk_widget_set_hexpand(search_entry, TRUE);
        gtk_box_pack_start(search_row as *mut GtkBox, search_entry, TRUE, TRUE, 0);
        gtk_box_pack_start(search_bar as *mut GtkBox, search_row, FALSE, FALSE, 0);
    }

    let filter_row = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6) };
    let mut filter_btns = Vec::with_capacity(6);
    for (idx, (&m, &label)) in FILTER_DEFS.iter().zip(FILTER_LABELS.iter()).enumerate() {
        let btn = unsafe { gtk_button_new_with_label(cstr(label).as_ptr()) };
        add_class(btn, "askme-filter");
        if idx == 0 {
            add_class(btn, "askme-filter-active");
        }
        unsafe { gtk_box_pack_start(filter_row as *mut GtkBox, btn, FALSE, FALSE, 0) };
        filter_btns.push((m, btn));
    }
    let search_meta_lbl = unsafe { gtk_label_new(cstr("").as_ptr()) };
    add_class(search_meta_lbl, "askme-search-meta");
    unsafe {
        gtk_label_set_xalign(search_meta_lbl as *mut GtkLabel, 1.0);
        gtk_box_pack_end(filter_row as *mut GtkBox, search_meta_lbl, FALSE, FALSE, 0);
        gtk_box_pack_start(search_bar as *mut GtkBox, filter_row, FALSE, FALSE, 0);
        gtk_box_pack_start(root as *mut GtkBox, search_bar, FALSE, FALSE, 0);
    }

    // --- 3. Main Stack: Drop Stage <-> Split Master/Inspector Workbench ---
    let main_stack = unsafe { gtk_stack_new() };
    unsafe {
        gtk_widget_set_vexpand(main_stack, TRUE);
        gtk_widget_set_hexpand(main_stack, TRUE);
    }

    let drop_canvas = unsafe { gtk_drawing_area_new() };
    unsafe {
        gtk_widget_set_vexpand(drop_canvas, TRUE);
        gtk_widget_set_hexpand(drop_canvas, TRUE);
        gtk_stack_add_named(main_stack as *mut GtkStack, drop_canvas, cstr("drop").as_ptr());
    }

    let paned = unsafe { gtk_paned_new(GTK_ORIENTATION_HORIZONTAL) };
    unsafe { gtk_paned_set_position(paned as *mut GtkPaned, 440) };

    // Left Pane: Flat Clickable Match Stream OR Honest Empty-Search State
    let left_stack = unsafe { gtk_stack_new() };
    let left_scroll = unsafe { gtk_scrolled_window_new(ptr::null_mut(), ptr::null_mut()) };
    add_class(left_scroll, "askme-left-pane");
    unsafe {
        gtk_scrolled_window_set_policy(
            left_scroll as *mut GtkScrolledWindow,
            GTK_POLICY_NEVER,
            GTK_POLICY_AUTOMATIC,
        );
        gtk_scrolled_window_set_overlay_scrolling(left_scroll as *mut GtkScrolledWindow, FALSE);
    }
    let result_list = unsafe { gtk_list_box_new() };
    add_class(result_list, "askme-list");
    unsafe {
        gtk_list_box_set_selection_mode(result_list as *mut GtkListBox, GTK_SELECTION_SINGLE);
        gtk_container_add(left_scroll as *mut GtkContainer, result_list);
        gtk_stack_add_named(left_stack as *mut GtkStack, left_scroll, cstr("results").as_ptr());
    }

    let empty_box = unsafe { gtk_box_new(GTK_ORIENTATION_VERTICAL, 6) };
    add_class(empty_box, "askme-empty-search");
    let empty_title_lbl = unsafe { gtk_label_new(cstr("No strong matches").as_ptr()) };
    add_class(empty_title_lbl, "askme-empty-title");
    let empty_sub_lbl = unsafe { gtk_label_new(cstr("").as_ptr()) };
    add_class(empty_sub_lbl, "askme-empty-sub");
    unsafe {
        gtk_widget_set_valign(empty_box, GTK_ALIGN_CENTER);
        gtk_label_set_line_wrap(empty_title_lbl as *mut GtkLabel, TRUE);
        gtk_label_set_line_wrap(empty_sub_lbl as *mut GtkLabel, TRUE);
        gtk_box_pack_start(empty_box as *mut GtkBox, empty_title_lbl, FALSE, FALSE, 0);
        gtk_box_pack_start(empty_box as *mut GtkBox, empty_sub_lbl, FALSE, FALSE, 0);
        gtk_stack_add_named(left_stack as *mut GtkStack, empty_box, cstr("empty").as_ptr());
        gtk_paned_pack1(paned as *mut GtkPaned, left_stack, FALSE, FALSE);
    }

    // Right Pane: Precision Inspector
    let right_box = unsafe { gtk_box_new(GTK_ORIENTATION_VERTICAL, 0) };
    add_class(right_box, "askme-right-pane");

    let insp_head = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10) };
    add_class(insp_head, "askme-inspector-head");

    let insp_titles = unsafe { gtk_box_new(GTK_ORIENTATION_VERTICAL, 2) };
    let inspector_title = unsafe { gtk_label_new(cstr("Select a match to inspect").as_ptr()) };
    add_class(inspector_title, "askme-inspector-title");
    let inspector_meta = unsafe { gtk_label_new(cstr("").as_ptr()) };
    add_class(inspector_meta, "askme-inspector-meta");
    unsafe {
        gtk_label_set_xalign(inspector_title as *mut GtkLabel, 0.0);
        gtk_label_set_ellipsize(inspector_title as *mut GtkLabel, PANGO_ELLIPSIZE_END);
        gtk_label_set_xalign(inspector_meta as *mut GtkLabel, 0.0);
        gtk_label_set_ellipsize(inspector_meta as *mut GtkLabel, PANGO_ELLIPSIZE_END);
        gtk_box_pack_start(insp_titles as *mut GtkBox, inspector_title, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_titles as *mut GtkBox, inspector_meta, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_head as *mut GtkBox, insp_titles, TRUE, TRUE, 0);
    }

    let insp_actions = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8) };
    let doc_toggle_btn = unsafe { gtk_button_new_with_label(cstr("Show Text").as_ptr()) };
    add_class(doc_toggle_btn, "askme-btn");
    let hit_nav_box = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 2) };
    let prev_hit_btn = unsafe { gtk_button_new_with_label(cstr("‹ Prev").as_ptr()) };
    add_class(prev_hit_btn, "askme-btn-stepper");
    let hit_count_lbl = unsafe { gtk_label_new(cstr("1/1").as_ptr()) };
    add_class(hit_count_lbl, "askme-hit-count");
    let next_hit_btn = unsafe { gtk_button_new_with_label(cstr("Next ›").as_ptr()) };
    add_class(next_hit_btn, "askme-btn-stepper");
    let open_ext_btn = unsafe { gtk_button_new_with_label(cstr("Open").as_ptr()) };
    add_class(open_ext_btn, "askme-btn");
    let remove_btn = unsafe { gtk_button_new_with_label(cstr("Remove").as_ptr()) };
    add_class(remove_btn, "askme-btn-ghost");
    unsafe {
        gtk_widget_set_tooltip_text(
            remove_btn,
            cstr("Take this file out of AskMe. The file itself is not touched.").as_ptr(),
        )
    };

    unsafe {
        gtk_widget_set_valign(insp_actions, GTK_ALIGN_CENTER);
        gtk_widget_set_margin_start(open_ext_btn, 2);
        gtk_box_pack_start(hit_nav_box as *mut GtkBox, prev_hit_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(hit_nav_box as *mut GtkBox, hit_count_lbl, FALSE, FALSE, 2);
        gtk_box_pack_start(hit_nav_box as *mut GtkBox, next_hit_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_actions as *mut GtkBox, doc_toggle_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_actions as *mut GtkBox, hit_nav_box, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_actions as *mut GtkBox, open_ext_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_actions as *mut GtkBox, remove_btn, FALSE, FALSE, 0);
        gtk_box_pack_end(insp_head as *mut GtkBox, insp_actions, FALSE, FALSE, 0);
        gtk_box_pack_start(right_box as *mut GtkBox, insp_head, FALSE, FALSE, 0);
    }

    // Preview Stack: `text`, `visual`, `audio`
    let preview_stack = unsafe { gtk_stack_new() };
    unsafe {
        gtk_widget_set_vexpand(preview_stack, TRUE);
        gtk_widget_set_hexpand(preview_stack, TRUE);
    }

    // Preview 1: Text / Code Reader + 24px Document Match Minimap
    let text_hbox = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0) };
    let text_scroll = unsafe { gtk_scrolled_window_new(ptr::null_mut(), ptr::null_mut()) };
    unsafe {
        gtk_scrolled_window_set_policy(
            text_scroll as *mut GtkScrolledWindow,
            GTK_POLICY_AUTOMATIC,
            GTK_POLICY_AUTOMATIC,
        );
        gtk_widget_set_hexpand(text_scroll, TRUE);
        gtk_widget_set_vexpand(text_scroll, TRUE);
    }
    let text_view = unsafe { gtk_text_view_new() };
    add_class(text_view, "askme-reader");
    let text_buf = unsafe { gtk_text_view_get_buffer(text_view as *mut GtkTextView) };
    let (p_bg_hex, t_fg_hex, t_bg_hex) = reader_highlight_hex(start_dark);
    let (tag_passage, tag_term) = unsafe {
        gtk_text_view_set_editable(text_view as *mut GtkTextView, FALSE);
        gtk_text_view_set_cursor_visible(text_view as *mut GtkTextView, FALSE);
        gtk_text_view_set_wrap_mode(text_view as *mut GtkTextView, GTK_WRAP_WORD_CHAR);
        gtk_text_view_set_left_margin(text_view as *mut GtkTextView, 18);
        gtk_text_view_set_right_margin(text_view as *mut GtkTextView, 18);
        gtk_text_view_set_top_margin(text_view as *mut GtkTextView, 16);
        gtk_text_view_set_bottom_margin(text_view as *mut GtkTextView, 16);
        gtk_text_view_set_pixels_above_lines(text_view as *mut GtkTextView, 3);
        gtk_text_view_set_pixels_below_lines(text_view as *mut GtkTextView, 5);
        gtk_text_view_set_pixels_inside_wrap(text_view as *mut GtkTextView, 5);

        let tp = gtk_text_buffer_create_tag(
            text_buf,
            cstr("passage_hl").as_ptr(),
            cstr("background").as_ptr(),
            cstr(p_bg_hex).as_ptr(),
            ptr::null::<c_char>(),
        );
        let tt = gtk_text_buffer_create_tag(
            text_buf,
            cstr("term_hl").as_ptr(),
            cstr("foreground").as_ptr(),
            cstr(t_fg_hex).as_ptr(),
            cstr("background").as_ptr(),
            cstr(t_bg_hex).as_ptr(),
            cstr("weight").as_ptr(),
            700 as c_int,
            ptr::null::<c_char>(),
        );
        (tp, tt)
    };
    let doc_minimap = unsafe { gtk_drawing_area_new() };
    add_class(doc_minimap, "askme-minimap");
    unsafe {
        gtk_widget_set_size_request(doc_minimap, 24, -1);
        gtk_widget_add_events(doc_minimap, GDK_BUTTON_PRESS_MASK);
        gtk_container_add(text_scroll as *mut GtkContainer, text_view);
        gtk_box_pack_start(text_hbox as *mut GtkBox, text_scroll, TRUE, TRUE, 0);
        gtk_box_pack_end(text_hbox as *mut GtkBox, doc_minimap, FALSE, FALSE, 0);
        gtk_stack_add_named(preview_stack as *mut GtkStack, text_hbox, cstr("text").as_ptr());
    }

    // Preview 2: Optical Matte Visual Stage (Image / Video / Document-Visual) + Pin Scrubber
    let visual_vbox = unsafe { gtk_box_new(GTK_ORIENTATION_VERTICAL, 0) };
    let visual_canvas = unsafe { gtk_drawing_area_new() };
    unsafe {
        gtk_widget_set_vexpand(visual_canvas, TRUE);
        gtk_widget_set_hexpand(visual_canvas, TRUE);
        gtk_widget_add_events(visual_canvas, GDK_BUTTON_PRESS_MASK);
        gtk_box_pack_start(visual_vbox as *mut GtkBox, visual_canvas, TRUE, TRUE, 0);
    }
    let timeline_canvas = unsafe { gtk_drawing_area_new() };
    unsafe {
        gtk_widget_set_size_request(timeline_canvas, -1, 76);
        gtk_widget_add_events(timeline_canvas, GDK_BUTTON_PRESS_MASK);
        gtk_box_pack_start(visual_vbox as *mut GtkBox, timeline_canvas, FALSE, FALSE, 0);
        gtk_stack_add_named(preview_stack as *mut GtkStack, visual_vbox, cstr("visual").as_ptr());
    }

    // Preview 3: Audio Hero Waveform + Multi-Match Pins + 16-Band EQ
    let audio_hero_canvas = unsafe { gtk_drawing_area_new() };
    unsafe {
        gtk_widget_set_vexpand(audio_hero_canvas, TRUE);
        gtk_widget_set_hexpand(audio_hero_canvas, TRUE);
        gtk_widget_add_events(audio_hero_canvas, GDK_BUTTON_PRESS_MASK);
        gtk_stack_add_named(preview_stack as *mut GtkStack, audio_hero_canvas, cstr("audio").as_ptr());
    }

    unsafe { gtk_box_pack_start(right_box as *mut GtkBox, preview_stack, TRUE, TRUE, 0) };

    // Media Controls Bar
    let media_bar = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6) };
    add_class(media_bar, "askme-media-bar");
    let play_btn = unsafe { gtk_button_new_with_label(cstr("Play").as_ptr()) };
    add_class(play_btn, "askme-btn");
    add_class(play_btn, "askme-btn-accent");
    let back5_btn = unsafe { gtk_button_new_with_label(cstr("-5s").as_ptr()) };
    add_class(back5_btn, "askme-btn");
    let fwd5_btn = unsafe { gtk_button_new_with_label(cstr("+5s").as_ptr()) };
    add_class(fwd5_btn, "askme-btn");
    let time_lbl = unsafe { gtk_label_new(cstr("00:00 / 00:00").as_ptr()) };
    add_class(time_lbl, "askme-timecode");
    let mute_btn = unsafe {
        gtk_button_new_with_label(cstr(if opts.start_muted { "Muted" } else { "Audio On" }).as_ptr())
    };
    add_class(mute_btn, "askme-btn");

    unsafe {
        gtk_box_pack_start(media_bar as *mut GtkBox, play_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(media_bar as *mut GtkBox, back5_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(media_bar as *mut GtkBox, fwd5_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(media_bar as *mut GtkBox, time_lbl, TRUE, FALSE, 8);
        gtk_box_pack_end(media_bar as *mut GtkBox, mute_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(right_box as *mut GtkBox, media_bar, FALSE, FALSE, 0);

        gtk_paned_pack2(paned as *mut GtkPaned, right_box, TRUE, FALSE);
        gtk_stack_add_named(main_stack as *mut GtkStack, paned, cstr("bench").as_ptr());
        gtk_box_pack_start(root as *mut GtkBox, main_stack, TRUE, TRUE, 0);
    }

    // --- 4. Footer Bar (exact verbatim credit required on right) ---
    let status_bar = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 12) };
    add_class(status_bar, "askme-statusbar");
    let status_lbl = unsafe { gtk_label_new(cstr("").as_ptr()) };
    add_class(status_lbl, "askme-status-text");
    let shortcut_lbl = unsafe { gtk_label_new(cstr("Ctrl+O Add files").as_ptr()) };
    add_class(shortcut_lbl, "askme-status-hint");
    let credit_lbl = unsafe {
        gtk_label_new(
            cstr("a project by yunusemrevurgun.com, part of his Penguin Apps collection").as_ptr(),
        )
    };
    add_class(credit_lbl, "askme-status-text");
    unsafe {
        gtk_label_set_xalign(status_lbl as *mut GtkLabel, 0.0);
        gtk_label_set_ellipsize(status_lbl as *mut GtkLabel, PANGO_ELLIPSIZE_END);
        gtk_label_set_xalign(credit_lbl as *mut GtkLabel, 1.0);
        gtk_box_pack_start(status_bar as *mut GtkBox, status_lbl, TRUE, TRUE, 0);
        gtk_box_pack_start(status_bar as *mut GtkBox, shortcut_lbl, FALSE, FALSE, 12);
        gtk_box_pack_end(status_bar as *mut GtkBox, credit_lbl, FALSE, FALSE, 0);
        gtk_box_pack_start(root as *mut GtkBox, status_bar, FALSE, FALSE, 0);
    }

    // Drag & Drop across entire window
    let uri_target = cstr("text/uri-list");
    let target_entry = GtkTargetEntry {
        target: uri_target.as_ptr(),
        flags: 0,
        info: 0,
    };
    unsafe {
        gtk_drag_dest_set(window, GTK_DEST_DEFAULT_ALL, &target_entry, 1, GDK_ACTION_COPY);
    }

    let state = Box::new(AppState {
        encoder,
        index: SharedIndex(Arc::new(index)),
        index_path,
        matches: Vec::new(),
        selected_idx: None,
        modality_filter: None,
        modality_counts: [0; 6],
        total_files_matched: 0,
        last_elapsed_us: 0,
        doc_show_text: false,
        player,
        static_image: None,
        overlay_boxes: Vec::new(),
        focused_box_idx: None,
        last_visual_rect: (0.0, 0.0, 0.0, 0.0),
        preview_loading: false,
        preview_cache: HashMap::new(),
        preview_cache_order: VecDeque::new(),
        sync_initial_preview: false,
        preview_gen: 0,
        preview_done: Arc::new(Mutex::new(None)),
        dark_mode: start_dark,
        dark_flag: Rc::new(Cell::new(start_dark)),
        installed_css,
        timeout_id: 0,
        suppress_row_select: false,
        tick: 0,
        drag_hover: false,
        search_pulse_until: 0,
        ingesting: false,
        ingest_progress: None,
        ingest_done: Arc::new(Mutex::new(None)),
        job_queue: VecDeque::new(),
        pending_changes: Arc::new(Mutex::new(None)),
        pending_initial_query: opts.initial_query.clone(),
        pending_initial_select: opts.initial_select,
        window,
        mascot_canvas,
        counter_lbl,
        add_files_btn,
        clear_btn,
        sync_btn,
        remove_btn,
        theme_btn,
        search_bar,
        search_entry,
        filter_row,
        search_meta_lbl,
        filter_btns: filter_btns.clone(),
        main_stack,
        drop_canvas,
        left_stack,
        result_list,
        empty_title_lbl,
        empty_sub_lbl,
        inspector_title,
        inspector_meta,
        doc_toggle_btn,
        hit_nav_box,
        hit_count_lbl,
        preview_stack,
        text_scroll,
        text_view,
        text_buf,
        tag_passage,
        tag_term,
        doc_minimap,
        visual_canvas,
        timeline_canvas,
        audio_hero_canvas,
        media_bar,
        play_btn,
        mute_btn,
        time_lbl,
        status_lbl,
        shortcut_lbl,
    });
    let state_ptr = Box::into_raw(state);

    // Connect GTK signals
    connect_signal(window as gpointer, "destroy", on_destroy as gpointer, state_ptr as gpointer);
    connect_signal(window as gpointer, "key-press-event", on_key_press as gpointer, state_ptr as gpointer);
    connect_signal(window as gpointer, "drag-data-received", on_drag_data as gpointer, state_ptr as gpointer);
    connect_signal(window as gpointer, "drag-motion", on_drag_motion as gpointer, state_ptr as gpointer);
    connect_signal(window as gpointer, "drag-leave", on_drag_leave as gpointer, state_ptr as gpointer);

    connect_signal(mascot_canvas as gpointer, "draw", on_draw_mascot as gpointer, state_ptr as gpointer);
    connect_signal(drop_canvas as gpointer, "draw", on_draw_drop as gpointer, state_ptr as gpointer);
    connect_signal(visual_canvas as gpointer, "draw", on_draw_visual as gpointer, state_ptr as gpointer);
    connect_signal(visual_canvas as gpointer, "button-press-event", on_visual_click as gpointer, state_ptr as gpointer);
    connect_signal(timeline_canvas as gpointer, "draw", on_draw_timeline as gpointer, state_ptr as gpointer);
    connect_signal(timeline_canvas as gpointer, "button-press-event", on_timeline_click as gpointer, state_ptr as gpointer);
    connect_signal(audio_hero_canvas as gpointer, "draw", on_draw_audio_hero as gpointer, state_ptr as gpointer);
    connect_signal(audio_hero_canvas as gpointer, "button-press-event", on_timeline_click as gpointer, state_ptr as gpointer);
    connect_signal(doc_minimap as gpointer, "draw", on_draw_minimap as gpointer, state_ptr as gpointer);
    connect_signal(doc_minimap as gpointer, "button-press-event", on_minimap_click as gpointer, state_ptr as gpointer);

    connect_signal(search_entry as gpointer, "changed", on_search_changed as gpointer, state_ptr as gpointer);
    connect_signal(search_entry as gpointer, "icon-release", on_search_icon_release as gpointer, state_ptr as gpointer);
    connect_signal(result_list as gpointer, "row-selected", on_row_selected as gpointer, state_ptr as gpointer);
    connect_signal(add_files_btn as gpointer, "clicked", on_add_files as gpointer, state_ptr as gpointer);
    connect_signal(add_folder_btn as gpointer, "clicked", on_add_folder as gpointer, state_ptr as gpointer);
    connect_signal(clear_btn as gpointer, "clicked", on_clear as gpointer, state_ptr as gpointer);
    connect_signal(sync_btn as gpointer, "clicked", on_sync as gpointer, state_ptr as gpointer);
    connect_signal(remove_btn as gpointer, "clicked", on_remove as gpointer, state_ptr as gpointer);
    connect_signal(theme_btn as gpointer, "clicked", on_toggle_theme as gpointer, state_ptr as gpointer);
    connect_signal(doc_toggle_btn as gpointer, "clicked", on_toggle_doc_view as gpointer, state_ptr as gpointer);
    connect_signal(prev_hit_btn as gpointer, "clicked", on_prev_hit as gpointer, state_ptr as gpointer);
    connect_signal(next_hit_btn as gpointer, "clicked", on_next_hit as gpointer, state_ptr as gpointer);
    connect_signal(open_ext_btn as gpointer, "clicked", on_open_external_any as gpointer, state_ptr as gpointer);
    connect_signal(play_btn as gpointer, "clicked", on_play_toggle as gpointer, state_ptr as gpointer);
    connect_signal(back5_btn as gpointer, "clicked", on_seek_back as gpointer, state_ptr as gpointer);
    connect_signal(fwd5_btn as gpointer, "clicked", on_seek_fwd as gpointer, state_ptr as gpointer);
    connect_signal(mute_btn as gpointer, "clicked", on_mute_toggle as gpointer, state_ptr as gpointer);

    // Redraw minimap whenever the text scrolled window moves
    unsafe {
        let vadj = gtk_scrolled_window_get_vadjustment(text_scroll as *mut GtkScrolledWindow);
        if !vadj.is_null() {
            connect_signal(
                vadj as gpointer,
                "value-changed",
                on_text_scroll_changed as gpointer,
                state_ptr as gpointer,
            );
            connect_signal(
                vadj as gpointer,
                "changed",
                on_text_scroll_changed as gpointer,
                state_ptr as gpointer,
            );
        }
    }

    for (idx, &(_, btn)) in filter_btns.iter().enumerate() {
        let cb: extern "C" fn(*mut GtkWidget, gpointer) = match idx {
            0 => on_filter_0,
            1 => on_filter_1,
            2 => on_filter_2,
            3 => on_filter_3,
            4 => on_filter_4,
            _ => on_filter_5,
        };
        connect_signal(btn as gpointer, "clicked", cb as gpointer, state_ptr as gpointer);
    }

    unsafe {
        gtk_widget_show_all(window);
        gtk_widget_hide(media_bar);
        gtk_widget_hide(hit_nav_box);
        gtk_widget_hide(doc_toggle_btn);
        gtk_widget_hide(remove_btn);
        let st = &mut *state_ptr;
        st.refresh_corpus_view();
        if !opts.initial_paths.is_empty() {
            st.start_ingestion(opts.initial_paths);
        } else if let Some(q) = st.pending_initial_query.take() {
            let cq = cstr(&q);
            gtk_entry_set_text(st.search_entry as *mut GtkEntry, cq.as_ptr());
            if let Some(sel) = st.pending_initial_select.take() {
                st.sync_initial_preview = true;
                st.select_match_row(sel);
                st.sync_initial_preview = false;
            }
        }
        st.check_for_changes();
        st.timeout_id = g_timeout_add(33, on_tick, state_ptr as gpointer);
        gtk_main();

        // Clean teardown: stop timer & player before dropping state + CSS provider
        let mut boxed = Box::from_raw(state_ptr);
        remove_timeout(boxed.timeout_id);
        boxed.timeout_id = 0;
        boxed.player.clear_media();
        drop(boxed);
    }
}

fn position_label(bbox: [f32; 4]) -> &'static str {
    match position_bucket(bbox) {
        0 => "Top-Left",
        1 => "Top-Center",
        2 => "Top-Right",
        3 => "Mid-Left",
        4 => "Center",
        5 => "Mid-Right",
        6 => "Bottom-Left",
        7 => "Bottom-Center",
        _ => "Bottom-Right",
    }
}

fn byte_to_char_offset(text: &str, byte_off: usize) -> gint {
    let mut b = byte_off.min(text.len());
    while b > 0 && !text.is_char_boundary(b) {
        b -= 1;
    }
    text[..b].chars().count() as gint
}

fn clear_container(container: *mut GtkWidget) {
    // SAFETY: removes all immediate children and frees the returned GSList.
    unsafe {
        let children = gtk_container_get_children(container as *mut GtkContainer);
        let mut cur = children;
        while !cur.is_null() {
            let child = (*cur).data as *mut GtkWidget;
            if !child.is_null() {
                gtk_container_remove(container as *mut GtkContainer, child);
            }
            cur = (*cur).next;
        }
        if !children.is_null() {
            g_slist_free(children);
        }
    }
}

/// Builds overlay boxes strictly from query-relevant matched hits on the exact
/// same `(file_id, chunk_id)` — never raw unqueried region/object dumps.
fn build_overlay_boxes(m: &SearchMatch, all_matches: &[SearchMatch]) -> Vec<OverlayBox> {
    let mut boxes = Vec::new();
    let hit = &m.hit;

    // 1. Primary focused hit bbox
    if let Some(mb) = hit.matched_bbox {
        let lbl = hit
            .region_label
            .clone()
            .unwrap_or_else(|| "Matched region".to_string());
        boxes.push(OverlayBox {
            bbox: mb,
            label: lbl,
            score: hit.score,
            is_primary: true,
        });
    }

    // 2. Other query matches on this exact same frame / image / page
    for other in all_matches {
        if other.file_id != m.file_id
            || other.hit.chunk_id != m.hit.chunk_id
            || other.hit_index_in_file == m.hit_index_in_file
        {
            continue;
        }
        let Some(ob) = other.hit.matched_bbox else {
            continue;
        };
        if boxes.iter().any(|b| bbox_close(b.bbox, ob)) {
            continue;
        }
        let lbl = other
            .hit
            .region_label
            .clone()
            .unwrap_or_else(|| "Matched region".to_string());
        boxes.push(OverlayBox {
            bbox: ob,
            label: lbl,
            score: other.hit.score,
            is_primary: false,
        });
    }

    boxes
}

#[inline]
fn bbox_close(a: [f32; 4], b: [f32; 4]) -> bool {
    (a[0] - b[0]).abs() < 0.035
        && (a[1] - b[1]).abs() < 0.035
        && (a[2] - b[2]).abs() < 0.035
        && (a[3] - b[3]).abs() < 0.035
}

fn preview_cache_key(
    kind: PreviewKind,
    source_path: &str,
    visual_ref: Option<&str>,
    start_sec: f32,
) -> String {
    match kind {
        PreviewKind::Image => format!("img:{source_path}"),
        PreviewKind::DocumentVisual => format!("doc:{source_path}:{}", visual_ref.unwrap_or("")),
        PreviewKind::VideoStill => format!("vid:{source_path}:{}", (start_sec * 1000.0).round() as i64),
    }
}

fn decode_preview_frame(
    kind: PreviewKind,
    source_path: &str,
    visual_ref: Option<&str>,
    start_sec: f32,
) -> Option<BgraFrame> {
    match kind {
        PreviewKind::Image => {
            let p = PathBuf::from(source_path);
            decode_image_preview(&p, 1200, 900).ok().map(|rgb| {
                let mut bgra = Vec::with_capacity(rgb.width * rgb.height * 4);
                for px in rgb.data.chunks_exact(3) {
                    bgra.push(px[2]);
                    bgra.push(px[1]);
                    bgra.push(px[0]);
                    bgra.push(255);
                }
                BgraFrame {
                    width: rgb.width,
                    height: rgb.height,
                    data: bgra,
                }
            })
        }
        PreviewKind::DocumentVisual => visual_ref.and_then(|vref| {
            load_document_visual_bgra(source_path, vref, 1200, 900).map(|(data, width, height)| {
                BgraFrame {
                    width,
                    height,
                    data,
                }
            })
        }),
        PreviewKind::VideoStill => load_still_frame_bgra_exact(source_path, start_sec, 960, 640)
            .map(|(data, width, height)| BgraFrame {
                width,
                height,
                data,
            }),
    }
}

fn is_fast_sync_source(kind: PreviewKind, source_path: &str, visual_ref: Option<&str>) -> bool {
    let eligible = match kind {
        PreviewKind::Image => true,
        PreviewKind::DocumentVisual => visual_ref
            .is_some_and(|v| v.starts_with("zip_entry:") || v.starts_with("local_img:")),
        PreviewKind::VideoStill => false,
    };
    if !eligible {
        return false;
    }
    std::fs::metadata(source_path)
        .map(|m| m.len() <= SYNC_PREVIEW_MAX_BYTES)
        .unwrap_or(false)
}

/// Crops a `BgraFrame` around `bbox` (with modest padding) and downsamples to `tw×th`.
fn make_row_thumbnail(frame: &BgraFrame, bbox: Option<[f32; 4]>, tw: usize, th: usize) -> Option<BgraFrame> {
    if frame.width == 0 || frame.height == 0 || tw == 0 || th == 0 {
        return None;
    }
    let (x0, y0, x1, y1) = match bbox {
        Some(b) => {
            let bw = (b[2] - b[0]).clamp(0.04, 1.0);
            let bh = (b[3] - b[1]).clamp(0.04, 1.0);
            let pad_x = bw * 0.14;
            let pad_y = bh * 0.14;
            (
                (b[0] - pad_x).clamp(0.0, 0.96),
                (b[1] - pad_y).clamp(0.0, 0.96),
                (b[2] + pad_x).clamp(0.04, 1.0),
                (b[3] + pad_y).clamp(0.04, 1.0),
            )
        }
        None => (0.0, 0.0, 1.0, 1.0),
    };
    let sx0 = (x0 * frame.width as f32).floor() as usize;
    let sy0 = (y0 * frame.height as f32).floor() as usize;
    let sx1 = ((x1 * frame.width as f32).ceil() as usize).clamp(sx0 + 1, frame.width);
    let sy1 = ((y1 * frame.height as f32).ceil() as usize).clamp(sy0 + 1, frame.height);
    let cw = (sx1 - sx0).max(1);
    let ch = (sy1 - sy0).max(1);

    let mut out = Vec::with_capacity(tw * th * 4);
    for dy in 0..th {
        let sy = sy0 + (dy * ch) / th;
        let row_off = sy.min(frame.height - 1) * frame.width * 4;
        for dx in 0..tw {
            let sx = sx0 + (dx * cw) / tw;
            let off = row_off + sx.min(frame.width - 1) * 4;
            if off + 4 <= frame.data.len() {
                out.extend_from_slice(&frame.data[off..off + 4]);
            } else {
                out.extend_from_slice(&[24, 28, 36, 255]);
            }
        }
    }
    Some(BgraFrame {
        width: tw,
        height: th,
        data: out,
    })
}

fn format_location_pin(m: &SearchMatch) -> String {
    if matches!(m.modality, Modality::Audio | Modality::Video) {
        return format_timestamp(m.hit.start_sec);
    }
    if m.modality == Modality::Image {
        if let Some(mb) = m.hit.matched_bbox {
            return position_label(mb).to_string();
        }
        if let Some(rest) = m.hit.location.strip_prefix("Image ") {
            return rest.to_string();
        }
    }
    if m.modality == Modality::Document && m.hit.visual_ref.is_some() {
        let loc = &m.hit.location;
        if let Some(idx) = loc.find(" (Visual)") {
            return format!("{} · Img", &loc[..idx]);
        }
        if loc.starts_with("Slide Image") {
            return "Slide Img".to_string();
        }
        if loc.starts_with("Embedded Image") {
            return "Embedded Img".to_string();
        }
        if loc.len() > 16 {
            return "Doc Visual".to_string();
        }
        return loc.clone();
    }
    m.hit.location.clone()
}

fn format_row_evidence(m: &SearchMatch) -> String {
    let mut parts = Vec::new();
    if m.total_hits_in_file > 1 {
        parts.push(format!(
            "Hit {}/{}",
            m.hit_index_in_file + 1,
            m.total_hits_in_file
        ));
    }
    if let Some(ref lbl) = m.hit.region_label {
        parts.push(lbl.clone());
    }
    // For Image hits the spatial region is already shown in the Cobalt location slot.
    if m.modality != Modality::Image {
        if let Some(mb) = m.hit.matched_bbox {
            parts.push(position_label(mb).to_string());
        }
    }
    if m.modality == Modality::Document && m.hit.visual_ref.is_some() {
        if let Some((_, asset)) = m.hit.location.split_once(" · ") {
            parts.push(asset.to_string());
        }
    }
    if parts.is_empty() {
        m.hit.span.snippet.clone()
    } else if m.hit.region_label.is_none() && !m.hit.span.snippet.is_empty() {
        let mut s = parts.join(" · ");
        s.push_str(" · ");
        s.push_str(&m.hit.span.snippet);
        s
    } else {
        parts.join(" · ")
    }
}

impl AppState {
    #[inline]
    fn pal(&self) -> &'static ThemePalette {
        palette(self.dark_mode)
    }

    fn set_status(&self, msg: &str) {
        let c = cstr(msg);
        unsafe { gtk_label_set_text(self.status_lbl as *mut GtkLabel, c.as_ptr()) };
    }

    fn current_query(&self) -> String {
        unsafe {
            let ptr = gtk_entry_get_text(self.search_entry as *mut GtkEntry);
            if ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().to_string()
            }
        }
    }

    fn toggle_theme(&mut self) {
        self.dark_mode = !self.dark_mode;
        self.dark_flag.set(self.dark_mode);
        self.installed_css.replace(&build_css(self.dark_mode));
        let lbl = if self.dark_mode { "Light" } else { "Dark" };
        unsafe {
            gtk_button_set_label(self.theme_btn as *mut GtkButton, cstr(lbl).as_ptr());
            // Update reader highlight tag colors for the new polarity
            let (p_bg, t_fg, t_bg) = reader_highlight_hex(self.dark_mode);
            if !self.tag_passage.is_null() {
                g_object_set(
                    self.tag_passage as gpointer,
                    cstr("background").as_ptr(),
                    cstr(p_bg).as_ptr(),
                    ptr::null::<c_char>(),
                );
            }
            if !self.tag_term.is_null() {
                g_object_set(
                    self.tag_term as gpointer,
                    cstr("foreground").as_ptr(),
                    cstr(t_fg).as_ptr(),
                    cstr("background").as_ptr(),
                    cstr(t_bg).as_ptr(),
                    ptr::null::<c_char>(),
                );
            }
            gtk_widget_queue_draw(self.window);
            gtk_widget_queue_draw(self.mascot_canvas);
            gtk_widget_queue_draw(self.drop_canvas);
            gtk_widget_queue_draw(self.visual_canvas);
            gtk_widget_queue_draw(self.timeline_canvas);
            gtk_widget_queue_draw(self.audio_hero_canvas);
            gtk_widget_queue_draw(self.doc_minimap);
            gtk_widget_queue_draw(self.result_list);
        }
    }

    fn start_ingestion(&mut self, paths: Vec<PathBuf>) {
        if !paths.is_empty() {
            self.start_job(IndexJob::Add(paths));
        }
    }

    /// Runs `job` on a worker thread, or queues it while another one is running.
    fn start_job(&mut self, job: IndexJob) {
        if self.ingesting {
            self.job_queue.push_back(job);
            return;
        }
        self.ingesting = true;
        let progress = Arc::new(IngestProgress::default());
        self.ingest_progress = Some(Arc::clone(&progress));
        let done_slot = Arc::clone(&self.ingest_done);
        let encoder = Arc::clone(&self.encoder);
        let current = Arc::clone(&self.index.0);
        let index_path = self.index_path.clone();
        self.set_status("Looking for new and changed files…");
        self.update_sync_button();

        std::thread::spawn(move || {
            let mut index = current.clone_content();
            drop(current);
            let checkpoint = Some(index_path.as_path());
            let report = match job {
                IndexJob::Add(paths) => {
                    index.sync(Some(&paths), false, &encoder, Some(&progress), checkpoint)
                }
                IndexJob::Sync => index.sync(None, false, &encoder, Some(&progress), checkpoint),
                IndexJob::Remove(path) => SyncReport {
                    removed: index.remove_path(&path),
                    ..Default::default()
                },
            };
            let save_error = save_index(&index, &index_path).err();
            let catalog = index.catalog.clone();
            if let Ok(mut guard) = done_slot.lock() {
                *guard = Some(IngestDone {
                    index: report.changed().then_some(index),
                    catalog,
                    report,
                    save_error,
                });
            }
        });
    }

    /// Finishes the file being read, keeps what was read so far, and skips the rest.
    fn stop_job(&mut self) {
        self.job_queue.clear();
        if let Some(ref progress) = self.ingest_progress {
            progress.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Counts changed files in the background, so the Sync button can say so.
    fn check_for_changes(&self) {
        let sources = self.index.snapshot_sources();
        let slot = Arc::clone(&self.pending_changes);
        std::thread::spawn(move || {
            let pending = sources.plan(&sources.everything(), false).pending();
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(pending);
            }
        });
    }

    fn update_sync_button(&self) {
        let pending = self.pending_changes.lock().ok().and_then(|g| *g).unwrap_or(0);
        let (label, tooltip) = if self.ingesting {
            ("Stop".to_string(), "Keep what was read so far and stop")
        } else if pending > 0 {
            (format!("Sync ({pending})"), SYNC_TOOLTIP)
        } else {
            ("Sync".to_string(), SYNC_TOOLTIP)
        };
        unsafe {
            gtk_button_set_label(self.sync_btn as *mut GtkButton, cstr(&label).as_ptr());
            gtk_widget_set_tooltip_text(self.sync_btn, cstr(tooltip).as_ptr());
            if self.ingesting || !self.index.files.is_empty() || !self.index.catalog.roots.is_empty() {
                gtk_widget_show(self.sync_btn);
            } else {
                gtk_widget_hide(self.sync_btn);
            }
            // Clearing now would be undone when the running job finishes.
            let idle = if self.ingesting { FALSE } else { TRUE };
            gtk_widget_set_sensitive(self.clear_btn, idle);
        }
    }

    fn finish_ingestion(&mut self, done: IngestDone) {
        self.ingesting = false;
        self.ingest_progress = None;
        if let Ok(mut pending) = self.pending_changes.lock() {
            *pending = None;
        }
        if let Some(index) = done.index {
            self.index = SharedIndex(Arc::new(index));
            self.search_pulse_until = self.tick + 24;
            self.refresh_corpus_view();
        } else {
            self.index.catalog = done.catalog;
        }
        self.update_sync_button();
        self.set_status(&match done.save_error {
            Some(e) => format!("Not saved, so these changes last until you close AskMe: {e}"),
            None => done.report.summary(),
        });
        if let Some(next) = self.job_queue.pop_front() {
            self.start_job(next);
        }

        if let Some(q) = self.pending_initial_query.take() {
            let cq = cstr(&q);
            unsafe { gtk_entry_set_text(self.search_entry as *mut GtkEntry, cq.as_ptr()) };
        }
        if let Some(sel) = self.pending_initial_select.take() {
            self.sync_initial_preview = true;
            self.select_match_row(sel);
            self.sync_initial_preview = false;
        }
    }

    fn cache_preview_insert(&mut self, key: String, frame: BgraFrame) {
        self.preview_cache_order.retain(|k| k != &key);
        self.preview_cache_order.push_back(key.clone());
        self.preview_cache.insert(key, frame);
        while self.preview_cache_order.len() > PREVIEW_CACHE_MAX {
            if let Some(oldest) = self.preview_cache_order.pop_front() {
                self.preview_cache.remove(&oldest);
            }
        }
    }

    fn cache_preview_get(&mut self, key: &str) -> Option<BgraFrame> {
        let frame = self.preview_cache.get(key)?.clone();
        self.preview_cache_order.retain(|k| k != key);
        self.preview_cache_order.push_back(key.to_string());
        Some(frame)
    }

    fn update_search_clear_icon(&self, has_text: bool) {
        unsafe {
            if has_text {
                let ic = cstr("edit-clear-symbolic");
                gtk_entry_set_icon_from_icon_name(
                    self.search_entry as *mut GtkEntry,
                    GTK_ENTRY_ICON_SECONDARY,
                    ic.as_ptr(),
                );
            } else {
                gtk_entry_set_icon_from_icon_name(
                    self.search_entry as *mut GtkEntry,
                    GTK_ENTRY_ICON_SECONDARY,
                    ptr::null(),
                );
            }
        }
    }

    fn update_shortcut_hint(&self) {
        let hint = if self.index.files.is_empty() {
            "Ctrl+O Add files"
        } else if self
            .current_selected_match()
            .is_some_and(|m| matches!(m.modality, Modality::Video | Modality::Audio))
        {
            "Ctrl+F Search · ↑↓ Matches · Space Play"
        } else {
            "Ctrl+F Search · ↑↓ Matches"
        };
        unsafe { gtk_label_set_text(self.shortcut_lbl as *mut GtkLabel, cstr(hint).as_ptr()) };
    }

    fn refresh_corpus_view(&mut self) {
        self.update_sync_button();
        let (nf, _nc) = self.index.counts();
        let file_word = if nf == 1 { "file" } else { "files" };
        let c_txt = cstr(&format!("{nf} {file_word}"));
        unsafe { gtk_label_set_text(self.counter_lbl as *mut GtkLabel, c_txt.as_ptr()) };

        if nf == 0 {
            self.preview_gen = self.preview_gen.wrapping_add(1);
            self.player.clear_media();
            self.static_image = None;
            self.overlay_boxes.clear();
            self.focused_box_idx = None;
            self.matches.clear();
            self.selected_idx = None;
            self.modality_counts = [0; 6];
            self.update_filter_labels(false);
            self.update_search_clear_icon(false);
            if !self.ingesting {
                self.set_status("");
            }
            self.update_shortcut_hint();
            add_class(self.add_files_btn, "askme-btn-accent");
            unsafe {
                gtk_label_set_text(self.search_meta_lbl as *mut GtkLabel, cstr("").as_ptr());
                gtk_widget_set_sensitive(self.search_entry, FALSE);
                gtk_widget_hide(self.search_bar);
                gtk_widget_hide(self.counter_lbl);
                gtk_widget_hide(self.filter_row);
                gtk_widget_hide(self.clear_btn);
                gtk_widget_hide(self.remove_btn);
                gtk_stack_set_visible_child_name(
                    self.main_stack as *mut GtkStack,
                    cstr("drop").as_ptr(),
                );
            }
        } else {
            remove_class(self.add_files_btn, "askme-btn-accent");
            unsafe {
                gtk_widget_set_sensitive(self.search_entry, TRUE);
                gtk_widget_show(self.search_bar);
                gtk_widget_show(self.counter_lbl);
                gtk_widget_show(self.filter_row);
                gtk_widget_show(self.clear_btn);
                gtk_stack_set_visible_child_name(
                    self.main_stack as *mut GtkStack,
                    cstr("bench").as_ptr(),
                );
            }
            self.run_search();
        }
    }

    fn update_filter_labels(&self, show_counts: bool) {
        let all_total: usize = self.modality_counts.iter().sum();
        for (idx, &(m_opt, btn)) in self.filter_btns.iter().enumerate() {
            let base = FILTER_LABELS[idx];
            let count = match m_opt {
                None => all_total,
                Some(m) => self.modality_counts[m as usize],
            };
            let label = if show_counts {
                format!("{base} ({count})")
            } else {
                base.to_string()
            };
            let is_active = m_opt == self.modality_filter;
            unsafe {
                gtk_button_set_label(btn as *mut GtkButton, cstr(&label).as_ptr());
                if show_counts && count == 0 && !is_active {
                    gtk_widget_hide(btn);
                } else {
                    gtk_widget_show(btn);
                }
            }
        }
    }

    fn run_search(&mut self) {
        let query = self.current_query();
        let trimmed = query.trim();
        self.update_search_clear_icon(!trimmed.is_empty());
        let resp = self
            .index
            .search_matches(trimmed, &self.encoder, self.modality_filter, 200);

        self.matches = resp.matches;
        self.modality_counts = resp.modality_counts;
        self.total_files_matched = resp.total_files_matched;
        self.last_elapsed_us = resp.elapsed_us;
        self.update_filter_labels(!trimmed.is_empty());

        let meta_str = format!(
            "{} matches · {} files · {:.1} ms",
            self.matches.len(),
            resp.total_files_matched,
            self.last_elapsed_us as f64 / 1000.0
        );
        unsafe { gtk_label_set_text(self.search_meta_lbl as *mut GtkLabel, cstr(&meta_str).as_ptr()) };

        if !trimmed.is_empty() {
            self.search_pulse_until = self.tick + 16;
        }
        if !self.ingesting {
            self.set_status("");
        }

        // Rebuild flat clickable GtkListBox rows (with real cropped visual thumbnails when cached/fast)
        clear_container(self.result_list);
        let mut fresh_decodes = 0usize;
        let mut video_thumb_decodes: HashSet<String> = HashSet::new();
        let matches_snapshot = self.matches.clone();
        unsafe {
            for m in &matches_snapshot {
                let thumb = match m.modality {
                    Modality::Image => {
                        let key = preview_cache_key(PreviewKind::Image, &m.source_path, None, 0.0);
                        let frame_opt = if let Some(f) = self.cache_preview_get(&key) {
                            Some(f)
                        } else if fresh_decodes < MAX_ROW_FRESH_DECODES
                            && is_fast_sync_source(PreviewKind::Image, &m.source_path, None)
                        {
                            fresh_decodes += 1;
                            let dec = decode_preview_frame(PreviewKind::Image, &m.source_path, None, 0.0);
                            if let Some(ref f) = dec {
                                self.cache_preview_insert(key, f.clone());
                            }
                            dec
                        } else {
                            None
                        };
                        frame_opt.and_then(|f| make_row_thumbnail(&f, m.hit.matched_bbox, 64, 48))
                    }
                    Modality::Document if m.hit.visual_ref.is_some() => {
                        let vref = m.hit.visual_ref.as_deref();
                        let key =
                            preview_cache_key(PreviewKind::DocumentVisual, &m.source_path, vref, 0.0);
                        let frame_opt = if let Some(f) = self.cache_preview_get(&key) {
                            Some(f)
                        } else if fresh_decodes < MAX_ROW_FRESH_DECODES
                            && is_fast_sync_source(
                                PreviewKind::DocumentVisual,
                                &m.source_path,
                                vref,
                            )
                        {
                            fresh_decodes += 1;
                            let dec = decode_preview_frame(
                                PreviewKind::DocumentVisual,
                                &m.source_path,
                                vref,
                                0.0,
                            );
                            if let Some(ref f) = dec {
                                self.cache_preview_insert(key, f.clone());
                            }
                            dec
                        } else {
                            None
                        };
                        frame_opt.and_then(|f| make_row_thumbnail(&f, m.hit.matched_bbox, 64, 48))
                    }
                    Modality::Video => {
                        let full_key = preview_cache_key(
                            PreviewKind::VideoStill,
                            &m.source_path,
                            None,
                            m.hit.start_sec,
                        );
                        let thumb_key = format!(
                            "vthumb:{}:{}",
                            m.source_path,
                            (m.hit.start_sec * 1000.0).round() as i64
                        );
                        let frame_opt = if let Some(f) = self.cache_preview_get(&full_key) {
                            Some(f)
                        } else if let Some(f) = self.cache_preview_get(&thumb_key) {
                            Some(f)
                        } else if video_thumb_decodes.len() < 6
                            && video_thumb_decodes.insert(thumb_key.clone())
                        {
                            let dec = load_still_frame_bgra_exact(
                                &m.source_path,
                                m.hit.start_sec,
                                160,
                                120,
                            )
                            .map(|(data, width, height)| BgraFrame {
                                width,
                                height,
                                data,
                            });
                            if let Some(ref f) = dec {
                                self.cache_preview_insert(thumb_key, f.clone());
                            }
                            dec
                        } else {
                            None
                        };
                        frame_opt.and_then(|f| make_row_thumbnail(&f, m.hit.matched_bbox, 64, 48))
                    }
                    _ => None,
                };

                let row_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);

                let glyph = gtk_drawing_area_new();
                gtk_widget_set_size_request(glyph, 32, 24);
                gtk_widget_set_valign(glyph, GTK_ALIGN_CENTER);
                let gdata = Box::into_raw(Box::new(RowGlyphData {
                    modality: m.modality,
                    dark_flag: Rc::clone(&self.dark_flag),
                    thumb,
                })) as gpointer;
                g_signal_connect_data(
                    glyph as gpointer,
                    cstr("draw").as_ptr(),
                    on_draw_glyph as gpointer,
                    gdata,
                    drop_row_glyph_data as gpointer,
                    0,
                );

                let text_col = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
                let top_line = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);

                let name_lbl = gtk_label_new(cstr(&m.display_name).as_ptr());
                add_class(name_lbl, "askme-row-title");
                gtk_label_set_xalign(name_lbl as *mut GtkLabel, 0.0);
                gtk_label_set_ellipsize(name_lbl as *mut GtkLabel, PANGO_ELLIPSIZE_END);

                let loc_lbl = gtk_label_new(cstr(&format_location_pin(m)).as_ptr());
                add_class(loc_lbl, "askme-row-loc");

                let score_str = if trimmed.is_empty() {
                    m.modality.short_tag().to_string()
                } else {
                    format!("{}%", (m.score * 100.0).round() as i32)
                };
                let score_lbl = gtk_label_new(cstr(&score_str).as_ptr());
                add_class(score_lbl, "askme-row-score");

                gtk_box_pack_start(top_line as *mut GtkBox, name_lbl, TRUE, TRUE, 0);
                gtk_box_pack_start(top_line as *mut GtkBox, loc_lbl, FALSE, FALSE, 0);
                gtk_box_pack_end(top_line as *mut GtkBox, score_lbl, FALSE, FALSE, 0);

                let snip_lbl = gtk_label_new(cstr(&format_row_evidence(m)).as_ptr());
                add_class(snip_lbl, "askme-row-snippet");
                gtk_label_set_xalign(snip_lbl as *mut GtkLabel, 0.0);
                gtk_label_set_ellipsize(snip_lbl as *mut GtkLabel, PANGO_ELLIPSIZE_END);

                gtk_box_pack_start(text_col as *mut GtkBox, top_line, FALSE, FALSE, 0);
                gtk_box_pack_start(text_col as *mut GtkBox, snip_lbl, FALSE, FALSE, 0);

                gtk_box_pack_start(row_box as *mut GtkBox, glyph, FALSE, FALSE, 0);
                gtk_box_pack_start(row_box as *mut GtkBox, text_col, TRUE, TRUE, 0);
                gtk_container_add(self.result_list as *mut GtkContainer, row_box);
            }
            gtk_widget_show_all(self.result_list);
        }

        if !self.matches.is_empty() {
            unsafe {
                gtk_stack_set_visible_child_name(
                    self.left_stack as *mut GtkStack,
                    cstr("results").as_ptr(),
                );
            }
            self.select_match_row(0);
        } else {
            self.preview_gen = self.preview_gen.wrapping_add(1);
            self.selected_idx = None;
            self.player.clear_media();
            self.static_image = None;
            self.overlay_boxes.clear();
            self.focused_box_idx = None;

            let other_total: usize = self.modality_counts.iter().sum();
            let title = if trimmed.is_empty() {
                "No indexed files in this filter".to_string()
            } else {
                format!("No strong matches for \"{trimmed}\"")
            };
            let sub = if !trimmed.is_empty() && self.modality_filter.is_some() && other_total > 0 {
                "Matches found in other filters — click All to view".to_string()
            } else {
                "Try a broader phrase, object label, color, or drop more files.".to_string()
            };

            unsafe {
                gtk_label_set_text(self.empty_title_lbl as *mut GtkLabel, cstr(&title).as_ptr());
                gtk_label_set_text(self.empty_sub_lbl as *mut GtkLabel, cstr(&sub).as_ptr());
                gtk_stack_set_visible_child_name(
                    self.left_stack as *mut GtkStack,
                    cstr("empty").as_ptr(),
                );
                gtk_label_set_text(self.inspector_title as *mut GtkLabel, cstr(&title).as_ptr());
                gtk_label_set_text(self.inspector_meta as *mut GtkLabel, cstr("").as_ptr());
                gtk_widget_hide(self.media_bar);
                gtk_widget_hide(self.hit_nav_box);
                gtk_widget_hide(self.doc_toggle_btn);
                gtk_widget_hide(self.remove_btn);
                gtk_widget_queue_draw(self.visual_canvas);
            }
            self.update_shortcut_hint();
        }
    }

    fn select_match_row(&mut self, idx: usize) {
        if idx >= self.matches.len() {
            return;
        }
        // Guard against re-entrant double-open from `gtk_list_box_select_row`
        self.suppress_row_select = true;
        unsafe {
            let row =
                gtk_list_box_get_row_at_index(self.result_list as *mut GtkListBox, idx as gint);
            if !row.is_null() {
                gtk_list_box_select_row(self.result_list as *mut GtkListBox, row);
            }
        }
        self.suppress_row_select = false;
        self.open_match(idx, false);
    }

    fn spawn_async_preview(
        &mut self,
        kind: PreviewKind,
        source_path: String,
        visual_ref: Option<String>,
        start_sec: f32,
    ) {
        self.preview_gen = self.preview_gen.wrapping_add(1);
        let gen = self.preview_gen;
        let key = preview_cache_key(kind, &source_path, visual_ref.as_deref(), start_sec);

        // 1. Instant hit from bounded in-memory preview cache (0 ms!)
        if let Some(frame) = self.cache_preview_get(&key) {
            self.preview_loading = false;
            if kind == PreviewKind::VideoStill && self.player.is_video {
                if let Ok(mut guard) = self.player.shared.current_frame.lock() {
                    *guard = Some(frame.clone());
                }
            }
            self.static_image = Some(frame);
            return;
        }

        // 2. Synchronous fast path for small images, embedded doc visuals, or initial `--select`
        if self.sync_initial_preview || is_fast_sync_source(kind, &source_path, visual_ref.as_deref())
        {
            let frame_opt = decode_preview_frame(kind, &source_path, visual_ref.as_deref(), start_sec);
            self.preview_loading = false;
            if let Some(frame) = frame_opt {
                if kind == PreviewKind::VideoStill && self.player.is_video {
                    if let Ok(mut guard) = self.player.shared.current_frame.lock() {
                        *guard = Some(frame.clone());
                    }
                }
                self.cache_preview_insert(key, frame.clone());
                self.static_image = Some(frame);
            } else if kind == PreviewKind::DocumentVisual {
                if let Some(m) = self.current_selected_match().cloned() {
                    if !m.hit.full_text.trim().is_empty() {
                        self.doc_show_text = true;
                        unsafe {
                            gtk_button_set_label(
                                self.doc_toggle_btn as *mut GtkButton,
                                cstr("Show Visual").as_ptr(),
                            );
                        }
                        self.render_text_view(&m);
                        self.set_status("Document visual unavailable — showing extracted text");
                    }
                }
            }
            return;
        }

        // 3. Background decode for large files / video seeking
        let slot = Arc::clone(&self.preview_done);
        self.preview_loading = true;

        std::thread::spawn(move || {
            let frame = decode_preview_frame(kind, &source_path, visual_ref.as_deref(), start_sec);
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(PreviewResult {
                    gen,
                    key,
                    kind,
                    frame,
                });
            }
        });
    }

    fn focus_box(&mut self, idx: usize) {
        if idx >= self.overlay_boxes.len() {
            return;
        }
        self.focused_box_idx = Some(idx);
        unsafe { gtk_widget_queue_draw(self.visual_canvas) };
    }

    fn render_text_view(&self, m: &SearchMatch) {
        let hit = &m.hit;
        unsafe {
            if m.modality == Modality::Code {
                add_class(self.text_view, "askme-reader-code");
            } else {
                remove_class(self.text_view, "askme-reader-code");
            }
            let body = cstr(&hit.full_text);
            gtk_text_buffer_set_text(self.text_buf, body.as_ptr(), -1);

            let text = &hit.full_text;
            let p_start = byte_to_char_offset(text, hit.span.passage_start);
            let p_end = byte_to_char_offset(text, hit.span.passage_end);
            let mut it_s = GtkTextIter::default();
            let mut it_e = GtkTextIter::default();
            if p_end > p_start {
                gtk_text_buffer_get_iter_at_offset(self.text_buf, &mut it_s, p_start);
                gtk_text_buffer_get_iter_at_offset(self.text_buf, &mut it_e, p_end);
                gtk_text_buffer_apply_tag_by_name(
                    self.text_buf,
                    cstr("passage_hl").as_ptr(),
                    &it_s,
                    &it_e,
                );
            }
            for &(ts, te) in &hit.span.term_spans {
                let cs = byte_to_char_offset(text, ts);
                let ce = byte_to_char_offset(text, te);
                if ce > cs {
                    let mut a = GtkTextIter::default();
                    let mut b = GtkTextIter::default();
                    gtk_text_buffer_get_iter_at_offset(self.text_buf, &mut a, cs);
                    gtk_text_buffer_get_iter_at_offset(self.text_buf, &mut b, ce);
                    gtk_text_buffer_apply_tag_by_name(
                        self.text_buf,
                        cstr("term_hl").as_ptr(),
                        &a,
                        &b,
                    );
                }
            }
            gtk_text_buffer_get_iter_at_offset(self.text_buf, &mut it_s, p_start);
            gtk_text_view_scroll_to_iter(
                self.text_view as *mut GtkTextView,
                &mut it_s,
                0.08,
                TRUE,
                0.0,
                0.28,
            );
            gtk_widget_hide(self.media_bar);
            gtk_stack_set_visible_child_name(
                self.preview_stack as *mut GtkStack,
                cstr("text").as_ptr(),
            );
            gtk_widget_queue_draw(self.doc_minimap);
        }
    }

    fn open_match(&mut self, idx: usize, preserve_doc_toggle: bool) {
        let Some(m) = self.matches.get(idx).cloned() else {
            return;
        };

        self.selected_idx = Some(idx);
        if !preserve_doc_toggle {
            self.doc_show_text = false;
        }
        self.static_image = None;
        self.preview_loading = false;
        self.overlay_boxes = build_overlay_boxes(&m, &self.matches);
        self.focused_box_idx = if self.overlay_boxes.is_empty() {
            None
        } else {
            Some(0)
        };

        // ALWAYS clear old media first so stale video frames never bleed across selections!
        self.player.clear_media();

        let hit = &m.hit;
        let loc_pin = format_location_pin(&m);
        let pos_part = hit
            .matched_bbox
            .map(position_label)
            .filter(|&p| p != loc_pin)
            .map(|p| format!(" · {p}"))
            .unwrap_or_default();
        let meta_line = format!(
            "Match {}/{} · {}{} · {}%",
            m.hit_index_in_file + 1,
            m.total_hits_in_file.max(1),
            loc_pin,
            pos_part,
            (hit.score * 100.0).round() as i32
        );

        unsafe {
            gtk_label_set_text(self.inspector_title as *mut GtkLabel, cstr(&m.display_name).as_ptr());
            gtk_label_set_text(self.inspector_meta as *mut GtkLabel, cstr(&meta_line).as_ptr());

            if m.total_hits_in_file > 1 {
                let hc = cstr(&format!("{}/{}", m.hit_index_in_file + 1, m.total_hits_in_file));
                gtk_label_set_text(self.hit_count_lbl as *mut GtkLabel, hc.as_ptr());
                gtk_widget_show(self.hit_nav_box);
            } else {
                gtk_widget_hide(self.hit_nav_box);
            }
        }

        unsafe { gtk_widget_show(self.remove_btn) };
        let has_doc_visual = m.modality == Modality::Document && hit.visual_ref.is_some();
        let has_doc_text = !hit.full_text.trim().is_empty();
        unsafe {
            if has_doc_visual && has_doc_text {
                let toggle_lbl = if self.doc_show_text {
                    "Show Visual"
                } else {
                    "Show Text"
                };
                gtk_button_set_label(self.doc_toggle_btn as *mut GtkButton, cstr(toggle_lbl).as_ptr());
                gtk_widget_show(self.doc_toggle_btn);
            } else {
                gtk_widget_hide(self.doc_toggle_btn);
            }
        }

        self.update_shortcut_hint();

        match m.modality {
            Modality::Image => {
                unsafe {
                    gtk_widget_hide(self.media_bar);
                    gtk_widget_hide(self.timeline_canvas);
                    gtk_stack_set_visible_child_name(
                        self.preview_stack as *mut GtkStack,
                        cstr("visual").as_ptr(),
                    );
                }
                self.spawn_async_preview(PreviewKind::Image, m.source_path.clone(), None, 0.0);
                unsafe { gtk_widget_queue_draw(self.visual_canvas) };
            }
            Modality::Document if has_doc_visual && !self.doc_show_text => {
                unsafe {
                    gtk_widget_hide(self.media_bar);
                    gtk_widget_hide(self.timeline_canvas);
                    gtk_stack_set_visible_child_name(
                        self.preview_stack as *mut GtkStack,
                        cstr("visual").as_ptr(),
                    );
                }
                self.spawn_async_preview(
                    PreviewKind::DocumentVisual,
                    m.source_path.clone(),
                    hit.visual_ref.clone(),
                    0.0,
                );
                unsafe { gtk_widget_queue_draw(self.visual_canvas) };
            }
            Modality::Text | Modality::Code | Modality::Document => {
                self.render_text_view(&m);
            }
            Modality::Video => {
                let dur = m.duration_sec.max(0.1);
                let start = hit.start_sec.clamp(0.0, (dur - 0.05).max(0.0));
                self.player.source_path = Some(PathBuf::from(&m.source_path));
                self.player.is_video = true;
                self.player.duration_sec = dur;
                self.player.base_sec = start;
                self.update_media_labels();
                unsafe {
                    gtk_widget_show(self.timeline_canvas);
                    gtk_widget_show(self.media_bar);
                    gtk_button_set_label(self.play_btn as *mut GtkButton, cstr("Play").as_ptr());
                    gtk_stack_set_visible_child_name(
                        self.preview_stack as *mut GtkStack,
                        cstr("visual").as_ptr(),
                    );
                }
                self.spawn_async_preview(
                    PreviewKind::VideoStill,
                    m.source_path.clone(),
                    None,
                    start,
                );
                unsafe {
                    gtk_widget_queue_draw(self.visual_canvas);
                    gtk_widget_queue_draw(self.timeline_canvas);
                }
            }
            Modality::Audio => {
                let dur = m.duration_sec.max(0.1);
                let start = hit.start_sec.clamp(0.0, (dur - 0.05).max(0.0));
                self.player.source_path = Some(PathBuf::from(&m.source_path));
                self.player.is_video = false;
                self.player.duration_sec = dur;
                self.player.base_sec = start;
                self.update_media_labels();
                unsafe {
                    gtk_widget_show(self.media_bar);
                    gtk_button_set_label(self.play_btn as *mut GtkButton, cstr("Play").as_ptr());
                    gtk_stack_set_visible_child_name(
                        self.preview_stack as *mut GtkStack,
                        cstr("audio").as_ptr(),
                    );
                    gtk_widget_queue_draw(self.audio_hero_canvas);
                }
            }
        }
    }

    fn navigate_match_in_file(&mut self, delta: isize) {
        let Some(cur_idx) = self.selected_idx else {
            return;
        };
        let Some(cur) = self.matches.get(cur_idx) else {
            return;
        };
        let file_id = cur.file_id;
        let mut peers: Vec<(usize, usize)> = self
            .matches
            .iter()
            .enumerate()
            .filter(|(_, m)| m.file_id == file_id)
            .map(|(i, m)| (i, m.hit_index_in_file))
            .collect();
        if peers.len() <= 1 {
            return;
        }
        peers.sort_by_key(|&(_, h)| h);
        let pos = peers.iter().position(|&(i, _)| i == cur_idx).unwrap_or(0) as isize;
        let n = peers.len() as isize;
        let next_pos = (pos + delta).rem_euclid(n) as usize;
        self.select_match_row(peers[next_pos].0);
    }

    fn doc_minimap_ticks(&self) -> (Vec<(usize, f32, bool)>, f32, f32) {
        let Some(cur_idx) = self.selected_idx else {
            return (Vec::new(), 0.0, 1.0);
        };
        let Some(cur) = self.matches.get(cur_idx) else {
            return (Vec::new(), 0.0, 1.0);
        };
        let file_id = cur.file_id;
        let file_chunks: Vec<usize> = self
            .index
            .chunks
            .iter()
            .filter(|c| c.file_id == file_id)
            .map(|c| c.id)
            .collect();
        let total_chunks = file_chunks.len().max(1);

        let mut ticks = Vec::new();
        for (row_idx, m) in self.matches.iter().enumerate() {
            if m.file_id != file_id {
                continue;
            }
            let frac = if let Some(pos) = file_chunks.iter().position(|&cid| cid == m.hit.chunk_id) {
                if total_chunks > 1 {
                    pos as f32 / (total_chunks - 1) as f32
                } else {
                    0.5
                }
            } else if m.total_hits_in_file > 1 {
                m.hit_index_in_file as f32 / (m.total_hits_in_file - 1) as f32
            } else {
                0.5
            };
            ticks.push((row_idx, frac, row_idx == cur_idx));
        }

        let (vs, vl) = unsafe {
            let vadj =
                gtk_scrolled_window_get_vadjustment(self.text_scroll as *mut GtkScrolledWindow);
            if vadj.is_null() {
                (0.0, 1.0)
            } else {
                let val = gtk_adjustment_get_value(vadj);
                let upper = gtk_adjustment_get_upper(vadj).max(1.0);
                let page = gtk_adjustment_get_page_size(vadj).max(1.0);
                ((val / upper) as f32, (page / upper) as f32)
            }
        };
        (ticks, vs, vl)
    }

    fn set_filter(&mut self, idx: usize) {
        if idx >= self.filter_btns.len() {
            return;
        }
        self.modality_filter = self.filter_btns[idx].0;
        for (i, &(_, btn)) in self.filter_btns.iter().enumerate() {
            if i == idx {
                add_class(btn, "askme-filter-active");
            } else {
                remove_class(btn, "askme-filter-active");
            }
        }
        self.run_search();
    }

    fn current_selected_match(&self) -> Option<&SearchMatch> {
        self.selected_idx.and_then(|i| self.matches.get(i))
    }

    fn update_media_labels(&mut self) {
        if self.player.playing && self.player.shared.finished.load(Ordering::Relaxed) {
            self.player.stop();
            unsafe {
                gtk_button_set_label(self.play_btn as *mut GtkButton, cstr("Play").as_ptr());
            }
        }
        if self.player.source_path.is_some() {
            let pos = self.player.position_sec();
            let dur = self.player.duration_sec;
            let tc = cstr(&format!("{} / {}", format_timestamp(pos), format_timestamp(dur)));
            unsafe { gtk_label_set_text(self.time_lbl as *mut GtkLabel, tc.as_ptr()) };
        }
    }

    fn handle_timeline_click(&mut self, w: *mut GtkWidget, x: f64, y: f64) {
        let Some(cur) = self.current_selected_match().cloned() else {
            return;
        };
        let dur = self.player.duration_sec.max(cur.duration_sec);
        if dur <= 0.1 {
            return;
        }
        let aw = unsafe { gtk_widget_get_allocated_width(w) as f64 };
        let ah = unsafe { gtk_widget_get_allocated_height(w) as f64 };
        let max_pin_y = if ah > 140.0 { 160.0 } else { 32.0 };

        // Check clickable pinpoint marker first: jumps AND selects matching row!
        if let Some(pin_idx) = hit_test_timeline_pin(aw, dur, &cur.file_match_times, x, y, max_pin_y)
        {
            let target_sec = cur.file_match_times[pin_idx];
            if let Some((row_idx, _)) = self
                .matches
                .iter()
                .enumerate()
                .filter(|(_, m)| m.file_id == cur.file_id)
                .min_by(|(_, a), (_, b)| {
                    (a.hit.start_sec - target_sec)
                        .abs()
                        .total_cmp(&(b.hit.start_sec - target_sec).abs())
                })
            {
                self.select_match_row(row_idx);
                return;
            }
        }

        // Otherwise scrub to clicked timestamp (async still frame when video is paused)
        let target_sec = timeline_x_to_sec(aw, dur, x);
        if self.player.playing {
            self.player.seek_to(target_sec);
        } else {
            self.player.base_sec = target_sec.clamp(0.0, (dur - 0.05).max(0.0));
            if self.player.is_video {
                self.spawn_async_preview(
                    PreviewKind::VideoStill,
                    cur.source_path,
                    None,
                    self.player.base_sec,
                );
                unsafe { gtk_widget_queue_draw(self.visual_canvas) };
            }
            self.update_media_labels();
            unsafe {
                gtk_widget_queue_draw(self.timeline_canvas);
                gtk_widget_queue_draw(self.audio_hero_canvas);
            }
        }
    }
}

// --- GTK Signal Callbacks ---

extern "C" fn on_destroy(_w: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        remove_timeout(st.timeout_id);
        st.timeout_id = 0;
        st.player.clear_media();
        gtk_main_quit();
    }
}

extern "C" fn on_tick(data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.tick = st.tick.wrapping_add(1);

        // Drain completed async preview load (always cache valid frames; discard stale display)
        let preview_opt = st.preview_done.lock().ok().and_then(|mut g| g.take());
        if let Some(res) = preview_opt {
            if let Some(ref frame) = res.frame {
                st.cache_preview_insert(res.key, frame.clone());
            }
            if res.gen == st.preview_gen {
                st.preview_loading = false;
                if let Some(frame) = res.frame {
                    if res.kind == PreviewKind::VideoStill && st.player.is_video {
                        if let Ok(mut guard) = st.player.shared.current_frame.lock() {
                            *guard = Some(frame.clone());
                        }
                    }
                    st.static_image = Some(frame);
                    gtk_widget_queue_draw(st.visual_canvas);
                } else if res.kind == PreviewKind::DocumentVisual {
                    // Graceful fallback to text view if visual page couldn't be rendered
                    if let Some(m) = st.current_selected_match().cloned() {
                        if !m.hit.full_text.trim().is_empty() {
                            st.doc_show_text = true;
                            gtk_button_set_label(
                                st.doc_toggle_btn as *mut GtkButton,
                                cstr("Show Visual").as_ptr(),
                            );
                            st.render_text_view(&m);
                            st.set_status("Document visual unavailable — showing extracted text");
                        }
                    }
                } else {
                    gtk_widget_queue_draw(st.visual_canvas);
                }
            }
        }

        // Drain completed background ingestion
        let finished = st.ingest_done.lock().ok().and_then(|mut g| g.take());
        if let Some(done) = finished {
            st.finish_ingestion(done);
        } else if st.ingesting {
            if let Some(ref prog) = st.ingest_progress {
                let d = prog.done_files.load(Ordering::Relaxed);
                let tot = prog.total_files.load(Ordering::Relaxed);
                let queued = match st.job_queue.len() {
                    0 => String::new(),
                    n => format!(" · {n} more queued"),
                };
                if prog.cancel.load(Ordering::Relaxed) && d < tot {
                    st.set_status("Stopping after the current file…");
                } else if d < tot {
                    let name = prog.current_label.lock().map(|g| g.clone()).unwrap_or_default();
                    st.set_status(&format!("Indexing {d}/{tot} · {name}{queued}"));
                } else if tot > 0 {
                    st.set_status(&format!("Preparing search…{queued}"));
                }
            }
        } else if st.tick & 15 == 0 {
            st.update_sync_button();
        }

        gtk_widget_queue_draw(st.mascot_canvas);
        if st.index.files.is_empty() {
            gtk_widget_queue_draw(st.drop_canvas);
        }
        st.update_media_labels();
        if st.player.playing && st.player.source_path.is_some() {
            if st.player.is_video {
                gtk_widget_queue_draw(st.visual_canvas);
                gtk_widget_queue_draw(st.timeline_canvas);
            } else {
                gtk_widget_queue_draw(st.audio_hero_canvas);
            }
        }
    }
    TRUE
}

extern "C" fn on_draw_mascot(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &*(data as *const AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        let mstate = if st.drag_hover {
            MascotState::DragHover
        } else if st.ingesting {
            MascotState::Indexing
        } else if st.tick < st.search_pulse_until {
            MascotState::SearchPulse
        } else {
            MascotState::Idle
        };
        draw_mascot(cr, aw, ah, st.tick, mstate, st.pal());
    }
    FALSE
}

extern "C" fn on_draw_glyph(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        let g = &*(data as *const RowGlyphData);
        let pal = palette(g.dark_flag.get());
        if let Some(ref thumb) = g.thumb {
            draw_thumbnail_tile(cr, aw, ah, &thumb.data, thumb.width, thumb.height, pal);
        } else {
            draw_modality_glyph(cr, aw, ah, g.modality, pal);
        }
    }
    FALSE
}

extern "C" fn on_draw_drop(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &*(data as *const AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        draw_drop_stage(cr, aw, ah, st.tick, st.drag_hover, st.pal());
    }
    FALSE
}

extern "C" fn on_draw_visual(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        let pal = st.pal();

        // Neutral dark viewing matte behind rendered images/video frames
        cairo_set_source_rgba(cr, pal.matte.0, pal.matte.1, pal.matte.2, 1.0);
        cairo_rectangle(cr, 0.0, 0.0, aw, ah);
        cairo_fill(cr);

        let video_frame = if st.player.is_video && st.player.playing {
            st.player
                .shared
                .current_frame
                .lock()
                .ok()
                .and_then(|g| g.clone())
        } else {
            None
        };

        let frame_ref = video_frame.as_ref().or(st.static_image.as_ref());
        if let Some(frame) = frame_ref {
            let rect = cairo_draw_bgra_fit(cr, &frame.data, frame.width, frame.height, aw, ah, 18.0);
            st.last_visual_rect = rect;

            cairo_set_source_rgba(cr, 1.0, 1.0, 1.0, if pal.dark { 0.16 } else { 0.12 });
            cairo_set_line_width(cr, 1.0);
            cairo_rectangle(cr, rect.0 - 0.5, rect.1 - 0.5, rect.2 + 1.0, rect.3 + 1.0);
            cairo_stroke(cr);

            if !st.player.is_video || !st.player.playing {
                draw_pinpoint_overlays(
                    cr,
                    rect,
                    Some((&frame.data, frame.width, frame.height)),
                    &st.overlay_boxes,
                    st.focused_box_idx,
                    pal,
                );
            }
        } else {
            st.last_visual_rect = (0.0, 0.0, 0.0, 0.0);
            let msg = if st.preview_loading {
                "Decoding visual preview…"
            } else {
                "No visual preview available"
            };
            cairo_set_source_rgba(cr, 0.72, 0.77, 0.84, 0.90);
            crate::ui::ffi::cairo_text_centered(
                cr,
                "Nunito Sans",
                13.0,
                false,
                aw * 0.5,
                ah * 0.5,
                msg,
            );
        }
    }
    FALSE
}

extern "C" fn on_draw_timeline(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &*(data as *const AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        if let Some(m) = st.current_selected_match() {
            let eq = st
                .player
                .shared
                .eq_levels
                .lock()
                .map(|g| *g)
                .unwrap_or([0.0; 16]);
            draw_timeline_canvas(
                cr,
                aw,
                ah,
                &m.waveform,
                &m.timeline_heat,
                &m.tracks,
                st.player.duration_sec.max(m.duration_sec),
                st.player.position_sec(),
                m.hit.start_sec,
                &m.file_match_times,
                &eq,
                false,
                st.tick,
                st.pal(),
            );
        }
    }
    FALSE
}

extern "C" fn on_draw_audio_hero(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &*(data as *const AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        if let Some(m) = st.current_selected_match() {
            let eq = st
                .player
                .shared
                .eq_levels
                .lock()
                .map(|g| *g)
                .unwrap_or([0.0; 16]);
            draw_timeline_canvas(
                cr,
                aw,
                ah,
                &m.waveform,
                &m.timeline_heat,
                &m.tracks,
                st.player.duration_sec.max(m.duration_sec),
                st.player.position_sec(),
                m.hit.start_sec,
                &m.file_match_times,
                &eq,
                true,
                st.tick,
                st.pal(),
            );
        }
    }
    FALSE
}

extern "C" fn on_draw_minimap(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &*(data as *const AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        let (raw_ticks, vs, vl) = st.doc_minimap_ticks();
        let pairs: Vec<(f32, bool)> = raw_ticks.iter().map(|&(_, f, a)| (f, a)).collect();
        draw_doc_minimap(cr, aw, ah, &pairs, vs, vl, st.pal());
    }
    FALSE
}

extern "C" fn on_text_scroll_changed(_adj: *mut GtkAdjustment, data: gpointer) {
    unsafe {
        let st = &*(data as *const AppState);
        gtk_widget_queue_draw(st.doc_minimap);
    }
}

extern "C" fn on_minimap_click(w: *mut GtkWidget, ev: gpointer, data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let (_, y, btn) = read_event_button(ev);
        if btn != 1 {
            return FALSE;
        }
        let ah = gtk_widget_get_allocated_height(w) as f64;
        let (raw_ticks, _, _) = st.doc_minimap_ticks();
        let pairs: Vec<(f32, bool)> = raw_ticks.iter().map(|&(_, f, a)| (f, a)).collect();
        if let Some(hit_i) = hit_test_minimap_match(ah, &pairs, y) {
            let row_idx = raw_ticks[hit_i].0;
            st.select_match_row(row_idx);
            return TRUE;
        }
        let frac = minimap_y_to_frac(ah, y) as f64;
        let vadj = gtk_scrolled_window_get_vadjustment(st.text_scroll as *mut GtkScrolledWindow);
        if !vadj.is_null() {
            let upper = gtk_adjustment_get_upper(vadj);
            let page = gtk_adjustment_get_page_size(vadj);
            let target = (frac * upper - page * 0.5).clamp(0.0, (upper - page).max(0.0));
            gtk_adjustment_set_value(vadj, target);
        }
    }
    TRUE
}

extern "C" fn on_timeline_click(w: *mut GtkWidget, ev: gpointer, data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let (x, y, btn) = read_event_button(ev);
        if btn == 1 {
            st.handle_timeline_click(w, x, y);
            return TRUE;
        }
    }
    FALSE
}

extern "C" fn on_visual_click(_w: *mut GtkWidget, ev: gpointer, data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let (x, y, btn) = read_event_button(ev);
        if btn != 1 {
            return FALSE;
        }
        // When paused or viewing an image/doc visual, clicking a box focuses it!
        if (!st.player.is_video || !st.player.playing) && !st.overlay_boxes.is_empty() {
            if let Some(idx) = hit_test_overlay_box(st.last_visual_rect, &st.overlay_boxes, x, y) {
                st.focus_box(idx);
                return TRUE;
            }
        }
        if st.player.is_video {
            st.player.toggle_play_pause();
            let lbl = if st.player.playing { "Pause" } else { "Play" };
            gtk_button_set_label(st.play_btn as *mut GtkButton, cstr(lbl).as_ptr());
            gtk_widget_queue_draw(st.visual_canvas);
        }
    }
    FALSE
}

extern "C" fn on_search_changed(_entry: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.run_search();
    }
}

extern "C" fn on_search_icon_release(
    entry: *mut GtkEntry,
    icon_pos: c_int,
    _ev: gpointer,
    _data: gpointer,
) {
    if icon_pos == GTK_ENTRY_ICON_SECONDARY {
        unsafe { gtk_entry_set_text(entry, cstr("").as_ptr()) };
    }
}

extern "C" fn on_row_selected(_list: *mut GtkWidget, row: *mut GtkListBoxRow, data: gpointer) {
    if row.is_null() {
        return;
    }
    unsafe {
        let st = &mut *(data as *mut AppState);
        if st.suppress_row_select {
            return;
        }
        let idx = gtk_list_box_row_get_index(row);
        if idx >= 0 {
            let u = idx as usize;
            if st.selected_idx != Some(u) {
                st.open_match(u, false);
            }
        }
    }
}

extern "C" fn on_drag_motion(
    w: *mut GtkWidget,
    _ctx: *mut GdkDragContext,
    _x: gint,
    _y: gint,
    _time: guint,
    data: gpointer,
) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        if !st.drag_hover {
            st.drag_hover = true;
            add_class(w, "drag-active");
            gtk_widget_queue_draw(st.drop_canvas);
        }
    }
    FALSE
}

extern "C" fn on_drag_leave(
    w: *mut GtkWidget,
    _ctx: *mut GdkDragContext,
    _time: guint,
    data: gpointer,
) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.drag_hover = false;
        remove_class(w, "drag-active");
        gtk_widget_queue_draw(st.drop_canvas);
    }
}

extern "C" fn on_drag_data(
    w: *mut GtkWidget,
    ctx: *mut GdkDragContext,
    _x: gint,
    _y: gint,
    sel: *const GtkSelectionData,
    _info: c_uint,
    time: guint,
    data: gpointer,
) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.drag_hover = false;
        remove_class(w, "drag-active");
        let paths = extract_dropped_paths(sel);
        let ok = if !paths.is_empty() {
            st.start_ingestion(paths);
            TRUE
        } else {
            FALSE
        };
        gtk_drag_finish(ctx, ok, FALSE, time);
    }
}

extern "C" fn on_add_files(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let paths = open_native_chooser(st.window as *mut GtkWindow, false);
        st.start_ingestion(paths);
    }
}

extern "C" fn on_add_folder(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let paths = open_native_chooser(st.window as *mut GtkWindow, true);
        st.start_ingestion(paths);
    }
}

extern "C" fn on_sync(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        if st.ingesting {
            st.stop_job();
        } else {
            st.start_job(IndexJob::Sync);
        }
    }
}

extern "C" fn on_remove(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        if let Some(path) = st.current_selected_match().map(|m| PathBuf::from(&m.source_path)) {
            st.start_job(IndexJob::Remove(path));
        }
    }
}

extern "C" fn on_clear(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.player.clear_media();
        st.preview_cache.clear();
        st.preview_cache_order.clear();
        st.index.clear();
        let _ = save_index(&st.index, &st.index_path);
        st.set_status("Index cleared · Drop new files anytime");
        st.refresh_corpus_view();
    }
}

extern "C" fn on_toggle_theme(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        (&mut *(data as *mut AppState)).toggle_theme();
    }
}

extern "C" fn on_toggle_doc_view(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.doc_show_text = !st.doc_show_text;
        if let Some(idx) = st.selected_idx {
            st.open_match(idx, true);
        }
    }
}

extern "C" fn on_prev_hit(_btn: *mut GtkWidget, data: gpointer) {
    unsafe { (&mut *(data as *mut AppState)).navigate_match_in_file(-1) };
}

extern "C" fn on_next_hit(_btn: *mut GtkWidget, data: gpointer) {
    unsafe { (&mut *(data as *mut AppState)).navigate_match_in_file(1) };
}

extern "C" fn on_play_toggle(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.player.toggle_play_pause();
        let lbl = if st.player.playing { "Pause" } else { "Play" };
        gtk_button_set_label(st.play_btn as *mut GtkButton, cstr(lbl).as_ptr());
        gtk_widget_queue_draw(st.visual_canvas);
    }
}

extern "C" fn on_seek_back(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let p = (st.player.position_sec() - 5.0).max(0.0);
        if st.player.playing {
            st.player.seek_to(p);
        } else {
            st.player.base_sec = p;
            if let Some(m) = st.current_selected_match().cloned() {
                if st.player.is_video {
                    st.spawn_async_preview(PreviewKind::VideoStill, m.source_path, None, p);
                }
            }
            st.update_media_labels();
            gtk_widget_queue_draw(st.timeline_canvas);
            gtk_widget_queue_draw(st.audio_hero_canvas);
        }
    }
}

extern "C" fn on_seek_fwd(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let p = (st.player.position_sec() + 5.0).min(st.player.duration_sec);
        if st.player.playing {
            st.player.seek_to(p);
        } else {
            st.player.base_sec = p;
            if let Some(m) = st.current_selected_match().cloned() {
                if st.player.is_video {
                    st.spawn_async_preview(PreviewKind::VideoStill, m.source_path, None, p);
                }
            }
            st.update_media_labels();
            gtk_widget_queue_draw(st.timeline_canvas);
            gtk_widget_queue_draw(st.audio_hero_canvas);
        }
    }
}

extern "C" fn on_mute_toggle(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.player.toggle_mute();
        let lbl = if st.player.muted { "Muted" } else { "Audio On" };
        gtk_button_set_label(st.mute_btn as *mut GtkButton, cstr(lbl).as_ptr());
    }
}

extern "C" fn on_open_external_any(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        if let Some(m) = st.current_selected_match().cloned() {
            if matches!(m.modality, Modality::Audio | Modality::Video) {
                st.player.stop();
                gtk_button_set_label(st.play_btn as *mut GtkButton, cstr("Play").as_ptr());
                st.player.open_external_mpv();
            } else {
                let _ = Command::new("xdg-open")
                    .arg(&m.source_path)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn();
            }
        }
    }
}

extern "C" fn on_key_press(_w: *mut GtkWidget, ev: gpointer, data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let (raw_kv, state) = read_event_key(ev);
        // Normalize case so CapsLock never breaks shortcuts
        let keyval = keyval_to_lower(raw_kv);
        let ctrl = (state & GDK_CONTROL_MASK) != 0;
        let shift = (state & GDK_SHIFT_MASK) != 0;
        let entry_focused = gtk_widget_has_focus(st.search_entry) != 0;
        let text_focused = gtk_widget_has_focus(st.text_view) != 0;

        if ctrl && (keyval == GDK_KEY_F || keyval == GDK_KEY_K) && !st.index.files.is_empty() {
            gtk_widget_grab_focus(st.search_entry);
            gtk_editable_select_region(st.search_entry as gpointer, 0, -1);
            return TRUE;
        }
        if ctrl && keyval == GDK_KEY_O {
            let paths = open_native_chooser(st.window as *mut GtkWindow, shift);
            st.start_ingestion(paths);
            return TRUE;
        }
        if keyval == GDK_KEY_F5 && !st.ingesting {
            st.start_job(IndexJob::Sync);
            return TRUE;
        }
        if ctrl && keyval == GDK_KEY_Q {
            st.player.clear_media();
            gtk_main_quit();
            return TRUE;
        }
        if !ctrl && !entry_focused && !text_focused && keyval == GDK_KEY_D {
            st.toggle_theme();
            return TRUE;
        }
        if keyval == GDK_KEY_ESCAPE {
            if !st.current_query().is_empty() {
                gtk_entry_set_text(st.search_entry as *mut GtkEntry, cstr("").as_ptr());
            } else if st.player.playing {
                st.player.stop();
                gtk_button_set_label(st.play_btn as *mut GtkButton, cstr("Play").as_ptr());
            }
            return TRUE;
        }
        if keyval == GDK_KEY_DOWN && !text_focused && !st.matches.is_empty() {
            let next = st
                .selected_idx
                .map(|i| (i + 1).min(st.matches.len() - 1))
                .unwrap_or(0);
            st.select_match_row(next);
            return TRUE;
        }
        if keyval == GDK_KEY_UP && !text_focused && !st.matches.is_empty() {
            let prev = st.selected_idx.map(|i| i.saturating_sub(1)).unwrap_or(0);
            st.select_match_row(prev);
            return TRUE;
        }
        if keyval == GDK_KEY_SPACE
            && !entry_focused
            && !text_focused
            && st.player.source_path.is_some()
        {
            st.player.toggle_play_pause();
            let lbl = if st.player.playing { "Pause" } else { "Play" };
            gtk_button_set_label(st.play_btn as *mut GtkButton, cstr(lbl).as_ptr());
            gtk_widget_queue_draw(st.visual_canvas);
            return TRUE;
        }
    }
    FALSE
}

extern "C" fn on_filter_0(_b: *mut GtkWidget, d: gpointer) {
    unsafe { (&mut *(d as *mut AppState)).set_filter(0) };
}
extern "C" fn on_filter_1(_b: *mut GtkWidget, d: gpointer) {
    unsafe { (&mut *(d as *mut AppState)).set_filter(1) };
}
extern "C" fn on_filter_2(_b: *mut GtkWidget, d: gpointer) {
    unsafe { (&mut *(d as *mut AppState)).set_filter(2) };
}
extern "C" fn on_filter_3(_b: *mut GtkWidget, d: gpointer) {
    unsafe { (&mut *(d as *mut AppState)).set_filter(3) };
}
extern "C" fn on_filter_4(_b: *mut GtkWidget, d: gpointer) {
    unsafe { (&mut *(d as *mut AppState)).set_filter(4) };
}
extern "C" fn on_filter_5(_b: *mut GtkWidget, d: gpointer) {
    unsafe { (&mut *(d as *mut AppState)).set_filter(5) };
}
