//! Native Linux GTK 3 Cyberpunk Neon GUI for AskMe.
//!
//! ## UX & Interaction Flow
//! 1. **Drag & Drop Anywhere** onto the window (files, folders, ZIP/TAR/7z
//!    archives, PDF, DOCX, PPTX, XLSX, code, images, audio, video) or use
//!    `Ctrl+O` / `Ctrl+Shift+O`.
//! 2. **Parallel Background Ingestion** encodes all chunks using AskMe's custom
//!    neural networks while the header Cyber-Owl mascot scans and the bottom
//!    status strip reports live throughput.
//! 3. **Instant Search-as-You-Type** across all indexed modalities with optional
//!    modality filter pills (`All`, `Docs`, `Code`, `Image`, `Audio`, `Video`).
//! 4. **Contextual Instant-Jump Inspector**:
//!    - Clicking any text/code/DOCX/PPTX/PDF result scrolls directly to the
//!      matched passage and highlights the section + matched words/synonyms.
//!    - Clicking any video result opens the built-in inline cyberpunk video
//!      player right at the matched second (e.g. `00:44`) with a magenta
//!      relevance heatmap timeline and synchronized audio.
//!    - Clicking any audio result opens the inline cyberpunk waveform + live
//!      16-band pixel EQ player starting right at the matched second.
//!    - Clicking any image result displays the image with a crisp targeting
//!      reticle around the neural salient foreground region.

#![allow(unsafe_code)]

pub(crate) mod ffi;
pub(crate) mod pixel;
pub(crate) mod theme;

use std::ffi::CStr;
use std::os::raw::{c_char, c_uint};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::index::store::{default_index_path, load_index, save_index};
use crate::index::{AskMeIndex, FileSearchResult};
use crate::ingest::media::decode_image_preview;
use crate::ingest::{format_timestamp, ingest_paths_parallel, IngestProgress, IngestedFile};
use crate::media::{BgraFrame, MediaPlayer};
use crate::ml::{AskMeEncoder, Modality};
use crate::ui::ffi::*;
use crate::ui::pixel::{
    draw_drop_stage, draw_mascot, draw_modality_glyph, draw_object_boxes, draw_salient_reticle,
    draw_timeline_canvas, draw_track_stripes, MascotState,
};
use crate::ui::theme::{BG_GROUND, CYBERPUNK_CSS, INK_MUTED, NEON_CYAN};

/// Optional startup configuration for launching the GUI (also supports CLI
/// flags like `--query`, `--select`, and `--screenshot-out` for deterministic
/// visual verification!).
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
    /// Window width override (default `1180`).
    pub width: Option<i32>,
    /// Window height override (default `740`).
    pub height: Option<i32>,
    /// Start muted (useful for automated headless screenshot verification).
    pub start_muted: bool,
}

/// Completed background ingestion payload drained safely on the GTK main thread.
struct IngestDone {
    files: Vec<IngestedFile>,
    elapsed_ms: u128,
}

/// All live GUI state owned exclusively on the GTK main thread (accessed via
/// `Box::into_raw` pointer passed to GTK signal callbacks).
struct AppState {
    encoder: Arc<AskMeEncoder>,
    index: AskMeIndex,
    index_path: PathBuf,
    results: Vec<FileSearchResult>,
    selected_idx: Option<usize>,
    selected_hit_idx: usize,
    modality_filter: Option<Modality>,
    player: MediaPlayer,
    static_image: Option<BgraFrame>,
    salient_box: [f32; 4],

    // Animation & interaction state
    tick: u64,
    drag_hover: bool,
    search_pulse_until: u64,
    ingesting: bool,
    ingest_progress: Option<Arc<IngestProgress>>,
    ingest_done: Arc<Mutex<Option<IngestDone>>>,
    pending_initial_query: Option<String>,
    pending_initial_select: Option<usize>,

    // GTK widgets
    window: *mut GtkWidget,
    mascot_canvas: *mut GtkWidget,
    counter_lbl: *mut GtkWidget,
    add_files_btn: *mut GtkWidget,
    clear_btn: *mut GtkWidget,
    search_entry: *mut GtkWidget,
    filter_btns: Vec<(Option<Modality>, *mut GtkWidget)>,
    main_stack: *mut GtkWidget,
    drop_canvas: *mut GtkWidget,
    result_list: *mut GtkWidget,
    inspector_title: *mut GtkWidget,
    inspector_meta: *mut GtkWidget,
    inspector_reason: *mut GtkWidget,
    hit_nav_box: *mut GtkWidget,
    hit_count_lbl: *mut GtkWidget,
    preview_stack: *mut GtkWidget,
    text_view: *mut GtkWidget,
    text_buf: *mut GtkTextBuffer,
    visual_canvas: *mut GtkWidget,
    timeline_canvas: *mut GtkWidget,
    audio_hero_canvas: *mut GtkWidget,
    media_bar: *mut GtkWidget,
    play_btn: *mut GtkWidget,
    mute_btn: *mut GtkWidget,
    time_lbl: *mut GtkWidget,
    status_lbl: *mut GtkWidget,
}

/// Launches AskMe's native Linux GTK 3 desktop application.
pub fn run_gui(opts: GuiOptions) {
    unsafe {
        gtk_init(ptr::null_mut(), ptr::null_mut());
    }
    install_css(CYBERPUNK_CSS);

    let encoder = Arc::new(AskMeEncoder::new());
    let index_path = opts.index_path.unwrap_or_else(default_index_path);
    let index = load_index(&index_path).unwrap_or_else(|_| AskMeIndex::new());

    let mut player = MediaPlayer::new();
    player.muted = opts.start_muted;

    // Build GTK widget hierarchy
    let window = unsafe { gtk_window_new(GTK_WINDOW_TOPLEVEL) };
    let title_c = cstr("AskMe");
    unsafe {
        gtk_window_set_title(window as *mut GtkWindow, title_c.as_ptr());
        gtk_window_set_default_size(
            window as *mut GtkWindow,
            opts.width.unwrap_or(1180),
            opts.height.unwrap_or(740),
        );
        gtk_widget_add_events(window, GDK_KEY_PRESS_MASK);
        // Attempt to load installed SVG app icon if present
        for icon_path in [
            "assets/askme.svg",
            "/home/yemre/.local/share/icons/hicolor/scalable/apps/askme.svg",
        ] {
            if std::path::Path::new(icon_path).exists() {
                let ic = cstr(icon_path);
                let _ = gtk_window_set_icon_from_file(window as *mut GtkWindow, ic.as_ptr(), ptr::null_mut());
                break;
            }
        }
    }
    add_class(window, "askme-window");

    let root = unsafe { gtk_box_new(GTK_ORIENTATION_VERTICAL, 0) };
    unsafe { gtk_container_add(window as *mut GtkContainer, root) };

    // --- 1. Minimal Top Bar ---
    let topbar = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10) };
    add_class(topbar, "askme-topbar");

    let mascot_canvas = unsafe { gtk_drawing_area_new() };
    unsafe { gtk_widget_set_size_request(mascot_canvas, 34, 30) };

    let brand_lbl = unsafe { gtk_label_new(cstr("AskMe").as_ptr()) };
    add_class(brand_lbl, "askme-brand");

    let counter_lbl = unsafe { gtk_label_new(cstr("0 files · 0 chunks").as_ptr()) };
    add_class(counter_lbl, "askme-counter");

    let add_files_btn = unsafe { gtk_button_new_with_label(cstr("+ Files").as_ptr()) };
    add_class(add_files_btn, "askme-btn");
    add_class(add_files_btn, "askme-btn-accent");
    unsafe { gtk_widget_set_tooltip_text(add_files_btn, cstr("Add files (Ctrl+O)").as_ptr()) };

    let add_folder_btn = unsafe { gtk_button_new_with_label(cstr("+ Folder").as_ptr()) };
    add_class(add_folder_btn, "askme-btn");
    unsafe { gtk_widget_set_tooltip_text(add_folder_btn, cstr("Add folder recursively (Ctrl+Shift+O)").as_ptr()) };

    let clear_btn = unsafe { gtk_button_new_with_label(cstr("Clear").as_ptr()) };
    add_class(clear_btn, "askme-btn");
    add_class(clear_btn, "askme-btn-danger");

    unsafe {
        gtk_box_pack_start(topbar as *mut GtkBox, mascot_canvas, FALSE, FALSE, 0);
        gtk_box_pack_start(topbar as *mut GtkBox, brand_lbl, FALSE, FALSE, 2);
        gtk_box_pack_start(topbar as *mut GtkBox, counter_lbl, FALSE, FALSE, 8);
        gtk_box_pack_end(topbar as *mut GtkBox, clear_btn, FALSE, FALSE, 0);
        gtk_box_pack_end(topbar as *mut GtkBox, add_folder_btn, FALSE, FALSE, 0);
        gtk_box_pack_end(topbar as *mut GtkBox, add_files_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(root as *mut GtkBox, topbar, FALSE, FALSE, 0);
    }

    // --- 2. Command Search Bar + Modality Filter Strip ---
    let search_bar = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10) };
    add_class(search_bar, "askme-search-bar");

    let search_entry = unsafe { gtk_entry_new() };
    add_class(search_entry, "askme-search");
    unsafe {
        gtk_entry_set_placeholder_text(
            search_entry as *mut GtkEntry,
            cstr("Ask anything across dropped files… e.g. \"bird at night and angry\"").as_ptr(),
        );
        gtk_widget_set_hexpand(search_entry, TRUE);
        gtk_box_pack_start(search_bar as *mut GtkBox, search_entry, TRUE, TRUE, 0);
    }

    let filter_box = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4) };
    let filter_defs: [(Option<Modality>, &str); 6] = [
        (None, "All"),
        (Some(Modality::Document), "Docs"),
        (Some(Modality::Code), "Code"),
        (Some(Modality::Image), "Image"),
        (Some(Modality::Audio), "Audio"),
        (Some(Modality::Video), "Video"),
    ];
    let mut filter_btns = Vec::new();
    for (idx, (m, label)) in filter_defs.iter().enumerate() {
        let btn = unsafe { gtk_button_new_with_label(cstr(label).as_ptr()) };
        add_class(btn, "askme-filter");
        if idx == 0 {
            add_class(btn, "askme-filter-active");
        }
        unsafe { gtk_box_pack_start(filter_box as *mut GtkBox, btn, FALSE, FALSE, 0) };
        filter_btns.push((*m, btn));
    }
    unsafe {
        gtk_box_pack_end(search_bar as *mut GtkBox, filter_box, FALSE, FALSE, 0);
        gtk_box_pack_start(root as *mut GtkBox, search_bar, FALSE, FALSE, 0);
    }

    // --- 3. Main Stack: Empty Drop Stage <-> Split Master/Inspector Workbench ---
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

    // Split Paned Workbench
    let paned = unsafe { gtk_paned_new(GTK_ORIENTATION_HORIZONTAL) };
    unsafe { gtk_paned_set_position(paned as *mut GtkPaned, 420) };

    // Left Pane: Ranked Results List
    let left_scroll = unsafe { gtk_scrolled_window_new(ptr::null_mut(), ptr::null_mut()) };
    add_class(left_scroll, "askme-left-pane");
    unsafe {
        gtk_scrolled_window_set_policy(
            left_scroll as *mut GtkScrolledWindow,
            GTK_POLICY_NEVER,
            GTK_POLICY_AUTOMATIC,
        );
    }
    let result_list = unsafe { gtk_list_box_new() };
    add_class(result_list, "askme-list");
    unsafe {
        gtk_list_box_set_selection_mode(result_list as *mut GtkListBox, GTK_SELECTION_SINGLE);
        gtk_container_add(left_scroll as *mut GtkContainer, result_list);
        gtk_paned_pack1(paned as *mut GtkPaned, left_scroll, TRUE, FALSE);
    }

    // Right Pane: Contextual Instant-Jump Inspector
    let right_box = unsafe { gtk_box_new(GTK_ORIENTATION_VERTICAL, 0) };
    add_class(right_box, "askme-right-pane");

    let insp_head = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10) };
    add_class(insp_head, "askme-inspector-head");

    let insp_titles = unsafe { gtk_box_new(GTK_ORIENTATION_VERTICAL, 2) };
    let inspector_title = unsafe { gtk_label_new(cstr("Select a match to inspect").as_ptr()) };
    add_class(inspector_title, "askme-inspector-title");
    let inspector_meta = unsafe { gtk_label_new(cstr("").as_ptr()) };
    add_class(inspector_meta, "askme-inspector-meta");
    let inspector_reason = unsafe { gtk_label_new(cstr("").as_ptr()) };
    add_class(inspector_reason, "askme-inspector-reason");
    unsafe {
        gtk_label_set_xalign(inspector_title as *mut GtkLabel, 0.0);
        gtk_label_set_ellipsize(inspector_title as *mut GtkLabel, PANGO_ELLIPSIZE_END);
        gtk_label_set_xalign(inspector_meta as *mut GtkLabel, 0.0);
        gtk_label_set_ellipsize(inspector_meta as *mut GtkLabel, PANGO_ELLIPSIZE_END);
        gtk_label_set_xalign(inspector_reason as *mut GtkLabel, 0.0);
        gtk_label_set_ellipsize(inspector_reason as *mut GtkLabel, PANGO_ELLIPSIZE_END);
        gtk_box_pack_start(insp_titles as *mut GtkBox, inspector_title, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_titles as *mut GtkBox, inspector_meta, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_titles as *mut GtkBox, inspector_reason, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_head as *mut GtkBox, insp_titles, TRUE, TRUE, 0);
    }

    // Next / Prev match moment stepper + Open External button in inspector header
    let insp_actions = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6) };
    let open_ext_btn = unsafe { gtk_button_new_with_label(cstr("Open").as_ptr()) };
    add_class(open_ext_btn, "askme-btn");
    let hit_nav_box = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4) };
    let prev_hit_btn = unsafe { gtk_button_new_with_label(cstr("‹").as_ptr()) };
    add_class(prev_hit_btn, "askme-btn");
    let hit_count_lbl = unsafe { gtk_label_new(cstr("1/1").as_ptr()) };
    add_class(hit_count_lbl, "askme-counter");
    let next_hit_btn = unsafe { gtk_button_new_with_label(cstr("›").as_ptr()) };
    add_class(next_hit_btn, "askme-btn");
    unsafe {
        gtk_widget_set_valign(insp_actions, GTK_ALIGN_CENTER);
        gtk_box_pack_start(hit_nav_box as *mut GtkBox, prev_hit_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(hit_nav_box as *mut GtkBox, hit_count_lbl, FALSE, FALSE, 2);
        gtk_box_pack_start(hit_nav_box as *mut GtkBox, next_hit_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_actions as *mut GtkBox, hit_nav_box, FALSE, FALSE, 0);
        gtk_box_pack_start(insp_actions as *mut GtkBox, open_ext_btn, FALSE, FALSE, 0);
        gtk_box_pack_end(insp_head as *mut GtkBox, insp_actions, FALSE, FALSE, 0);
        gtk_box_pack_start(right_box as *mut GtkBox, insp_head, FALSE, FALSE, 0);
    }

    // Contextual Preview Stack: `text`, `visual` (Image/Video), `audio`
    let preview_stack = unsafe { gtk_stack_new() };
    unsafe {
        gtk_widget_set_vexpand(preview_stack, TRUE);
        gtk_widget_set_hexpand(preview_stack, TRUE);
    }

    // Preview 1: Highlighted Document / Code Reader
    let text_scroll = unsafe { gtk_scrolled_window_new(ptr::null_mut(), ptr::null_mut()) };
    unsafe {
        gtk_scrolled_window_set_policy(
            text_scroll as *mut GtkScrolledWindow,
            GTK_POLICY_AUTOMATIC,
            GTK_POLICY_AUTOMATIC,
        );
    }
    let text_view = unsafe { gtk_text_view_new() };
    add_class(text_view, "askme-reader");
    let text_buf = unsafe { gtk_text_view_get_buffer(text_view as *mut GtkTextView) };
    unsafe {
        gtk_text_view_set_editable(text_view as *mut GtkTextView, FALSE);
        gtk_text_view_set_cursor_visible(text_view as *mut GtkTextView, FALSE);
        gtk_text_view_set_wrap_mode(text_view as *mut GtkTextView, GTK_WRAP_WORD_CHAR);
        gtk_text_view_set_left_margin(text_view as *mut GtkTextView, 16);
        gtk_text_view_set_right_margin(text_view as *mut GtkTextView, 16);
        gtk_text_view_set_top_margin(text_view as *mut GtkTextView, 14);
        gtk_text_view_set_bottom_margin(text_view as *mut GtkTextView, 14);
        gtk_text_view_set_pixels_above_lines(text_view as *mut GtkTextView, 3);
        gtk_text_view_set_pixels_below_lines(text_view as *mut GtkTextView, 5);
        gtk_text_view_set_pixels_inside_wrap(text_view as *mut GtkTextView, 5);

        // Create refined, high-legibility cyberpunk highlight tags
        let t_pass = cstr("passage_hl");
        let p_bg = cstr("background");
        let v_bg = cstr("#112131");
        let _ = gtk_text_buffer_create_tag(
            text_buf,
            t_pass.as_ptr(),
            p_bg.as_ptr(),
            v_bg.as_ptr(),
            ptr::null::<c_char>(),
        );

        let t_term = cstr("term_hl");
        let p_fg = cstr("foreground");
        let v_fg = cstr("#00E5FF");
        let v_tbg = cstr("#0B3040");
        let p_wt = cstr("weight");
        let _ = gtk_text_buffer_create_tag(
            text_buf,
            t_term.as_ptr(),
            p_fg.as_ptr(),
            v_fg.as_ptr(),
            p_bg.as_ptr(),
            v_tbg.as_ptr(),
            p_wt.as_ptr(),
            700 as std::os::raw::c_int,
            ptr::null::<c_char>(),
        );

        gtk_container_add(text_scroll as *mut GtkContainer, text_view);
        gtk_stack_add_named(preview_stack as *mut GtkStack, text_scroll, cstr("text").as_ptr());
    }

    // Preview 2: Inline Image & Video Player Canvas + Heatmap Timeline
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
        gtk_widget_set_size_request(timeline_canvas, -1, 56);
        gtk_widget_add_events(timeline_canvas, GDK_BUTTON_PRESS_MASK | GDK_POINTER_MOTION_MASK);
        gtk_box_pack_start(visual_vbox as *mut GtkBox, timeline_canvas, FALSE, FALSE, 0);
        gtk_stack_add_named(preview_stack as *mut GtkStack, visual_vbox, cstr("visual").as_ptr());
    }

    // Preview 3: Inline Audio Waveform + Live 16-Band Pixel EQ Player
    let audio_hero_canvas = unsafe { gtk_drawing_area_new() };
    unsafe {
        gtk_widget_set_vexpand(audio_hero_canvas, TRUE);
        gtk_widget_set_hexpand(audio_hero_canvas, TRUE);
        gtk_widget_add_events(audio_hero_canvas, GDK_BUTTON_PRESS_MASK | GDK_POINTER_MOTION_MASK);
        gtk_stack_add_named(preview_stack as *mut GtkStack, audio_hero_canvas, cstr("audio").as_ptr());
    }

    unsafe { gtk_box_pack_start(right_box as *mut GtkBox, preview_stack, TRUE, TRUE, 0) };

    // Media Control Bar (Play/Pause, Jump-to-Match, ±5s, Timecode, Mute, External mpv)
    let media_bar = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6) };
    add_class(media_bar, "askme-media-bar");
    let play_btn = unsafe { gtk_button_new_with_label(cstr("▶ Play").as_ptr()) };
    add_class(play_btn, "askme-btn");
    add_class(play_btn, "askme-btn-accent");
    let jump_match_btn = unsafe { gtk_button_new_with_label(cstr("@ Match").as_ptr()) };
    add_class(jump_match_btn, "askme-btn");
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
    let mpv_btn = unsafe { gtk_button_new_with_label(cstr("External").as_ptr()) };
    add_class(mpv_btn, "askme-btn");

    unsafe {
        gtk_box_pack_start(media_bar as *mut GtkBox, play_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(media_bar as *mut GtkBox, jump_match_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(media_bar as *mut GtkBox, back5_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(media_bar as *mut GtkBox, fwd5_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(media_bar as *mut GtkBox, time_lbl, TRUE, FALSE, 8);
        gtk_box_pack_end(media_bar as *mut GtkBox, mpv_btn, FALSE, FALSE, 0);
        gtk_box_pack_end(media_bar as *mut GtkBox, mute_btn, FALSE, FALSE, 0);
        gtk_box_pack_start(right_box as *mut GtkBox, media_bar, FALSE, FALSE, 0);

        gtk_paned_pack2(paned as *mut GtkPaned, right_box, TRUE, FALSE);
        gtk_stack_add_named(main_stack as *mut GtkStack, paned, cstr("bench").as_ptr());
        gtk_box_pack_start(root as *mut GtkBox, main_stack, TRUE, TRUE, 0);
    }

    // --- 4. Bottom Status Strip ---
    let status_bar = unsafe { gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10) };
    add_class(status_bar, "askme-statusbar");
    let status_lbl = unsafe { gtk_label_new(cstr("Ready").as_ptr()) };
    add_class(status_lbl, "askme-status-text");
    let credit_lbl = unsafe {
        gtk_label_new(
            cstr("a project by yunusemrevurgun.com, part of his Penguin Apps collection").as_ptr(),
        )
    };
    add_class(credit_lbl, "askme-status-text");
    unsafe {
        gtk_label_set_xalign(status_lbl as *mut GtkLabel, 0.0);
        gtk_label_set_xalign(credit_lbl as *mut GtkLabel, 1.0);
        gtk_box_pack_start(status_bar as *mut GtkBox, status_lbl, TRUE, TRUE, 0);
        gtk_box_pack_end(status_bar as *mut GtkBox, credit_lbl, FALSE, FALSE, 0);
        gtk_box_pack_start(root as *mut GtkBox, status_bar, FALSE, FALSE, 0);
    }

    // Configure native Drag-and-Drop on the entire window
    let uri_target = cstr("text/uri-list");
    let target_entry = GtkTargetEntry {
        target: uri_target.as_ptr(),
        flags: 0,
        info: 0,
    };
    unsafe {
        gtk_drag_dest_set(window, GTK_DEST_DEFAULT_ALL, &target_entry, 1, GDK_ACTION_COPY);
    }

    // Allocate shared UI state on heap for GTK callbacks
    let state = Box::new(AppState {
        encoder,
        index,
        index_path,
        results: Vec::new(),
        selected_idx: None,
        selected_hit_idx: 0,
        modality_filter: None,
        player,
        static_image: None,
        salient_box: [0.0; 4],
        tick: 0,
        drag_hover: false,
        search_pulse_until: 0,
        ingesting: false,
        ingest_progress: None,
        ingest_done: Arc::new(Mutex::new(None)),
        pending_initial_query: opts.initial_query.clone(),
        pending_initial_select: opts.initial_select,
        window,
        mascot_canvas,
        counter_lbl,
        add_files_btn,
        clear_btn,
        search_entry,
        filter_btns: filter_btns.clone(),
        main_stack,
        drop_canvas,
        result_list,
        inspector_title,
        inspector_meta,
        inspector_reason,
        hit_nav_box,
        hit_count_lbl,
        preview_stack,
        text_view,
        text_buf,
        visual_canvas,
        timeline_canvas,
        audio_hero_canvas,
        media_bar,
        play_btn,
        mute_btn,
        time_lbl,
        status_lbl,
    });
    let state_ptr = Box::into_raw(state);

    // Connect all GTK signals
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
    connect_signal(timeline_canvas as gpointer, "button-press-event", on_timeline_seek as gpointer, state_ptr as gpointer);
    connect_signal(audio_hero_canvas as gpointer, "draw", on_draw_audio_hero as gpointer, state_ptr as gpointer);
    connect_signal(audio_hero_canvas as gpointer, "button-press-event", on_timeline_seek as gpointer, state_ptr as gpointer);

    connect_signal(search_entry as gpointer, "changed", on_search_changed as gpointer, state_ptr as gpointer);
    connect_signal(result_list as gpointer, "row-selected", on_row_selected as gpointer, state_ptr as gpointer);
    connect_signal(add_files_btn as gpointer, "clicked", on_add_files as gpointer, state_ptr as gpointer);
    connect_signal(add_folder_btn as gpointer, "clicked", on_add_folder as gpointer, state_ptr as gpointer);
    connect_signal(clear_btn as gpointer, "clicked", on_clear as gpointer, state_ptr as gpointer);
    connect_signal(prev_hit_btn as gpointer, "clicked", on_prev_hit as gpointer, state_ptr as gpointer);
    connect_signal(next_hit_btn as gpointer, "clicked", on_next_hit as gpointer, state_ptr as gpointer);
    connect_signal(open_ext_btn as gpointer, "clicked", on_open_external_any as gpointer, state_ptr as gpointer);
    connect_signal(play_btn as gpointer, "clicked", on_play_toggle as gpointer, state_ptr as gpointer);
    connect_signal(jump_match_btn as gpointer, "clicked", on_jump_match as gpointer, state_ptr as gpointer);
    connect_signal(back5_btn as gpointer, "clicked", on_seek_back as gpointer, state_ptr as gpointer);
    connect_signal(fwd5_btn as gpointer, "clicked", on_seek_fwd as gpointer, state_ptr as gpointer);
    connect_signal(mute_btn as gpointer, "clicked", on_mute_toggle as gpointer, state_ptr as gpointer);
    connect_signal(mpv_btn as gpointer, "clicked", on_open_mpv as gpointer, state_ptr as gpointer);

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
        let st = &mut *state_ptr;
        st.refresh_corpus_view();
        if !opts.initial_paths.is_empty() {
            st.start_ingestion(opts.initial_paths);
        } else if let Some(q) = st.pending_initial_query.take() {
            let cq = cstr(&q);
            gtk_entry_set_text(st.search_entry as *mut GtkEntry, cq.as_ptr());
            if let Some(sel) = st.pending_initial_select.take() {
                st.select_result_row(sel);
            }
        }
        // Unified 30 Hz animation + video playback + background ingest poller
        g_timeout_add(33, on_tick, state_ptr as gpointer);
        gtk_main();
        // Clean teardown of state & background child processes
        let boxed = Box::from_raw(state_ptr);
        drop(boxed);
    }
}

impl AppState {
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

    fn start_ingestion(&mut self, paths: Vec<PathBuf>) {
        if paths.is_empty() || self.ingesting {
            return;
        }
        self.ingesting = true;
        let progress = Arc::new(IngestProgress::default());
        self.ingest_progress = Some(Arc::clone(&progress));
        let done_slot = Arc::clone(&self.ingest_done);
        let encoder = Arc::clone(&self.encoder);
        self.set_status("Scanning and encoding dropped inputs…");

        std::thread::spawn(move || {
            let t0 = Instant::now();
            let files = ingest_paths_parallel(&paths, &encoder, Some(progress));
            let elapsed_ms = t0.elapsed().as_millis();
            if let Ok(mut guard) = done_slot.lock() {
                *guard = Some(IngestDone { files, elapsed_ms });
            }
        });
    }

    fn finish_ingestion(&mut self, done: IngestDone) {
        self.ingesting = false;
        self.ingest_progress = None;
        let added_files = done.files.len();
        let added_chunks: usize = done.files.iter().map(|f| f.chunks.len()).sum();
        self.index.upsert_files(done.files);
        let _ = save_index(&self.index, &self.index_path);
        let kb = (self.index.vector_bytes() as f32) / 1024.0;
        self.set_status(&format!(
            "Indexed +{added_files} files ({added_chunks} chunks) in {} ms · {kb:.1} KB quantized vectors",
            done.elapsed_ms
        ));
        self.search_pulse_until = self.tick + 24;
        self.refresh_corpus_view();

        if let Some(q) = self.pending_initial_query.take() {
            let cq = cstr(&q);
            unsafe { gtk_entry_set_text(self.search_entry as *mut GtkEntry, cq.as_ptr()) };
        }
        if let Some(sel) = self.pending_initial_select.take() {
            self.select_result_row(sel);
        }
    }

    fn refresh_corpus_view(&mut self) {
        let (nf, nc) = self.index.counts();
        let c_txt = cstr(&format!("{nf} files · {nc} chunks"));
        unsafe { gtk_label_set_text(self.counter_lbl as *mut GtkLabel, c_txt.as_ptr()) };

        if nf == 0 {
            self.player.stop();
            self.results.clear();
            self.selected_idx = None;
            add_class(self.add_files_btn, "askme-btn-accent");
            unsafe {
                gtk_widget_hide(self.clear_btn);
                gtk_stack_set_visible_child_name(
                    self.main_stack as *mut GtkStack,
                    cstr("drop").as_ptr(),
                );
            }
        } else {
            remove_class(self.add_files_btn, "askme-btn-accent");
            unsafe {
                gtk_widget_show(self.clear_btn);
                gtk_stack_set_visible_child_name(
                    self.main_stack as *mut GtkStack,
                    cstr("bench").as_ptr(),
                );
            }
            self.run_search();
        }
    }

    fn run_search(&mut self) {
        let query = self.current_query();
        let t0 = Instant::now();
        self.results = self
            .index
            .search(&query, &self.encoder, self.modality_filter, 64);
        let us = t0.elapsed().as_micros();

        if !query.trim().is_empty() {
            self.search_pulse_until = self.tick + 16;
            self.set_status(&format!(
                "{} matches for \"{}\" in {:.2} ms",
                self.results.len(),
                query.trim(),
                us as f64 / 1000.0
            ));
        }

        // Rebuild GtkListBox rows
        unsafe {
            let children = gtk_container_get_children(self.result_list as *mut GtkContainer);
            let mut cur = children;
            while !cur.is_null() {
                let child = (*cur).data as *mut GtkWidget;
                gtk_container_remove(self.result_list as *mut GtkContainer, child);
                cur = (*cur).next;
            }
            if !children.is_null() {
                g_slist_free(children);
            }

            for res in &self.results {
                let row_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);

                // Crisp pixel-art modality glyph
                let glyph = gtk_drawing_area_new();
                gtk_widget_set_size_request(glyph, 22, 22);
                gtk_widget_set_valign(glyph, GTK_ALIGN_CENTER);
                connect_signal(
                    glyph as gpointer,
                    "draw",
                    on_draw_glyph as gpointer,
                    (res.modality as usize) as gpointer,
                );

                let text_col = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
                let top_line = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);

                let name_lbl = gtk_label_new(cstr(&res.display_name).as_ptr());
                add_class(name_lbl, "askme-row-title");
                gtk_label_set_xalign(name_lbl as *mut GtkLabel, 0.0);
                gtk_label_set_ellipsize(name_lbl as *mut GtkLabel, PANGO_ELLIPSIZE_END);

                let loc_lbl = gtk_label_new(cstr(&res.best_hit.location).as_ptr());
                add_class(loc_lbl, "askme-row-loc");

                let score_str = if query.trim().is_empty() {
                    res.modality.short_tag().to_string()
                } else {
                    format!("{}%", (res.score * 100.0).round() as i32)
                };
                let score_lbl = gtk_label_new(cstr(&score_str).as_ptr());
                add_class(score_lbl, "askme-row-score");

                gtk_box_pack_start(top_line as *mut GtkBox, name_lbl, TRUE, TRUE, 0);
                gtk_box_pack_start(top_line as *mut GtkBox, loc_lbl, FALSE, FALSE, 0);
                gtk_box_pack_end(top_line as *mut GtkBox, score_lbl, FALSE, FALSE, 0);

                let snip_lbl = gtk_label_new(cstr(&res.best_hit.span.snippet).as_ptr());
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

        if !self.results.is_empty() {
            self.select_result_row(0);
        } else {
            self.selected_idx = None;
            self.player.stop();
            unsafe {
                gtk_label_set_text(
                    self.inspector_title as *mut GtkLabel,
                    cstr("No matching sections").as_ptr(),
                );
                gtk_label_set_text(self.inspector_meta as *mut GtkLabel, cstr("").as_ptr());
                gtk_label_set_text(self.inspector_reason as *mut GtkLabel, cstr("").as_ptr());
                gtk_widget_hide(self.media_bar);
                gtk_widget_hide(self.hit_nav_box);
            }
        }
    }

    fn select_result_row(&mut self, idx: usize) {
        if idx >= self.results.len() {
            return;
        }
        unsafe {
            let row = gtk_list_box_get_row_at_index(self.result_list as *mut GtkListBox, idx as gint);
            if !row.is_null() {
                gtk_list_box_select_row(self.result_list as *mut GtkListBox, row);
            }
        }
        self.open_result_hit(idx, 0);
    }

    fn open_result_hit(&mut self, res_idx: usize, hit_idx: usize) {
        let Some(res) = self.results.get(res_idx).cloned() else {
            return;
        };
        let h_idx = hit_idx.min(res.hits.len().saturating_sub(1));
        let hit = res.hits[h_idx].clone();

        self.selected_idx = Some(res_idx);
        self.selected_hit_idx = h_idx;
        self.salient_box = hit.salient_box;
        self.player.stop();
        self.static_image = None;

        // Populate inspector header
        let title_c = cstr(&res.display_name);
        let meta_c = cstr(&format!(
            "{} · {} · {}% match",
            res.modality.short_tag(),
            hit.location,
            (hit.score * 100.0).round() as i32
        ));
        let obj_chips: String = hit
            .objects
            .iter()
            .take(6)
            .map(|o| {
                format!(
                    "{} {:.0}% · {} · #{}",
                    crate::ml::detect::class_name(o.class_id),
                    o.score * 100.0,
                    crate::objects::color_name(o.color),
                    o.track_id
                )
            })
            .collect::<Vec<_>>()
            .join("  |  ");
        let reason_text = if obj_chips.is_empty() {
            format!("Matched cues: {}", hit.reasons.join(" · "))
        } else {
            format!("Matched cues: {}  ||  Objects: {}", hit.reasons.join(" · "), obj_chips)
        };
        let reason_c = cstr(&reason_text);

        unsafe {
            gtk_label_set_text(self.inspector_title as *mut GtkLabel, title_c.as_ptr());
            gtk_label_set_text(self.inspector_meta as *mut GtkLabel, meta_c.as_ptr());
            gtk_label_set_text(self.inspector_reason as *mut GtkLabel, reason_c.as_ptr());

            if res.hits.len() > 1 {
                let hc = cstr(&format!("{}/{}", h_idx + 1, res.hits.len()));
                gtk_label_set_text(self.hit_count_lbl as *mut GtkLabel, hc.as_ptr());
                gtk_widget_show(self.hit_nav_box);
            } else {
                gtk_widget_hide(self.hit_nav_box);
            }
        }

        match res.modality {
            Modality::Text | Modality::Code | Modality::Document => {
                unsafe {
                    gtk_widget_hide(self.media_bar);
                    if res.modality == Modality::Code {
                        add_class(self.text_view, "askme-reader-code");
                    } else {
                        remove_class(self.text_view, "askme-reader-code");
                    }
                    let body = cstr(&hit.full_text);
                    gtk_text_buffer_set_text(self.text_buf, body.as_ptr(), -1);

                    // Apply passage highlight + individual matched term highlights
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

                    // Scroll smoothly right to the matched passage!
                    gtk_text_buffer_get_iter_at_offset(self.text_buf, &mut it_s, p_start);
                    gtk_text_view_scroll_to_iter(
                        self.text_view as *mut GtkTextView,
                        &mut it_s,
                        0.08,
                        TRUE,
                        0.0,
                        0.28,
                    );
                    gtk_stack_set_visible_child_name(
                        self.preview_stack as *mut GtkStack,
                        cstr("text").as_ptr(),
                    );
                }
            }
            Modality::Image => {
                unsafe {
                    gtk_widget_hide(self.media_bar);
                    gtk_widget_hide(self.timeline_canvas);
                    gtk_stack_set_visible_child_name(
                        self.preview_stack as *mut GtkStack,
                        cstr("visual").as_ptr(),
                    );
                }
                let path = PathBuf::from(&res.source_path);
                if let Ok(rgb) = decode_image_preview(&path, 800, 560) {
                    let mut bgra = Vec::with_capacity(rgb.width * rgb.height * 4);
                    for px in rgb.data.chunks_exact(3) {
                        bgra.push(px[2]);
                        bgra.push(px[1]);
                        bgra.push(px[0]);
                        bgra.push(255);
                    }
                    self.static_image = Some(BgraFrame {
                        width: rgb.width,
                        height: rgb.height,
                        data: bgra,
                    });
                }
                unsafe { gtk_widget_queue_draw(self.visual_canvas) };
            }
            Modality::Video => {
                let path = PathBuf::from(&res.source_path);
                // Grab crisp immediate frame at exact matched second AND start inline playback!
                self.player.show_still_frame(&path, hit.start_sec);
                self.player.play_from(&path, true, res.duration_sec, hit.start_sec);
                unsafe {
                    gtk_widget_show(self.timeline_canvas);
                    gtk_widget_show(self.media_bar);
                    gtk_button_set_label(self.play_btn as *mut GtkButton, cstr("❚❚ Pause").as_ptr());
                    gtk_stack_set_visible_child_name(
                        self.preview_stack as *mut GtkStack,
                        cstr("visual").as_ptr(),
                    );
                    gtk_widget_queue_draw(self.visual_canvas);
                    gtk_widget_queue_draw(self.timeline_canvas);
                }
            }
            Modality::Audio => {
                let path = PathBuf::from(&res.source_path);
                self.player.play_from(&path, false, res.duration_sec, hit.start_sec);
                unsafe {
                    gtk_widget_show(self.media_bar);
                    gtk_button_set_label(self.play_btn as *mut GtkButton, cstr("❚❚ Pause").as_ptr());
                    gtk_stack_set_visible_child_name(
                        self.preview_stack as *mut GtkStack,
                        cstr("audio").as_ptr(),
                    );
                    gtk_widget_queue_draw(self.audio_hero_canvas);
                }
            }
        }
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

    fn current_selected_result(&self) -> Option<&FileSearchResult> {
        self.selected_idx.and_then(|i| self.results.get(i))
    }

    fn update_media_labels(&mut self) {
        if self.player.playing && self.player.shared.finished.load(Ordering::Relaxed) {
            self.player.stop();
            unsafe {
                gtk_button_set_label(self.play_btn as *mut GtkButton, cstr("▶ Play").as_ptr());
            }
        }
        if self.player.source_path.is_some() {
            let pos = self.player.position_sec();
            let dur = self.player.duration_sec;
            let tc = cstr(&format!("{} / {}", format_timestamp(pos), format_timestamp(dur)));
            unsafe { gtk_label_set_text(self.time_lbl as *mut GtkLabel, tc.as_ptr()) };
        }
    }
}

fn byte_to_char_offset(text: &str, byte_off: usize) -> gint {
    let mut b = byte_off.min(text.len());
    while b > 0 && !text.is_char_boundary(b) {
        b -= 1;
    }
    text[..b].chars().count() as gint
}

// --- GTK Signal Callbacks ---

extern "C" fn on_destroy(_w: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.player.stop();
        gtk_main_quit();
    }
}

extern "C" fn on_tick(data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.tick = st.tick.wrapping_add(1);

        // Drain completed background ingestion
        let finished = st
            .ingest_done
            .lock()
            .ok()
            .and_then(|mut g| g.take());
        if let Some(done) = finished {
            st.finish_ingestion(done);
        } else if st.ingesting {
            if let Some(ref prog) = st.ingest_progress {
                let d = prog.done_files.load(Ordering::Relaxed);
                let tot = prog.total_files.load(Ordering::Relaxed).max(1);
                let ch = prog.total_chunks.load(Ordering::Relaxed);
                let cur = prog
                    .current_label
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                st.set_status(&format!("Encoding [{d}/{tot}] ({ch} chunks) · {cur}"));
            }
        }

        // Redraw active pixel animations & video/audio surfaces
        gtk_widget_queue_draw(st.mascot_canvas);
        if st.index.files.is_empty() {
            gtk_widget_queue_draw(st.drop_canvas);
        }
        st.update_media_labels();
        if st.player.source_path.is_some() {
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
        draw_mascot(cr, aw, ah, st.tick, mstate);
    }
    FALSE
}

extern "C" fn on_draw_glyph(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        let modality = Modality::from_u8(data as usize as u8);
        draw_modality_glyph(cr, aw, ah, modality);
    }
    FALSE
}

extern "C" fn on_draw_drop(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &*(data as *const AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        draw_drop_stage(cr, aw, ah, st.tick, st.drag_hover);
    }
    FALSE
}

extern "C" fn on_draw_visual(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &*(data as *const AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;

        cairo_set_source_rgba(cr, BG_GROUND.0, BG_GROUND.1, BG_GROUND.2, 1.0);
        cairo_rectangle(cr, 0.0, 0.0, aw, ah);
        cairo_fill(cr);

        // Video live frame OR still Image
        let video_frame = if st.player.is_video {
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
            let rect = cairo_draw_bgra_fit(cr, &frame.data, frame.width, frame.height, aw, ah, 14.0);
            // Draw crisp 1px neon frame around media
            cairo_set_source_rgba(cr, NEON_CYAN.0, NEON_CYAN.1, NEON_CYAN.2, 0.45);
            cairo_set_line_width(cr, 1.0);
            cairo_rectangle(cr, rect.0 - 0.5, rect.1 - 0.5, rect.2 + 1.0, rect.3 + 1.0);
            cairo_stroke(cr);

            // Draw neural salient reticle on images (and paused video match frames)
            if !st.player.is_video || !st.player.playing {
                draw_salient_reticle(cr, rect, st.salient_box);
                if let Some(res) = st.current_selected_result() {
                    if let Some(hit) = res.hits.get(st.selected_hit_idx) {
                        if !hit.objects.is_empty() {
                            draw_object_boxes(cr, rect, &hit.objects);
                        }
                    }
                }
            }
        } else {
            cairo_set_source_rgba(cr, INK_MUTED.0, INK_MUTED.1, INK_MUTED.2, 0.85);
            cairo_text(cr, "JetBrains Mono", 12.0, false, 24.0, ah * 0.5, "Loading visual frame…");
        }
    }
    FALSE
}

extern "C" fn on_draw_timeline(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &*(data as *const AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        if let Some(res) = st.current_selected_result() {
            let match_sec = res
                .hits
                .get(st.selected_hit_idx)
                .map(|h| h.start_sec)
                .unwrap_or(0.0);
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
                &res.waveform,
                &res.timeline_heat,
                st.player.duration_sec.max(res.duration_sec),
                st.player.position_sec(),
                match_sec,
                &eq,
                false,
                st.tick,
            );
            if !res.tracks.is_empty() {
                draw_track_stripes(
                    cr,
                    aw,
                    ah,
                    &res.tracks,
                    st.player.duration_sec.max(res.duration_sec),
                    match_sec,
                );
            }
        }
    }
    FALSE
}

extern "C" fn on_draw_audio_hero(w: *mut GtkWidget, cr: *mut cairo_t, data: gpointer) -> gboolean {
    unsafe {
        let st = &*(data as *const AppState);
        let aw = gtk_widget_get_allocated_width(w) as f64;
        let ah = gtk_widget_get_allocated_height(w) as f64;
        if let Some(res) = st.current_selected_result() {
            let match_sec = res
                .hits
                .get(st.selected_hit_idx)
                .map(|h| h.start_sec)
                .unwrap_or(0.0);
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
                &res.waveform,
                &res.timeline_heat,
                st.player.duration_sec.max(res.duration_sec),
                st.player.position_sec(),
                match_sec,
                &eq,
                true,
                st.tick,
            );
            if !res.tracks.is_empty() {
                draw_track_stripes(
                    cr,
                    aw,
                    ah,
                    &res.tracks,
                    st.player.duration_sec.max(res.duration_sec),
                    match_sec,
                );
            }
        }
    }
    FALSE
}

extern "C" fn on_timeline_seek(w: *mut GtkWidget, ev: gpointer, data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let (x, _, btn) = read_event_button(ev);
        if btn == 1 && st.player.duration_sec > 0.1 {
            let aw = gtk_widget_get_allocated_width(w) as f64;
            let frac = ((x - 12.0) / (aw - 24.0).max(1.0)).clamp(0.0, 1.0) as f32;
            st.player.seek_to(frac * st.player.duration_sec);
        }
    }
    TRUE
}

extern "C" fn on_visual_click(_w: *mut GtkWidget, ev: gpointer, data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let (_, _, btn) = read_event_button(ev);
        if btn == 1 && st.player.is_video {
            st.player.toggle_play_pause();
            let lbl = if st.player.playing { "❚❚ Pause" } else { "▶ Play" };
            gtk_button_set_label(st.play_btn as *mut GtkButton, cstr(lbl).as_ptr());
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

extern "C" fn on_row_selected(_list: *mut GtkWidget, row: *mut GtkListBoxRow, data: gpointer) {
    if row.is_null() {
        return;
    }
    unsafe {
        let idx = gtk_list_box_row_get_index(row);
        if idx >= 0 {
            let st = &mut *(data as *mut AppState);
            if st.selected_idx != Some(idx as usize) {
                st.open_result_hit(idx as usize, 0);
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

extern "C" fn on_clear(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.player.stop();
        st.index.clear();
        let _ = save_index(&st.index, &st.index_path);
        st.set_status("Index cleared · Drop new files anytime");
        st.refresh_corpus_view();
    }
}

extern "C" fn on_prev_hit(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        if let Some(r_idx) = st.selected_idx {
            let count = st.results.get(r_idx).map(|r| r.hits.len()).unwrap_or(1);
            let next = if st.selected_hit_idx == 0 {
                count.saturating_sub(1)
            } else {
                st.selected_hit_idx - 1
            };
            st.open_result_hit(r_idx, next);
        }
    }
}

extern "C" fn on_next_hit(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        if let Some(r_idx) = st.selected_idx {
            let count = st.results.get(r_idx).map(|r| r.hits.len()).unwrap_or(1);
            let next = (st.selected_hit_idx + 1) % count.max(1);
            st.open_result_hit(r_idx, next);
        }
    }
}

extern "C" fn on_play_toggle(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.player.toggle_play_pause();
        let lbl = if st.player.playing { "❚❚ Pause" } else { "▶ Play" };
        gtk_button_set_label(st.play_btn as *mut GtkButton, cstr(lbl).as_ptr());
    }
}

extern "C" fn on_jump_match(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        if let Some(sec) = st
            .current_selected_result()
            .and_then(|r| r.hits.get(st.selected_hit_idx))
            .map(|h| h.start_sec)
        {
            st.player.seek_to(sec);
        }
    }
}

extern "C" fn on_seek_back(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let p = (st.player.position_sec() - 5.0).max(0.0);
        st.player.seek_to(p);
    }
}

extern "C" fn on_seek_fwd(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let p = (st.player.position_sec() + 5.0).min(st.player.duration_sec);
        st.player.seek_to(p);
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

extern "C" fn on_open_mpv(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        st.player.stop();
        gtk_button_set_label(st.play_btn as *mut GtkButton, cstr("▶ Play").as_ptr());
        st.player.open_external_mpv();
    }
}

extern "C" fn on_open_external_any(_btn: *mut GtkWidget, data: gpointer) {
    unsafe {
        let st = &mut *(data as *mut AppState);
        if let Some(res) = st.current_selected_result().cloned() {
            if matches!(res.modality, Modality::Audio | Modality::Video) {
                st.player.stop();
                gtk_button_set_label(st.play_btn as *mut GtkButton, cstr("▶ Play").as_ptr());
                st.player.open_external_mpv();
            } else {
                let _ = std::process::Command::new("xdg-open")
                    .arg(&res.source_path)
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn();
            }
        }
    }
}

extern "C" fn on_key_press(_w: *mut GtkWidget, ev: gpointer, data: gpointer) -> gboolean {
    unsafe {
        let st = &mut *(data as *mut AppState);
        let (keyval, state) = read_event_key(ev);
        let ctrl = (state & GDK_CONTROL_MASK) != 0;
        let shift = (state & GDK_SHIFT_MASK) != 0;
        let entry_focused = gtk_widget_has_focus(st.search_entry) != 0;

        if ctrl && (keyval == GDK_KEY_F || keyval == GDK_KEY_K) {
            gtk_widget_grab_focus(st.search_entry);
            gtk_editable_select_region(st.search_entry as gpointer, 0, -1);
            return TRUE;
        }
        if ctrl && keyval == GDK_KEY_O {
            let paths = open_native_chooser(st.window as *mut GtkWindow, shift);
            st.start_ingestion(paths);
            return TRUE;
        }
        if ctrl && keyval == GDK_KEY_Q {
            st.player.stop();
            gtk_main_quit();
            return TRUE;
        }
        if keyval == GDK_KEY_ESCAPE {
            if !st.current_query().is_empty() {
                gtk_entry_set_text(st.search_entry as *mut GtkEntry, cstr("").as_ptr());
            } else if st.player.playing {
                st.player.stop();
                gtk_button_set_label(st.play_btn as *mut GtkButton, cstr("▶ Play").as_ptr());
            }
            return TRUE;
        }
        if keyval == GDK_KEY_DOWN && !st.results.is_empty() {
            let next = st
                .selected_idx
                .map(|i| (i + 1).min(st.results.len() - 1))
                .unwrap_or(0);
            st.select_result_row(next);
            return TRUE;
        }
        if keyval == GDK_KEY_UP && !st.results.is_empty() {
            let prev = st.selected_idx.map(|i| i.saturating_sub(1)).unwrap_or(0);
            st.select_result_row(prev);
            return TRUE;
        }
        if keyval == GDK_KEY_SPACE && !entry_focused && st.player.source_path.is_some() {
            st.player.toggle_play_pause();
            let lbl = if st.player.playing { "❚❚ Pause" } else { "▶ Play" };
            gtk_button_set_label(st.play_btn as *mut GtkButton, cstr(lbl).as_ptr());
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
