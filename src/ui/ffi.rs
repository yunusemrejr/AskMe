//! Minimal, ABI-verified FFI bindings to Linux GTK 3, GDK 3, Cairo, GLib,
//! and GObject.
//!
//! This is the **only** module in `src/ui/` permitted to use `unsafe`.
//! Every struct size, field offset, and enum constant matches the system
//! `gtk-3.0` / `cairo.h` x86_64 C ABI. All raw handles, C strings, Cairo
//! surfaces, CSS providers, timeouts, and GLib lists are wrapped in safe
//! helpers with explicit lifetimes so callers stay concise and leak-free.

#![allow(unsafe_code)]
#![allow(non_camel_case_types)]
#![allow(dead_code)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int, c_uint, c_ulong, c_void};
use std::path::PathBuf;
use std::ptr;

pub type gboolean = c_int;
pub type gint = c_int;
pub type guint = c_uint;
pub type gulong = c_ulong;
pub type gpointer = *mut c_void;

pub const FALSE: gboolean = 0;
pub const TRUE: gboolean = 1;

// Verified GTK / GDK / Cairo constants
pub const GTK_WINDOW_TOPLEVEL: c_int = 0;
pub const GTK_ORIENTATION_HORIZONTAL: c_int = 0;
pub const GTK_ORIENTATION_VERTICAL: c_int = 1;
pub const GTK_POLICY_AUTOMATIC: c_int = 1;
pub const GTK_POLICY_NEVER: c_int = 2;
pub const GTK_WRAP_WORD_CHAR: c_int = 3;
pub const GTK_DEST_DEFAULT_ALL: c_int = 7;
pub const GDK_ACTION_COPY: c_int = 2;
pub const GTK_STYLE_PROVIDER_PRIORITY_APPLICATION: c_uint = 600;
pub const GTK_FILE_CHOOSER_ACTION_OPEN: c_int = 0;
pub const GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER: c_int = 2;
pub const GTK_RESPONSE_ACCEPT: c_int = -3;
pub const GTK_RESPONSE_CANCEL: c_int = -6;
pub const GTK_DIALOG_MODAL: c_int = 1;
pub const GTK_MESSAGE_WARNING: c_int = 1;
pub const GTK_BUTTONS_NONE: c_int = 0;
pub const GTK_SELECTION_SINGLE: c_int = 1;
pub const GTK_ALIGN_FILL: c_int = 0;
pub const GTK_ALIGN_START: c_int = 1;
pub const GTK_ALIGN_END: c_int = 2;
pub const GTK_ALIGN_CENTER: c_int = 3;
pub const PANGO_ELLIPSIZE_END: c_int = 3;
pub const GTK_ENTRY_ICON_SECONDARY: c_int = 1;

pub const GDK_POINTER_MOTION_MASK: c_int = 4;
pub const GDK_BUTTON_PRESS_MASK: c_int = 256;
pub const GDK_BUTTON_RELEASE_MASK: c_int = 512;
pub const GDK_KEY_PRESS_MASK: c_int = 1024;
pub const GDK_SHIFT_MASK: c_uint = 1;
pub const GDK_CONTROL_MASK: c_uint = 4;

pub const GDK_KEY_ESCAPE: c_uint = 0xff1b;
pub const GDK_KEY_RETURN: c_uint = 0xff0d;
pub const GDK_KEY_SPACE: c_uint = 0x0020;
pub const GDK_KEY_LEFT: c_uint = 0xff51;
pub const GDK_KEY_UP: c_uint = 0xff52;
pub const GDK_KEY_RIGHT: c_uint = 0xff53;
pub const GDK_KEY_DOWN: c_uint = 0xff54;
pub const GDK_KEY_D: c_uint = 0x0064;
pub const GDK_KEY_F: c_uint = 0x0066;
pub const GDK_KEY_K: c_uint = 0x006b;
pub const GDK_KEY_O: c_uint = 0x006f;
pub const GDK_KEY_Q: c_uint = 0x0071;

pub const CAIRO_FORMAT_ARGB32: c_int = 0;
pub const CAIRO_FORMAT_RGB24: c_int = 1;
pub const CAIRO_FILTER_NEAREST: c_int = 3;
pub const CAIRO_FILTER_BILINEAR: c_int = 4;
pub const CAIRO_LINE_CAP_BUTT: c_int = 0;
pub const CAIRO_LINE_CAP_ROUND: c_int = 1;
pub const CAIRO_LINE_JOIN_ROUND: c_int = 1;

// Opaque C handles
pub enum GtkWidget {}
pub enum GtkWindow {}
pub enum GtkContainer {}
pub enum GtkBox {}
pub enum GtkEntry {}
pub enum GtkLabel {}
pub enum GtkButton {}
pub enum GtkScrolledWindow {}
pub enum GtkAdjustment {}
pub enum GtkListBox {}
pub enum GtkListBoxRow {}
pub enum GtkTextView {}
pub enum GtkTextBuffer {}
pub enum GtkTextTag {}
pub enum GtkPaned {}
pub enum GtkStack {}
pub enum GtkCssProvider {}
pub enum GtkStyleContext {}
pub enum GdkScreen {}
pub enum GdkDragContext {}
pub enum GtkSelectionData {}
pub enum GtkFileChooser {}
pub enum GtkDialog {}
pub enum cairo_t {}
pub enum cairo_surface_t {}
pub enum cairo_pattern_t {}

/// ABI-matched `GtkTargetEntry` (`sizeof == 16` on x86_64).
#[repr(C)]
pub struct GtkTargetEntry {
    pub target: *const c_char,
    pub flags: c_uint,
    pub info: c_uint,
}

/// ABI-matched `cairo_text_extents_t` (`6 * f64`).
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct cairo_text_extents_t {
    pub x_bearing: c_double,
    pub y_bearing: c_double,
    pub width: c_double,
    pub height: c_double,
    pub x_advance: c_double,
    pub y_advance: c_double,
}

/// Oversized 8-byte-aligned stack buffer for `GtkTextIter` (`sizeof == 80`).
#[repr(C, align(8))]
pub struct GtkTextIter {
    _opaque: [u8; 96],
}

impl Default for GtkTextIter {
    fn default() -> Self {
        Self { _opaque: [0u8; 96] }
    }
}

#[repr(C)]
pub struct GSListNode {
    pub data: gpointer,
    pub next: *mut GSListNode,
}

/// Reads `(keyval, state)` from a raw `GdkEventKey*` (`state` @ 24, `keyval` @ 28).
///
/// # Safety
/// `ev` must be a valid non-null `GdkEventKey*` supplied by GTK.
pub(crate) unsafe fn read_event_key(ev: gpointer) -> (c_uint, c_uint) {
    let base = ev as *const u8;
    let state = ptr::read_unaligned(base.add(24) as *const c_uint);
    let keyval = ptr::read_unaligned(base.add(28) as *const c_uint);
    (keyval, state)
}

/// Reads `(x, y, button)` from a raw `GdkEventButton*` (`x` @ 24, `y` @ 32, `button` @ 52).
///
/// # Safety
/// `ev` must be a valid non-null `GdkEventButton*` supplied by GTK.
pub(crate) unsafe fn read_event_button(ev: gpointer) -> (f64, f64, c_uint) {
    let base = ev as *const u8;
    let x = ptr::read_unaligned(base.add(24) as *const f64);
    let y = ptr::read_unaligned(base.add(32) as *const f64);
    let button = ptr::read_unaligned(base.add(52) as *const c_uint);
    (x, y, button)
}

extern "C" {
    // GLib / GObject
    pub fn g_signal_connect_data(
        instance: gpointer,
        detailed_signal: *const c_char,
        c_handler: gpointer,
        data: gpointer,
        destroy_data: gpointer,
        connect_flags: c_int,
    ) -> gulong;
    pub fn g_timeout_add(
        interval: guint,
        function: extern "C" fn(gpointer) -> gboolean,
        data: gpointer,
    ) -> guint;
    pub fn g_source_remove(tag: guint) -> gboolean;
    pub fn g_free(mem: gpointer);
    pub fn g_strfreev(str_array: *mut *mut c_char);
    pub fn g_slist_free(list: *mut GSListNode);
    pub fn g_filename_from_uri(
        uri: *const c_char,
        hostname: *mut *mut c_char,
        error: *mut gpointer,
    ) -> *mut c_char;
    pub fn g_object_set(object: gpointer, first_property_name: *const c_char, ...);
    pub fn g_object_unref(object: gpointer);

    // GTK Core & Window
    pub fn gtk_init(argc: *mut c_int, argv: *mut *mut *mut c_char);
    pub fn gtk_main();
    pub fn gtk_main_quit();
    pub fn gtk_window_new(wtype: c_int) -> *mut GtkWidget;
    pub fn gtk_window_set_title(window: *mut GtkWindow, title: *const c_char);
    pub fn gtk_window_set_default_size(window: *mut GtkWindow, width: gint, height: gint);
    pub fn gtk_window_set_icon_from_file(
        window: *mut GtkWindow,
        filename: *const c_char,
        err: *mut gpointer,
    ) -> gboolean;

    // GDK Key Helpers
    pub fn gdk_keyval_to_lower(keyval: c_uint) -> c_uint;

    // Styling (CSS)
    pub fn gdk_screen_get_default() -> *mut GdkScreen;
    pub fn gtk_css_provider_new() -> *mut GtkCssProvider;
    pub fn gtk_css_provider_load_from_data(
        provider: *mut GtkCssProvider,
        data: *const c_char,
        length: isize,
        error: *mut gpointer,
    ) -> gboolean;
    pub fn gtk_style_context_add_provider_for_screen(
        screen: *mut GdkScreen,
        provider: *mut GtkCssProvider,
        priority: guint,
    );
    pub fn gtk_style_context_remove_provider_for_screen(
        screen: *mut GdkScreen,
        provider: *mut GtkCssProvider,
    );
    pub fn gtk_widget_get_style_context(widget: *mut GtkWidget) -> *mut GtkStyleContext;
    pub fn gtk_style_context_add_class(ctx: *mut GtkStyleContext, class_name: *const c_char);
    pub fn gtk_style_context_remove_class(ctx: *mut GtkStyleContext, class_name: *const c_char);

    // Widget basics
    pub fn gtk_widget_show_all(widget: *mut GtkWidget);
    pub fn gtk_widget_show(widget: *mut GtkWidget);
    pub fn gtk_widget_hide(widget: *mut GtkWidget);
    pub fn gtk_widget_destroy(widget: *mut GtkWidget);
    pub fn gtk_widget_queue_draw(widget: *mut GtkWidget);
    pub fn gtk_widget_set_size_request(widget: *mut GtkWidget, width: gint, height: gint);
    pub fn gtk_widget_set_hexpand(widget: *mut GtkWidget, expand: gboolean);
    pub fn gtk_widget_set_vexpand(widget: *mut GtkWidget, expand: gboolean);
    pub fn gtk_widget_set_halign(widget: *mut GtkWidget, align: c_int);
    pub fn gtk_widget_set_valign(widget: *mut GtkWidget, align: c_int);
    pub fn gtk_widget_set_margin_start(widget: *mut GtkWidget, margin: gint);
    pub fn gtk_widget_set_margin_end(widget: *mut GtkWidget, margin: gint);
    pub fn gtk_widget_set_margin_top(widget: *mut GtkWidget, margin: gint);
    pub fn gtk_widget_set_margin_bottom(widget: *mut GtkWidget, margin: gint);
    pub fn gtk_widget_set_can_focus(widget: *mut GtkWidget, can_focus: gboolean);
    pub fn gtk_widget_set_sensitive(widget: *mut GtkWidget, sensitive: gboolean);
    pub fn gtk_widget_grab_focus(widget: *mut GtkWidget);
    pub fn gtk_widget_has_focus(widget: *mut GtkWidget) -> gboolean;
    pub fn gtk_widget_add_events(widget: *mut GtkWidget, events: gint);
    pub fn gtk_widget_get_allocated_width(widget: *mut GtkWidget) -> gint;
    pub fn gtk_widget_get_allocated_height(widget: *mut GtkWidget) -> gint;
    pub fn gtk_widget_set_tooltip_text(widget: *mut GtkWidget, text: *const c_char);

    // Containers & Layout
    pub fn gtk_container_add(container: *mut GtkContainer, widget: *mut GtkWidget);
    pub fn gtk_container_remove(container: *mut GtkContainer, widget: *mut GtkWidget);
    pub fn gtk_container_get_children(container: *mut GtkContainer) -> *mut GSListNode;
    pub fn gtk_box_new(orientation: c_int, spacing: gint) -> *mut GtkWidget;
    pub fn gtk_box_pack_start(
        box_: *mut GtkBox,
        child: *mut GtkWidget,
        expand: gboolean,
        fill: gboolean,
        padding: guint,
    );
    pub fn gtk_box_pack_end(
        box_: *mut GtkBox,
        child: *mut GtkWidget,
        expand: gboolean,
        fill: gboolean,
        padding: guint,
    );
    pub fn gtk_paned_new(orientation: c_int) -> *mut GtkWidget;
    pub fn gtk_paned_pack1(
        paned: *mut GtkPaned,
        child: *mut GtkWidget,
        resize: gboolean,
        shrink: gboolean,
    );
    pub fn gtk_paned_pack2(
        paned: *mut GtkPaned,
        child: *mut GtkWidget,
        resize: gboolean,
        shrink: gboolean,
    );
    pub fn gtk_paned_set_position(paned: *mut GtkPaned, position: gint);
    pub fn gtk_stack_new() -> *mut GtkWidget;
    pub fn gtk_stack_add_named(stack: *mut GtkStack, child: *mut GtkWidget, name: *const c_char);
    pub fn gtk_stack_set_visible_child_name(stack: *mut GtkStack, name: *const c_char);
    pub fn gtk_scrolled_window_new(hadj: gpointer, vadj: gpointer) -> *mut GtkWidget;
    pub fn gtk_scrolled_window_set_policy(
        sw: *mut GtkScrolledWindow,
        hpol: c_int,
        vpol: c_int,
    );
    pub fn gtk_scrolled_window_get_vadjustment(sw: *mut GtkScrolledWindow) -> *mut GtkAdjustment;
    pub fn gtk_adjustment_get_value(adj: *mut GtkAdjustment) -> c_double;
    pub fn gtk_adjustment_get_upper(adj: *mut GtkAdjustment) -> c_double;
    pub fn gtk_adjustment_get_page_size(adj: *mut GtkAdjustment) -> c_double;
    pub fn gtk_adjustment_set_value(adj: *mut GtkAdjustment, value: c_double);

    // Controls: Entry, Label, Button, ListBox, DrawingArea
    pub fn gtk_entry_new() -> *mut GtkWidget;
    pub fn gtk_entry_get_text(entry: *mut GtkEntry) -> *const c_char;
    pub fn gtk_entry_set_text(entry: *mut GtkEntry, text: *const c_char);
    pub fn gtk_entry_set_placeholder_text(entry: *mut GtkEntry, text: *const c_char);
    pub fn gtk_entry_set_icon_from_icon_name(
        entry: *mut GtkEntry,
        icon_pos: c_int,
        icon_name: *const c_char,
    );
    pub fn gtk_editable_select_region(editable: gpointer, start_pos: gint, end_pos: gint);
    pub fn gtk_label_new(str_: *const c_char) -> *mut GtkWidget;
    pub fn gtk_label_set_text(label: *mut GtkLabel, str_: *const c_char);
    pub fn gtk_label_set_xalign(label: *mut GtkLabel, xalign: f32);
    pub fn gtk_label_set_ellipsize(label: *mut GtkLabel, mode: c_int);
    pub fn gtk_label_set_line_wrap(label: *mut GtkLabel, wrap: gboolean);
    pub fn gtk_button_new_with_label(label: *const c_char) -> *mut GtkWidget;
    pub fn gtk_button_set_label(button: *mut GtkButton, label: *const c_char);
    pub fn gtk_drawing_area_new() -> *mut GtkWidget;

    pub fn gtk_list_box_new() -> *mut GtkWidget;
    pub fn gtk_list_box_set_selection_mode(list: *mut GtkListBox, mode: c_int);
    pub fn gtk_list_box_get_row_at_index(list: *mut GtkListBox, index: gint) -> *mut GtkListBoxRow;
    pub fn gtk_list_box_select_row(list: *mut GtkListBox, row: *mut GtkListBoxRow);
    pub fn gtk_list_box_row_get_index(row: *mut GtkListBoxRow) -> gint;

    // TextView / TextBuffer / Highlight Tags
    pub fn gtk_text_view_new() -> *mut GtkWidget;
    pub fn gtk_text_view_get_buffer(tv: *mut GtkTextView) -> *mut GtkTextBuffer;
    pub fn gtk_text_view_set_editable(tv: *mut GtkTextView, editable: gboolean);
    pub fn gtk_text_view_set_cursor_visible(tv: *mut GtkTextView, visible: gboolean);
    pub fn gtk_text_view_set_wrap_mode(tv: *mut GtkTextView, wrap: c_int);
    pub fn gtk_text_view_set_left_margin(tv: *mut GtkTextView, margin: gint);
    pub fn gtk_text_view_set_right_margin(tv: *mut GtkTextView, margin: gint);
    pub fn gtk_text_view_set_top_margin(tv: *mut GtkTextView, margin: gint);
    pub fn gtk_text_view_set_bottom_margin(tv: *mut GtkTextView, margin: gint);
    pub fn gtk_text_view_set_pixels_above_lines(tv: *mut GtkTextView, pixels: gint);
    pub fn gtk_text_view_set_pixels_below_lines(tv: *mut GtkTextView, pixels: gint);
    pub fn gtk_text_view_set_pixels_inside_wrap(tv: *mut GtkTextView, pixels: gint);
    pub fn gtk_text_view_scroll_to_iter(
        tv: *mut GtkTextView,
        iter: *mut GtkTextIter,
        within_margin: c_double,
        use_align: gboolean,
        xalign: c_double,
        yalign: c_double,
    ) -> gboolean;
    pub fn gtk_text_buffer_set_text(buf: *mut GtkTextBuffer, text: *const c_char, len: gint);
    pub fn gtk_text_buffer_create_tag(
        buf: *mut GtkTextBuffer,
        tag_name: *const c_char,
        first_property_name: *const c_char,
        ...
    ) -> *mut GtkTextTag;
    pub fn gtk_text_buffer_get_iter_at_offset(
        buf: *mut GtkTextBuffer,
        iter: *mut GtkTextIter,
        char_offset: gint,
    );
    pub fn gtk_text_buffer_apply_tag_by_name(
        buf: *mut GtkTextBuffer,
        name: *const c_char,
        start: *const GtkTextIter,
        end: *const GtkTextIter,
    );

    // Drag & Drop
    pub fn gtk_drag_dest_set(
        widget: *mut GtkWidget,
        flags: c_int,
        targets: *const GtkTargetEntry,
        n_targets: gint,
        actions: c_int,
    );
    pub fn gtk_selection_data_get_uris(selection_data: *const GtkSelectionData) -> *mut *mut c_char;
    pub fn gtk_drag_finish(
        context: *mut GdkDragContext,
        success: gboolean,
        del: gboolean,
        time: guint,
    );

    // Native File Chooser Dialog
    pub fn gtk_file_chooser_dialog_new(
        title: *const c_char,
        parent: *mut GtkWindow,
        action: c_int,
        first_button_text: *const c_char,
        ...
    ) -> *mut GtkWidget;
    pub fn gtk_file_chooser_set_select_multiple(
        chooser: *mut GtkFileChooser,
        select_multiple: gboolean,
    );
    pub fn gtk_file_chooser_get_filenames(chooser: *mut GtkFileChooser) -> *mut GSListNode;
    pub fn gtk_dialog_run(dialog: *mut GtkDialog) -> gint;
    pub fn gtk_dialog_add_button(
        dialog: *mut GtkDialog,
        button_text: *const c_char,
        response_id: gint,
    ) -> *mut GtkWidget;
    pub fn gtk_dialog_set_default_response(dialog: *mut GtkDialog, response_id: gint);
    pub fn gtk_message_dialog_new(
        parent: *mut GtkWindow,
        flags: c_int,
        type_: c_int,
        buttons: c_int,
        message_format: *const c_char,
        ...
    ) -> *mut GtkWidget;
    pub fn gtk_message_dialog_format_secondary_text(
        message_dialog: *mut GtkDialog,
        message_format: *const c_char,
        ...
    );

    // Cairo 2D Vector & Pixel Graphics
    pub fn cairo_set_source_rgba(cr: *mut cairo_t, r: c_double, g: c_double, b: c_double, a: c_double);
    pub fn cairo_new_path(cr: *mut cairo_t);
    pub fn cairo_new_sub_path(cr: *mut cairo_t);
    pub fn cairo_close_path(cr: *mut cairo_t);
    pub fn cairo_rectangle(cr: *mut cairo_t, x: c_double, y: c_double, w: c_double, h: c_double);
    pub fn cairo_fill(cr: *mut cairo_t);
    pub fn cairo_fill_preserve(cr: *mut cairo_t);
    pub fn cairo_stroke(cr: *mut cairo_t);
    pub fn cairo_stroke_preserve(cr: *mut cairo_t);
    pub fn cairo_clip(cr: *mut cairo_t);
    pub fn cairo_set_line_width(cr: *mut cairo_t, width: c_double);
    pub fn cairo_set_line_cap(cr: *mut cairo_t, line_cap: c_int);
    pub fn cairo_set_line_join(cr: *mut cairo_t, line_join: c_int);
    pub fn cairo_set_dash(
        cr: *mut cairo_t,
        dashes: *const c_double,
        num_dashes: c_int,
        offset: c_double,
    );
    pub fn cairo_move_to(cr: *mut cairo_t, x: c_double, y: c_double);
    pub fn cairo_line_to(cr: *mut cairo_t, x: c_double, y: c_double);
    pub fn cairo_curve_to(
        cr: *mut cairo_t,
        x1: c_double,
        y1: c_double,
        x2: c_double,
        y2: c_double,
        x3: c_double,
        y3: c_double,
    );
    pub fn cairo_arc(
        cr: *mut cairo_t,
        xc: c_double,
        yc: c_double,
        radius: c_double,
        angle1: c_double,
        angle2: c_double,
    );
    pub fn cairo_arc_negative(
        cr: *mut cairo_t,
        xc: c_double,
        yc: c_double,
        radius: c_double,
        angle1: c_double,
        angle2: c_double,
    );
    pub fn cairo_save(cr: *mut cairo_t);
    pub fn cairo_restore(cr: *mut cairo_t);
    pub fn cairo_translate(cr: *mut cairo_t, tx: c_double, ty: c_double);
    pub fn cairo_scale(cr: *mut cairo_t, sx: c_double, sy: c_double);
    pub fn cairo_select_font_face(
        cr: *mut cairo_t,
        family: *const c_char,
        slant: c_int,
        weight: c_int,
    );
    pub fn cairo_set_font_size(cr: *mut cairo_t, size: c_double);
    pub fn cairo_text_extents(
        cr: *mut cairo_t,
        utf8: *const c_char,
        extents: *mut cairo_text_extents_t,
    );
    pub fn cairo_show_text(cr: *mut cairo_t, utf8: *const c_char);
    pub fn cairo_image_surface_create_for_data(
        data: *mut u8,
        format: c_int,
        width: c_int,
        height: c_int,
        stride: c_int,
    ) -> *mut cairo_surface_t;
    pub fn cairo_set_source_surface(
        cr: *mut cairo_t,
        surface: *mut cairo_surface_t,
        x: c_double,
        y: c_double,
    );
    pub fn cairo_get_source(cr: *mut cairo_t) -> *mut cairo_pattern_t;
    pub fn cairo_pattern_set_filter(pattern: *mut cairo_pattern_t, filter: c_int);
    pub fn cairo_paint(cr: *mut cairo_t);
    pub fn cairo_surface_destroy(surface: *mut cairo_surface_t);
}

/// RAII handle owning an installed `GtkCssProvider` so theme switches never leak.
pub struct InstalledCss {
    screen: *mut GdkScreen,
    provider: *mut GtkCssProvider,
}

impl InstalledCss {
    /// Installs `css` onto the default GDK screen and returns an owning handle.
    pub fn install(css: &str) -> Self {
        let mut me = Self {
            screen: ptr::null_mut(),
            provider: ptr::null_mut(),
        };
        me.replace(css);
        me
    }

    /// Removes the previously installed provider (unreffing it cleanly) and installs `css`.
    pub fn replace(&mut self, css: &str) {
        self.clear();
        let c = cstr(css);
        // SAFETY: `c` is valid NUL-terminated UTF-8; `screen` is checked non-null before use.
        unsafe {
            let screen = gdk_screen_get_default();
            if screen.is_null() {
                return;
            }
            let provider = gtk_css_provider_new();
            if provider.is_null() {
                return;
            }
            gtk_css_provider_load_from_data(provider, c.as_ptr(), -1, ptr::null_mut());
            gtk_style_context_add_provider_for_screen(
                screen,
                provider,
                GTK_STYLE_PROVIDER_PRIORITY_APPLICATION,
            );
            self.screen = screen;
            self.provider = provider;
        }
    }

    /// Detaches and frees the installed provider if present.
    pub fn clear(&mut self) {
        if !self.provider.is_null() && !self.screen.is_null() {
            // SAFETY: both pointers were returned by GTK/GDK and owned by `self`.
            unsafe {
                gtk_style_context_remove_provider_for_screen(self.screen, self.provider);
                g_object_unref(self.provider as gpointer);
            }
        }
        self.provider = ptr::null_mut();
        self.screen = ptr::null_mut();
    }
}

impl Drop for InstalledCss {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Converts `&str` to a NUL-terminated `CString` (stripping interior NULs).
pub fn cstr(s: &str) -> CString {
    if s.as_bytes().contains(&0) {
        let clean: String = s.chars().filter(|&c| c != '\0').collect();
        CString::new(clean).unwrap_or_default()
    } else {
        CString::new(s).unwrap_or_default()
    }
}

/// Normalizes a GDK keyval to lowercase so CapsLock never breaks shortcuts.
#[inline]
pub fn keyval_to_lower(keyval: c_uint) -> c_uint {
    // SAFETY: pure integer GDK mapping function.
    unsafe { gdk_keyval_to_lower(keyval) }
}

/// Removes a GLib timeout source if `source_id != 0`.
#[inline]
pub fn remove_timeout(source_id: guint) {
    if source_id != 0 {
        // SAFETY: callers only pass an active ID returned by `g_timeout_add`.
        unsafe {
            let _ = g_source_remove(source_id);
        }
    }
}

/// Adds a CSS class to a widget.
pub fn add_class(widget: *mut GtkWidget, class: &str) {
    let c = cstr(class);
    // SAFETY: `widget` is a live GTK widget pointer and `c` is NUL-terminated.
    unsafe {
        let ctx = gtk_widget_get_style_context(widget);
        if !ctx.is_null() {
            gtk_style_context_add_class(ctx, c.as_ptr());
        }
    }
}

/// Removes a CSS class from a widget.
pub fn remove_class(widget: *mut GtkWidget, class: &str) {
    let c = cstr(class);
    // SAFETY: `widget` is a live GTK widget pointer and `c` is NUL-terminated.
    unsafe {
        let ctx = gtk_widget_get_style_context(widget);
        if !ctx.is_null() {
            gtk_style_context_remove_class(ctx, c.as_ptr());
        }
    }
}

/// Connects a GTK signal handler.
pub fn connect_signal(widget: gpointer, signal: &str, handler: gpointer, user_data: gpointer) {
    let s = cstr(signal);
    // SAFETY: `widget` is a valid GObject instance and `handler` matches the signal signature.
    unsafe {
        g_signal_connect_data(widget, s.as_ptr(), handler, user_data, ptr::null_mut(), 0);
    }
}

/// Extracts local file paths from a GTK drag-and-drop `GtkSelectionData`.
pub fn extract_dropped_paths(sel: *const GtkSelectionData) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    // SAFETY: `sel` is supplied by GTK during `drag-data-received`; GLib allocations are freed.
    unsafe {
        let uris = gtk_selection_data_get_uris(sel);
        if uris.is_null() {
            return paths;
        }
        let mut idx = 0isize;
        loop {
            let uri_ptr = *uris.offset(idx);
            if uri_ptr.is_null() {
                break;
            }
            let local = g_filename_from_uri(uri_ptr, ptr::null_mut(), ptr::null_mut());
            if !local.is_null() {
                if let Ok(s) = CStr::from_ptr(local).to_str() {
                    paths.push(PathBuf::from(s));
                }
                g_free(local as gpointer);
            }
            idx += 1;
        }
        g_strfreev(uris);
    }
    paths
}

/// Opens a native Linux GTK file or folder selection dialog (supports multi-select).
pub fn open_native_chooser(parent: *mut GtkWindow, folders: bool) -> Vec<PathBuf> {
    let title = cstr(if folders {
        "Add Folder to AskMe"
    } else {
        "Add Files to AskMe"
    });
    let cancel = cstr("Cancel");
    let open = cstr("Add");
    let action = if folders {
        GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER
    } else {
        GTK_FILE_CHOOSER_ACTION_OPEN
    };

    let mut out = Vec::new();
    // SAFETY: dialog is created, run modally, drained with matching `g_free`/`g_slist_free`, and destroyed.
    unsafe {
        let dialog = gtk_file_chooser_dialog_new(
            title.as_ptr(),
            parent,
            action,
            cancel.as_ptr(),
            GTK_RESPONSE_CANCEL,
            open.as_ptr(),
            GTK_RESPONSE_ACCEPT,
            ptr::null::<c_char>(),
        );
        if dialog.is_null() {
            return out;
        }
        gtk_file_chooser_set_select_multiple(dialog as *mut GtkFileChooser, TRUE);
        if gtk_dialog_run(dialog as *mut GtkDialog) == GTK_RESPONSE_ACCEPT {
            let list = gtk_file_chooser_get_filenames(dialog as *mut GtkFileChooser);
            let mut cur = list;
            while !cur.is_null() {
                let fname = (*cur).data as *mut c_char;
                if !fname.is_null() {
                    if let Ok(s) = CStr::from_ptr(fname).to_str() {
                        out.push(PathBuf::from(s));
                    }
                    g_free(fname as gpointer);
                }
                cur = (*cur).next;
            }
            if !list.is_null() {
                g_slist_free(list);
            }
        }
        gtk_widget_destroy(dialog);
    }
    out
}

/// Shows a modal warning with a safe default button and an optional second action.
/// Returns `true` only when the person picks `action`; Escape and Enter do not.
pub fn show_warning(
    parent: *mut GtkWindow,
    title: &str,
    detail: &str,
    dismiss: &str,
    action: Option<&str>,
) -> bool {
    let (fmt, title, detail) = (cstr("%s"), cstr(title), cstr(detail));
    // SAFETY: every string outlives the calls, texts go through a "%s" format so their
    // content is never interpreted, and the dialog is destroyed before returning.
    unsafe {
        let dialog = gtk_message_dialog_new(
            parent,
            GTK_DIALOG_MODAL,
            GTK_MESSAGE_WARNING,
            GTK_BUTTONS_NONE,
            fmt.as_ptr(),
            title.as_ptr(),
        );
        if dialog.is_null() {
            return false;
        }
        let dlg = dialog as *mut GtkDialog;
        gtk_message_dialog_format_secondary_text(dlg, fmt.as_ptr(), detail.as_ptr());
        gtk_dialog_add_button(dlg, cstr(dismiss).as_ptr(), GTK_RESPONSE_CANCEL);
        if let Some(label) = action {
            gtk_dialog_add_button(dlg, cstr(label).as_ptr(), GTK_RESPONSE_ACCEPT);
        }
        gtk_dialog_set_default_response(dlg, GTK_RESPONSE_CANCEL);
        let accepted = gtk_dialog_run(dlg) == GTK_RESPONSE_ACCEPT;
        gtk_widget_destroy(dialog);
        accepted
    }
}

/// Appends a closed rounded rectangle path to a Cairo context.
pub fn cairo_rounded_rect(cr: *mut cairo_t, x: f64, y: f64, w: f64, h: f64, radius: f64) {
    let r = radius.max(0.0).min(w * 0.5).min(h * 0.5);
    let half_pi = std::f64::consts::FRAC_PI_2;
    // SAFETY: `cr` is a valid Cairo drawing context supplied by GTK.
    unsafe {
        cairo_new_sub_path(cr);
        if r <= 0.1 {
            cairo_rectangle(cr, x, y, w, h);
        } else {
            cairo_arc(cr, x + w - r, y + r, r, -half_pi, 0.0);
            cairo_arc(cr, x + w - r, y + h - r, r, 0.0, half_pi);
            cairo_arc(cr, x + r, y + h - r, r, half_pi, std::f64::consts::PI);
            cairo_arc(
                cr,
                x + r,
                y + r,
                r,
                std::f64::consts::PI,
                3.0 * half_pi,
            );
            cairo_close_path(cr);
        }
    }
}

/// Draws a BGRA32 buffer centered and aspect-preserved onto a Cairo context.
/// Returns `(dest_x, dest_y, dest_w, dest_h)` for exact overlay alignment.
pub fn cairo_draw_bgra_fit(
    cr: *mut cairo_t,
    bgra: &[u8],
    img_w: usize,
    img_h: usize,
    canvas_w: f64,
    canvas_h: f64,
    pad: f64,
) -> (f64, f64, f64, f64) {
    let Some(expected) = img_w.checked_mul(img_h).and_then(|v| v.checked_mul(4)) else {
        return (0.0, 0.0, 0.0, 0.0);
    };
    if img_w == 0 || img_h == 0 || bgra.len() < expected {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let avail_w = (canvas_w - 2.0 * pad).max(16.0);
    let avail_h = (canvas_h - 2.0 * pad).max(16.0);
    let scale = (avail_w / img_w as f64).min(avail_h / img_h as f64);
    let dw = img_w as f64 * scale;
    let dh = img_h as f64 * scale;
    let dx = ((canvas_w - dw) * 0.5).floor();
    let dy = ((canvas_h - dh) * 0.5).floor();

    let mut owned = bgra[..expected].to_vec();
    // SAFETY: `owned` stays alive and uniquely borrowed for the duration of the surface draw.
    unsafe {
        let surf = cairo_image_surface_create_for_data(
            owned.as_mut_ptr(),
            CAIRO_FORMAT_RGB24,
            img_w as c_int,
            img_h as c_int,
            (img_w * 4) as c_int,
        );
        cairo_save(cr);
        cairo_translate(cr, dx, dy);
        cairo_scale(cr, scale, scale);
        cairo_set_source_surface(cr, surf, 0.0, 0.0);
        let pat = cairo_get_source(cr);
        cairo_pattern_set_filter(pat, CAIRO_FILTER_BILINEAR);
        cairo_paint(cr);
        cairo_restore(cr);
        cairo_surface_destroy(surf);
    }
    (dx, dy, dw, dh)
}

/// Draws a magnified crop of a normalized region `[x0, y0, x1, y1]` from a BGRA32
/// buffer into `(dx, dy, dw, dh)` clipped to a rounded square.
#[allow(clippy::too_many_arguments)]
pub fn cairo_draw_bgra_crop_scaled(
    cr: *mut cairo_t,
    bgra: &[u8],
    img_w: usize,
    img_h: usize,
    src_norm: [f32; 4],
    dx: f64,
    dy: f64,
    dw: f64,
    dh: f64,
    radius: f64,
) {
    let Some(expected) = img_w.checked_mul(img_h).and_then(|v| v.checked_mul(4)) else {
        return;
    };
    if img_w < 4 || img_h < 4 || bgra.len() < expected || dw < 8.0 || dh < 8.0 {
        return;
    }

    let x0 = (src_norm[0] as f64).clamp(0.0, 0.98) * img_w as f64;
    let y0 = (src_norm[1] as f64).clamp(0.0, 0.98) * img_h as f64;
    let x1 = (src_norm[2] as f64).clamp(src_norm[0] as f64 + 0.02, 1.0) * img_w as f64;
    let y1 = (src_norm[3] as f64).clamp(src_norm[1] as f64 + 0.02, 1.0) * img_h as f64;
    let sw = (x1 - x0).max(4.0);
    let sh = (y1 - y0).max(4.0);
    // Cover-fit crop so the loupe is crisp and filled edge to edge.
    let scale = (dw / sw).max(dh / sh);
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;

    let mut owned = bgra[..expected].to_vec();
    // SAFETY: `owned` remains valid until after `cairo_surface_destroy` returns.
    unsafe {
        let surf = cairo_image_surface_create_for_data(
            owned.as_mut_ptr(),
            CAIRO_FORMAT_RGB24,
            img_w as c_int,
            img_h as c_int,
            (img_w * 4) as c_int,
        );
        cairo_save(cr);
        cairo_rounded_rect(cr, dx, dy, dw, dh, radius);
        cairo_clip(cr);
        cairo_translate(cr, dx + dw * 0.5, dy + dh * 0.5);
        cairo_scale(cr, scale, scale);
        cairo_translate(cr, -cx, -cy);
        cairo_set_source_surface(cr, surf, 0.0, 0.0);
        let pat = cairo_get_source(cr);
        cairo_pattern_set_filter(pat, CAIRO_FILTER_BILINEAR);
        cairo_paint(cr);
        cairo_restore(cr);
        cairo_surface_destroy(surf);
    }
}

/// Draws UTF-8 text cleanly at `(x, y)` on a Cairo context.
pub fn cairo_text(
    cr: *mut cairo_t,
    family: &str,
    size: f64,
    bold: bool,
    x: f64,
    y: f64,
    text: &str,
) {
    let fam = cstr(family);
    let txt = cstr(text);
    // SAFETY: `cr` is valid and both strings are NUL-terminated.
    unsafe {
        cairo_select_font_face(cr, fam.as_ptr(), 0, if bold { 1 } else { 0 });
        cairo_set_font_size(cr, size);
        cairo_move_to(cr, x, y);
        cairo_show_text(cr, txt.as_ptr());
    }
}

/// Draws UTF-8 text horizontally centered on `cx` using exact `cairo_text_extents`.
pub fn cairo_text_centered(
    cr: *mut cairo_t,
    family: &str,
    size: f64,
    bold: bool,
    cx: f64,
    y: f64,
    text: &str,
) {
    let fam = cstr(family);
    let txt = cstr(text);
    let mut ext = cairo_text_extents_t::default();
    // SAFETY: `cr` is valid, strings are NUL-terminated, `ext` is initialized.
    unsafe {
        cairo_select_font_face(cr, fam.as_ptr(), 0, if bold { 1 } else { 0 });
        cairo_set_font_size(cr, size);
        cairo_text_extents(cr, txt.as_ptr(), &mut ext);
        let tx = cx - (ext.width * 0.5 + ext.x_bearing);
        cairo_move_to(cr, tx, y);
        cairo_show_text(cr, txt.as_ptr());
    }
}

/// Measures UTF-8 text advance width in pixels for exact badge sizing.
pub fn cairo_measure_text(cr: *mut cairo_t, family: &str, size: f64, bold: bool, text: &str) -> f64 {
    let fam = cstr(family);
    let txt = cstr(text);
    let mut ext = cairo_text_extents_t::default();
    // SAFETY: `cr` is valid, strings are NUL-terminated, `ext` is initialized.
    unsafe {
        cairo_select_font_face(cr, fam.as_ptr(), 0, if bold { 1 } else { 0 });
        cairo_set_font_size(cr, size);
        cairo_text_extents(cr, txt.as_ptr(), &mut ext);
    }
    ext.x_advance.max(ext.width)
}
