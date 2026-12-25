//! Build script for AskMe.
//!
//! Queries `pkg-config` for GTK 3 and Cairo link flags so the native Linux GUI
//! links cleanly against the host desktop libraries without requiring heavy
//! crate bindings or procedural macros.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");

    let libs = query_pkg_config(&["gtk+-3.0", "cairo", "pango"])
        .unwrap_or_else(|| {
            vec![
                "gtk-3".to_string(),
                "gdk-3".to_string(),
                "cairo".to_string(),
                "pango-1.0".to_string(),
                "gobject-2.0".to_string(),
                "glib-2.0".to_string(),
            ]
        });

    for lib in libs {
        println!("cargo:rustc-link-lib={lib}");
    }
}

fn query_pkg_config(pkgs: &[&str]) -> Option<Vec<String>> {
    let mut cmd = Command::new("pkg-config");
    cmd.arg("--libs-only-l");
    for pkg in pkgs {
        cmd.arg(pkg);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut libs = Vec::new();
    for token in stdout.split_whitespace() {
        if let Some(name) = token.strip_prefix("-l") {
            if !name.is_empty() && !libs.iter().any(|existing| existing == name) {
                libs.push(name.to_string());
            }
        }
    }
    if libs.is_empty() {
        None
    } else {
        Some(libs)
    }
}
