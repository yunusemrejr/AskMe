//! Build script for AskMe.
//!
//! 1. Compiles AskMe's tiny C11 AVX2+FMA SIMD kernel library (`src/native/simd_kernels.c`)
//!    with runtime CPUID dispatch and links it statically (zero external crates).
//! 2. Queries `pkg-config` for GTK 3 and Cairo link flags so the native Linux GUI
//!    links cleanly against host desktop libraries.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-changed=src/native/simd_kernels.c");
    println!("cargo:rustc-check-cfg=cfg(askme_native_simd)");

    if compile_native_simd() {
        println!("cargo:rustc-cfg=askme_native_simd");
    }

    let libs = query_pkg_config(&["gtk+-3.0", "cairo", "pango"]).unwrap_or_else(|| {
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

fn compile_native_simd() -> bool {
    let out_dir = match env::var("OUT_DIR") {
        Ok(v) => PathBuf::from(v),
        Err(_) => return false,
    };
    let src = PathBuf::from("src/native/simd_kernels.c");
    if !src.exists() {
        return false;
    }
    let obj = out_dir.join("askme_simd_kernels.o");
    let lib = out_dir.join("libaskme_simd.a");

    let cc = env::var("CC")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "cc".to_string());

    let compile = Command::new(&cc)
        .args([
            "-std=c11",
            "-O3",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-c",
        ])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .status();

    if !matches!(compile, Ok(s) if s.success()) {
        return false;
    }

    let archive = Command::new("ar")
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .status();

    if !matches!(archive, Ok(s) if s.success()) {
        return false;
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=askme_simd");
    true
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
