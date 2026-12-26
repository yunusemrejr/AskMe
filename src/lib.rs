//! # AskMe — Edge-Optimized Multimodal Local Search Engine
//!
//! `AskMe` is a compact, zero-dependency Rust desktop application and library
//! that indexes documents, source code, archives, images, audio, and video
//! completely locally using custom neural networks and signal-processing
//! pipelines, mapping all modalities into a single 256-dimensional unit
//! hypersphere (`S^255`) quantized to 8-bit integers for sub-millisecond
//! section- and timestamp-level retrieval.
//!
//! ## Architecture Overview
//!
//! - [`ml`]: Custom neural primitives (`tensor`, `fft`, `concepts`,
//!   `projection`, `text_net`, `vision_net`, `audio_net`) built from scratch
//!   without any third-party ML libraries or external pretrained weights.
//! - [`ingest`]: Universal file, recursive folder, archive (ZIP/TAR/GZ/7z/XZ/ZST),
//!   document (DOCX/PPTX/XLSX/ODT/PDF/EPUB/Markdown/Code), image, audio, and
//!   video decoders with bounded parallel worker execution.
//! - [`index`]: Int8 quantized multimodal vector store, online corpus adaptation
//!   (BM25+ IDF, PPMI co-occurrence expansion, isotropic mean-centering),
//!   compositional multi-facet soft-AND scoring, and compact `AKM1` persistence.
//! - [`media`]: Synchronized inline video frame + PipeWire/ALSA audio playback
//!   controller for instant jump-to-timestamp previewing.
//! - [`ui`]: Minimalist cyberpunk neon native Linux GTK 3 + Cairo GUI with
//!   crisp pixel-art animations, drag-and-drop ingestion, highlighted document
//!   reading, and inline video/audio/image inspection.

#![deny(unsafe_code)]

pub mod index;
pub mod ingest;
pub mod media;
pub mod ml;
pub mod objects;
pub mod ui;
