//! Real-image and real-video object-detection quality gates for the shipped
//! embedded detector (`assets/detector.amw`).
//!
//! Fixtures are small RGB dumps of real COCO-2017 validation photographs with
//! ground-truth boxes (see tests/fixtures/real_detection/ATTRIBUTION.md), so
//! these tests exercise the exact quantized runtime and letterbox preprocessing
//! that ships in the binary — not synthetic decoded-head inputs. Each tab-
//! separated label row is:
//!
//!   kind  file  width  height  class  x0  y0  x1  y1  min_score
//!
//! `kind=image` runs `Detector::detect` on the raw frame; `kind=video` builds a
//! real-content MP4 from the same frame, runs the full video ingest pipeline
//! (ffmpeg decode + motion gating + detector + tracker) and checks the object
//! contract and detection quality on the ingested keyframes.

use std::path::{Path, PathBuf};
use std::process::Command;

use askme::ingest::ingest_single_path;
use askme::ml::detect::{Detector, DETECT_CLASSES};
use askme::ml::vision_net::RgbImage;
use askme::ml::{AskMeEncoder, Modality};

struct Label {
    kind: String,
    file: String,
    width: usize,
    height: usize,
    class: String,
    bbox: [f32; 4],
    min_score: f32,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/real_detection")
}

fn load_labels() -> Vec<Label> {
    let text = std::fs::read_to_string(fixture_dir().join("labels.tsv"))
        .expect("real detection fixture labels.tsv must exist");
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert!(cols.len() == 10, "bad label row: {line:?}");
        out.push(Label {
            kind: cols[0].to_string(),
            file: cols[1].to_string(),
            width: cols[2].parse().unwrap(),
            height: cols[3].parse().unwrap(),
            class: cols[4].to_string(),
            bbox: [
                cols[5].parse().unwrap(),
                cols[6].parse().unwrap(),
                cols[7].parse().unwrap(),
                cols[8].parse().unwrap(),
            ],
            min_score: cols[9].parse().unwrap(),
        });
    }
    assert!(out.iter().filter(|l| l.kind == "image").count() >= 4,
        "expected at least 4 real image fixtures");
    assert!(out.iter().any(|l| l.kind == "video"),
        "expected at least 1 real video fixture");
    out
}

fn load_image(l: &Label) -> RgbImage {
    let data = std::fs::read(fixture_dir().join(&l.file)).expect("read real fixture image");
    assert_eq!(data.len(), l.width * l.height * 3,
        "fixture {} size mismatch", l.file);
    RgbImage { width: l.width, height: l.height, data }
}

fn best_match(dets: &[askme::ml::detect::Detection], class: &str, gt: [f32; 4])
    -> Option<(f32, f32)>
{
    dets.iter()
        .filter(|d| d.label() == class)
        .map(|d| (d.score, askme::ml::detect::iou_xyxy(d.bbox, gt)))
        .filter(|(_, iou)| *iou >= 0.5)
        .max_by(|a, b| a.0.total_cmp(&b.0))
}

#[test]
fn real_image_detection_quality_label_iou_score() {
    let detector = Detector::new();
    let labels = load_labels();
    let mut passed = 0usize;
    let mut total = 0usize;
    let mut failures = Vec::new();
    for l in labels.iter().filter(|l| l.kind == "image") {
        total += 1;
        let img = load_image(l);
        let dets = detector.detect(&img);
        for d in &dets {
            assert!((d.class_id as usize) < DETECT_CLASSES);
            assert!(d.score.is_finite() && d.score >= 0.25 && d.score <= 1.0);
            assert!(d.bbox.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
            assert!(d.bbox[2] > d.bbox[0] && d.bbox[3] > d.bbox[1]);
        }
        match best_match(&dets, &l.class, l.bbox) {
            Some((score, _)) if score + 1e-5 >= l.min_score => {
                passed += 1;
            }
            Some((score, iou)) => {
                failures.push(format!(
                    "{}: {} detected with IoU {:.3} but score {:.3} < required {:.3}",
                    l.file, l.class, iou, score, l.min_score
                ));
            }
            None => {
                failures.push(format!(
                    "{}: expected class {:?} at IoU>=0.5 (gt {:?}); got detections {:?}",
                    l.file, l.class, l.bbox,
                    dets.iter().map(|d| (d.label(), d.score, d.bbox)).collect::<Vec<_>>()
                ));
            }
        }
    }
    assert!(total >= 4, "expected at least 4 real image fixtures, got {total}");
    assert!(
        passed * 4 >= total * 3,
        "real-image detection pass rate too low: {passed}/{total}; failures={failures:?}"
    );
    if !failures.is_empty() {
        eprintln!("WARNING: {} non-fatal fixture failure(s): {failures:?}", failures.len());
    }
}

#[test]
fn real_video_pipeline_detects_objects_with_label_iou_score() {
    let labels = load_labels();
    let dir = std::env::temp_dir().join(format!("askme_real_video_fixture_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let encoder = AskMeEncoder::new();
    let mut tested = 0usize;
    for (vi, l) in labels.iter().filter(|l| l.kind == "video").enumerate() {
        let img = load_image(l);
        // Write a P6 PPM (lossless) and let ffmpeg encode a short real-content MP4.
        let ppm_path = dir.join(format!("frame_{vi}.ppm"));
        let mut ppm = format!("P6\n{} {}\n255\n", img.width, img.height).into_bytes();
        ppm.extend_from_slice(&img.data);
        std::fs::write(&ppm_path, &ppm).unwrap();
        let mp4 = dir.join(format!("real_{vi}.mp4"));
        let st = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-loop", "1", "-i"])
            .arg(&ppm_path)
            .args([
                "-t", "1", "-r", "5", "-c:v", "libx264", "-preset", "ultrafast",
                "-pix_fmt", "yuv420p",
            ])
            .arg(&mp4)
            .status()
            .expect("ffmpeg must exist for real-video detection test");
        assert!(st.success(), "ffmpeg failed to encode real-content mp4");
        let files = ingest_single_path(&mp4, &encoder);
        assert_eq!(files.len(), 1);
        let f = &files[0];
        assert_eq!(f.modality, Modality::Video);
        assert!(!f.chunks.is_empty(), "{}: no ingested chunks", l.file);
        let class_id = askme::ml::detect::DETECT_CLASS_NAMES
            .iter().position(|n| *n == l.class.as_str())
            .expect("fixture class must be in detector vocabulary") as u8;
        let mut found: Option<(f32, f32)> = None;
        for ch in &f.chunks {
            for o in &ch.objects {
                assert!(o.track_id >= 1);
                assert!(f.tracks.iter().any(|t| t.track_id == o.track_id),
                    "object track {} missing from summaries", o.track_id);
                if o.class_id == class_id {
                    let iou = askme::ml::detect::iou_xyxy(o.bbox, l.bbox);
                    if iou >= 0.5 {
                        found = Some(match found {
                            Some((s, best_iou)) if s >= o.score => (s, best_iou),
                            _ => (o.score, iou),
                        });
                    }
                }
            }
        }
        match found {
            Some((score, iou)) => {
                assert!(score + 1e-5 >= l.min_score,
                    "{}: video {} detected with IoU {:.3} but score {:.3} < required {:.3}",
                    l.file, l.class, iou, score, l.min_score);
            }
            None => panic!(
                "{}: video pipeline did not detect {} at IoU>=0.5; chunks={:?}",
                l.file, l.class,
                f.chunks.iter().map(|c| c.objects.iter().map(|o| (o.class_id, o.score, o.bbox)).collect::<Vec<_>>()).collect::<Vec<_>>()
            ),
        }
        tested += 1;
    }
    assert!(tested >= 1, "no real video fixtures tested");
    let _ = std::fs::remove_dir_all(&dir);
}
