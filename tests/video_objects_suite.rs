//! R1/R5/R6 verification suite: detector decoding contract, per-class NMS,
//! letterboxed motion-gated video extraction, compact tracker, AKM3 semantics
//! and object-bound search queries.

use std::process::Command;
use askme::ingest::media::{extract_video, frame_luma_diff, VIDEO_FRAME_SIZE};
use askme::ingest::{ingest_single_path, IngestedChunk, IngestedFile};
use askme::index::{store, AskMeIndex};
use askme::ml::detect::{
    class_name, decode_outputs, iou_xyxy, preprocess_image, Detector, DETECT_CLASSES, DETECT_GRIDS,
    DETECT_INPUT,
};
use askme::ml::tensor::{Int8Vec, EMBED_DIM};
use askme::ml::vision_net::RgbImage;
use askme::ml::{AskMeEncoder, Modality};
use askme::objects::{color_name, estimate_color, DetectedObject, ObjectTracker};

fn identity_lb() -> askme::ml::detect::Letterbox {
    askme::ml::detect::Letterbox {
        src_w: DETECT_INPUT,
        src_h: DETECT_INPUT,
        new_w: DETECT_INPUT,
        new_h: DETECT_INPUT,
        pad_x: 0,
        pad_y: 0,
    }
}

/// Encodes one FCOS anchor target into raw AMW head outputs at `scale_idx`.
struct AnchorTarget {
    scale_idx: usize,
    gx: usize,
    gy: usize,
    class_id: usize,
    cls_logit: f32,
    ctr_logit: f32,
    bbox_ltrb: [f32; 4],
}

fn place_target(outputs: &mut [(Vec<f32>, Vec<f32>, Vec<f32>)], t: AnchorTarget) {
    let grid = DETECT_GRIDS[t.scale_idx];
    let cell_i = t.gy * grid + t.gx;
    let (cls, bx, ctr) = &mut outputs[t.scale_idx];
    cls[cell_i * DETECT_CLASSES + t.class_id] = t.cls_logit;
    ctr[cell_i] = t.ctr_logit;
    bx[cell_i * 4..cell_i * 4 + 4].copy_from_slice(&t.bbox_ltrb);
}

fn empty_head_outputs() -> Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    DETECT_GRIDS
        .iter()
        .map(|&grid| {
            (
                vec![-10.0f32; grid * grid * DETECT_CLASSES],
                vec![0.0f32; grid * grid * 4],
                vec![-10.0f32; grid * grid],
            )
        })
        .collect()
}

/// Target box `[0.2, 0.2, 0.6, 0.7]` on the stride-8 grid (20x20).
fn encode_box_on_stride8(
    gx: usize,
    gy: usize,
    target: [f32; 4],
) -> [f32; 4] {
    let g = DETECT_GRIDS[0] as f32;
    let cx = gx as f32 + 0.5;
    let cy = gy as f32 + 0.5;
    let l = (cx - target[0] * g).max(0.05);
    let t = (cy - target[1] * g).max(0.05);
    let r = (target[2] * g - cx).max(0.05);
    let b = (target[3] * g - cy).max(0.05);
    [l.ln(), t.ln(), r.ln(), b.ln()]
}

#[test]
fn detector_decode_per_class_nms_iou_label_multi_object_fixture() {
    // Two overlapping objects with DIFFERENT classes at the same location must both
    // survive NMS; a third duplicate of the same class overlapping them must be suppressed.
    let gt = [0.2f32, 0.2, 0.6, 0.7];
    let mut outputs = empty_head_outputs();
    // gx=8 (center 8.5/20=0.425), gy=9 (center 9.5/20=0.475) — inside gt.
    place_target(&mut outputs, AnchorTarget {
        scale_idx: 0, gx: 8, gy: 9, class_id: 0, cls_logit: 6.0, ctr_logit: 6.0,
        bbox_ltrb: encode_box_on_stride8(8, 9, gt),
    }); // person
    place_target(&mut outputs, AnchorTarget {
        scale_idx: 0, gx: 9, gy: 9, class_id: 2, cls_logit: 5.0, ctr_logit: 5.0,
        bbox_ltrb: encode_box_on_stride8(9, 9, gt),
    }); // car same box
    let dup_box = [0.21f32, 0.21, 0.61, 0.71];
    place_target(&mut outputs, AnchorTarget {
        scale_idx: 0, gx: 8, gy: 8, class_id: 0, cls_logit: 3.0, ctr_logit: 3.0,
        bbox_ltrb: encode_box_on_stride8(8, 8, dup_box),
    }); // dup person

    let dets = decode_outputs(&outputs, identity_lb(), 0.25, 0.5, 20);
    let person: Vec<_> = dets.iter().filter(|d| d.class_id == 0).collect();
    let car: Vec<_> = dets.iter().filter(|d| d.class_id == 2).collect();
    assert_eq!(person.len(), 1, "per-class NMS must keep only the best person: {dets:?}");
    assert_eq!(car.len(), 1, "different-class overlap must survive NMS: {dets:?}");
    assert!(!dets.iter().any(|d| d.class_id != 0 && d.class_id != 2));
    assert_eq!(class_name(person[0].class_id), "person");
    assert_eq!(class_name(car[0].class_id), "car");
    assert!(iou_xyxy(person[0].bbox, gt) >= 0.5, "person bbox {:?} vs {gt:?}", person[0].bbox);
    assert!(iou_xyxy(car[0].bbox, gt) >= 0.5, "car bbox {:?} vs {gt:?}", car[0].bbox);
    assert!(person[0].score > 0.8);
}

#[test]
fn detector_runtime_loads_amw_weights_and_emits_valid_boxes() {
    let det = Detector::new();
    assert!(Detector::weights_bytes() > 32_000, "model weights unexpectedly tiny");
    let mut data = vec![0u8; 160 * 160 * 3];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i * 29 + 7) % 251) as u8;
    }
    let img = RgbImage { width: 160, height: 160, data };
    let dets = det.detect(&img);
    assert!(dets.len() <= 64);
    for d in &dets {
        assert!((d.class_id as usize) < DETECT_CLASSES);
        assert!(d.score.is_finite() && d.score >= 0.0 && d.score <= 1.0);
        assert!(d.bbox.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        assert!(d.bbox[2] >= d.bbox[0] && d.bbox[3] >= d.bbox[1]);
    }
    // Deterministic inference.
    let again = det.detect(&img);
    assert_eq!(dets.len(), again.len());
    for (a, b) in dets.iter().zip(again.iter()) {
        assert_eq!(a.class_id, b.class_id);
        assert!((a.score - b.score).abs() < 1e-5);
    }
}

#[test]
fn preprocess_letterboxes_without_distortion() {
    // 320x240 -> 4:3 letterboxed into 160x160 => 160x120 image + 20px top/bottom pad.
    let mut data = vec![0u8; 320 * 240 * 3];
    for px in data.chunks_exact_mut(3) {
        px[0] = 200;
        px[1] = 40;
        px[2] = 20;
    }
    let img = RgbImage { width: 320, height: 240, data };
    let (nhwc, lb) = preprocess_image(&img);
    assert_eq!(nhwc.len(), DETECT_INPUT * DETECT_INPUT * 3);
    assert_eq!(lb.new_w, 160);
    assert_eq!(lb.new_h, 120);
    assert_eq!(lb.pad_y, 20);
    // Top rows must be the 114 gray pad (normalized 114/127.5 - 1).
    let pad = 114.0 / 127.5 - 1.0;
    assert!((nhwc[0] - pad).abs() < 1e-5);
    // Center pixel must be red (normalized 200/127.5 - 1 etc).
    let idx = ((80) * 160 + 80) * 3;
    assert!((nhwc[idx] - (200.0 / 127.5 - 1.0)).abs() < 1e-5);
    // Mapping a letterbox box back to source preserves aspect-correct coordinates.
    let src = lb.to_source_box([0.0, 20.0 / 160.0, 1.0, 140.0 / 160.0]);
    assert!((src[0] - 0.0).abs() < 1e-4);
    assert!((src[1] - 0.0).abs() < 1e-4);
    assert!((src[2] - 1.0).abs() < 1e-4);
    assert!((src[3] - 1.0).abs() < 1e-4);
}

#[test]
fn video_extract_letterboxed_motion_gated_and_bounded() {
    let dir = std::env::temp_dir().join(format!("askme_video_extract_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let static_mp4 = dir.join("static_red.mp4");
    let moving_mp4 = dir.join("moving_testsrc.mp4");

    let st = Command::new("ffmpeg")
        .args([
            "-v", "error", "-y", "-f", "lavfi", "-i",
            "color=c=red:s=160x90:r=10:d=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        ])
        .arg(&static_mp4)
        .status()
        .expect("ffmpeg must exist");
    assert!(st.success(), "ffmpeg static mp4 synthesis failed");
    let st = Command::new("ffmpeg")
        .args([
            "-v", "error", "-y", "-f", "lavfi", "-i",
            "testsrc2=s=160x90:r=10:d=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        ])
        .arg(&moving_mp4)
        .status()
        .expect("ffmpeg must exist");
    assert!(st.success(), "ffmpeg moving mp4 synthesis failed");

    // Static video: motion gate avoids redundant 4 fps detections (2 s heartbeat only).
    let stat = extract_video(&static_mp4).expect("extract static video");
    assert!(!stat.frames.is_empty());
    assert!(stat.frames.len() <= 4, "static video kept too many frames: {}", stat.frames.len());
    for f in &stat.frames {
        assert_eq!(f.image.width, VIDEO_FRAME_SIZE);
        assert_eq!(f.image.height, VIDEO_FRAME_SIZE);
        // 160x90 letterboxed into 160x160 adds ~35px top/bottom pad in 0x727272.
        let top = (f.image.data[0], f.image.data[1], f.image.data[2]);
        assert!((top.0 as i32 - 114).abs() <= 3 && (top.1 as i32 - 114).abs() <= 3 && (top.2 as i32 - 114).abs() <= 3,
            "expected gray letterbox pad, got {top:?}");
    }
    // Timestamps strictly increasing.
    for w in stat.frames.windows(2) {
        assert!(w[1].t > w[0].t);
    }

    // Moving video: 4 fps cap, <=0.5s gaps while moving, bounded memory.
    let mov = extract_video(&moving_mp4).expect("extract moving video");
    assert!(mov.frames.len() >= 4, "moving video should keep motion keyframes, got {}", mov.frames.len());
    assert!(mov.frames.len() <= 20, "4s @ 4fps must stay bounded, got {}", mov.frames.len());
    for w in mov.frames.windows(2) {
        let gap = w[1].t - w[0].t;
        assert!(gap <= 0.5 + 1e-3, "max gap while moving exceeded 0.5s: {gap}");
    }
    // Luma diff helper sanity: identical frames are 0, moving frames differ strictly.
    let a = &mov.frames[0].image;
    assert_eq!(frame_luma_diff(a, a), 0.0);
    let max_diff = mov
        .frames
        .windows(2)
        .map(|w| frame_luma_diff(&w[0].image, &w[1].image))
        .fold(0.0f32, f32::max);
    assert!(max_diff > 0.01, "moving video consecutive frames must differ in luma: {max_diff}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tracker_and_color_attributes_bind_consistently() {
    // Color classification from a real synthetic crop.
    let mut data = Vec::new();
    for _ in 0..40 {
        for _ in 0..40 {
            data.extend_from_slice(&[220u8, 20, 20]);
        }
    }
    let img = RgbImage { width: 40, height: 40, data };
    let red = estimate_color(&img, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(color_name(red), "red");

    let mut tracker = ObjectTracker::new(2.5);
    use askme::ml::detect::Detection;
    let d0 = Detection { class_id: 2, score: 0.9, bbox: [0.1, 0.2, 0.3, 0.6] };
    let o0 = tracker.update(0.0, &[d0]);
    let d1 = Detection { class_id: 2, score: 0.8, bbox: [0.12, 0.2, 0.32, 0.6] };
    let o1 = tracker.update(0.25, &[d1]);
    assert_eq!(o0[0].track_id, o1[0].track_id);
    let summaries = tracker.summaries();
    assert_eq!(summaries.len(), 1);
    assert!((summaries[0].first_sec - 0.0).abs() < 1e-6);
    assert!((summaries[0].last_sec - 0.25).abs() < 1e-6);
    assert_eq!(summaries[0].hits, 2);
}

fn chunk_with_objects(loc: &str, text: &str, objects: Vec<DetectedObject>) -> IngestedChunk {
    IngestedChunk {
        location: loc.to_string(),
        text: text.to_string(),
        start_sec: 0.0,
        end_sec: 1.0,
        salient_box: [0.0; 4],
        objects,
        embedding: Int8Vec { data: [0i8; EMBED_DIM], scale: 0.0 },
    }
}

fn obj(class_id: u8, bbox: [f32; 4], color: u8, track_id: u16) -> DetectedObject {
    DetectedObject {
        class_id,
        score: 0.9,
        bbox,
        track_id,
        color,
        position: 0,
    }
}

#[test]
fn object_bound_search_same_object_attributes_negation_and_akm2_roundtrip() {
    // Chunk A: red car on the left (true binding).
    // Chunk B: blue car on the left + red bottle on the right (attributes split across objects).
    // Chunk C: blue bottle on the right.
    let mk = |name: &str, objects: Vec<DetectedObject>| IngestedFile {
        display_name: name.to_string(),
        source_path: format!("/tmp/{name}"),
        archive_member: None,
        modality: Modality::Video,
        file_size: 100,
        mtime: 1,
        content_hash: name.len() as u64,
        duration_sec: 2.0,
        waveform: vec![],
        chunks: vec![chunk_with_objects(
            "00:00",
            "scene clip",
            objects,
        )],
        tracks: vec![askme::objects::TrackSummary {
            track_id: 1,
            class_id: 2,
            first_sec: 0.0,
            last_sec: 1.0,
            hits: 2,
            max_score: 0.9,
        }],
    };
    let mut index = AskMeIndex::new();
    index.upsert_files(vec![
        mk("a.mp4", vec![obj(2, [0.05, 0.3, 0.30, 0.7], 0, 1)]),
        mk("b.mp4", vec![
            obj(2, [0.05, 0.3, 0.30, 0.7], 4, 1),
            obj(12, [0.70, 0.3, 0.90, 0.8], 0, 2),
        ]),
        mk("c.mp4", vec![obj(12, [0.70, 0.3, 0.90, 0.8], 4, 2)]),
    ]);
    let encoder = AskMeEncoder::new();

    let res = index.search("red car on the left", &encoder, None, 10);
    assert!(!res.is_empty(), "object query must match at least the true chunk");
    assert_eq!(res[0].display_name, "a.mp4", "bound object must rank first: {:?}", res.iter().map(|r| (&r.display_name, r.score)).collect::<Vec<_>>());
    let score_of = |name: &str, rs: &[askme::index::FileSearchResult]| {
        rs.iter().find(|r| r.display_name == name).map(|r| r.score).unwrap_or(0.0)
    };
    let sa = score_of("a.mp4", &res);
    let sb = score_of("b.mp4", &res);
    let sc = score_of("c.mp4", &res);
    assert!(sa > sb + 0.05, "split-object attributes must score below bound object: a={sa} b={sb}");
    assert!(sa > sc + 0.10, "unrelated object must score lower: a={sa} c={sc}");

    // Negation: "car not red" should penalize red car vs car without red.
    let neg = index.search("car without red", &encoder, None, 10);
    let na = neg.iter().find(|r| r.display_name == "a.mp4").map(|r| r.score).unwrap_or(0.0);
    let nb = neg.iter().find(|r| r.display_name == "b.mp4").map(|r| r.score).unwrap_or(0.0);
    assert!(nb > na + 0.03, "negated color must bind to car class: a(red car)={na} b(blue car)={nb}");

    // AKM3 persistence round-trip preserves objects/tracks and regions.
    let dir = std::env::temp_dir().join(format!("askme_akm3_suite_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("objects.akm");
    store::save_index(&index, &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..4], b"AKM3");
    let loaded = store::load_index(&path).unwrap();
    assert_eq!(loaded.files[0].tracks.len(), 1);
    assert_eq!(loaded.chunks[0].objects.len(), 1);
    assert_eq!(loaded.chunks[0].objects[0].class_id, 2);
    assert_eq!(loaded.chunks[0].objects[0].color, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn video_pipeline_ingests_and_keeps_object_contract() {
    // End-to-end video ingestion on a short synthetic MP4: keyframes are
    // detector-processed, objects carry valid quantized fields and track IDs.
    let dir = std::env::temp_dir().join(format!("askme_video_pipe_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mp4 = dir.join("clip.mp4");
    let st = Command::new("ffmpeg")
        .args([
            "-v", "error", "-y", "-f", "lavfi", "-i",
            "testsrc2=s=160x90:r=10:d=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        ])
        .arg(&mp4)
        .status()
        .expect("ffmpeg must exist");
    assert!(st.success());
    let encoder = AskMeEncoder::new();
    let files = ingest_single_path(&mp4, &encoder);
    assert_eq!(files.len(), 1);
    let f = &files[0];
    assert_eq!(f.modality, Modality::Video);
    assert!(!f.chunks.is_empty());
    for ch in &f.chunks {
        assert!(ch.end_sec > ch.start_sec);
        for o in &ch.objects {
            assert!((o.class_id as usize) < DETECT_CLASSES);
            assert!(o.score >= 0.25 && o.score <= 1.0);
            assert!(o.track_id >= 1);
            assert!(o.bbox.iter().all(|v| *v >= 0.0 && *v <= 1.0));
            assert!(o.bbox[2] >= o.bbox[0] && o.bbox[3] >= o.bbox[1]);
            // Every detected object must belong to a file-level track summary.
            assert!(f.tracks.iter().any(|t| t.track_id == o.track_id),
                "object track {} missing from summaries", o.track_id);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
