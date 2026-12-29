//! Documents must be indexed with the text, page, slide, and sheet a person sees.

use askme::ingest::documents::{extract_pdf, extract_pptx, extract_xlsx};

/// Minimal ZIP writer (stored entries only), enough for OpenXML packages.
fn make_zip(files: &[(&str, &str)]) -> Vec<u8> {
    let (mut out, mut central) = (Vec::new(), Vec::new());
    for (name, body) in files {
        let offset = out.len() as u32;
        let size = (body.len() as u32).to_le_bytes();
        let name_len = (name.len() as u16).to_le_bytes();
        out.extend_from_slice(&[0x50, 0x4B, 3, 4, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        out.extend_from_slice(&size);
        out.extend_from_slice(&size);
        out.extend_from_slice(&name_len);
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(body.as_bytes());

        central.extend_from_slice(&[0x50, 0x4B, 1, 2, 20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        central.extend_from_slice(&size);
        central.extend_from_slice(&size);
        central.extend_from_slice(&name_len);
        central.extend_from_slice(&[0; 12]);
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let cd_offset = out.len() as u32;
    let count = (files.len() as u16).to_le_bytes();
    out.extend_from_slice(&central);
    out.extend_from_slice(&[0x50, 0x4B, 5, 6, 0, 0, 0, 0]);
    out.extend_from_slice(&count);
    out.extend_from_slice(&count);
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out
}

fn slide(text: &str) -> String {
    format!("<p:sld><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:sld>")
}

#[test]
fn pptx_uses_presentation_order_and_attaches_notes_to_their_own_slide() {
    let rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    let deck = make_zip(&[
        (
            "ppt/presentation.xml",
            r#"<p:presentation><p:sldIdLst><p:sldId id="258" r:id="rId3"/><p:sldId id="256" r:id="rId1"/><p:sldId id="257" r:id="rId2"/></p:sldIdLst></p:presentation>"#,
        ),
        (
            "ppt/_rels/presentation.xml.rels",
            &format!(
                r#"<Relationships><Relationship Id="rId1" Type="{rel}/slide" Target="slides/slide1.xml"/><Relationship Id="rId2" Type="{rel}/slide" Target="/ppt/slides/slide2.xml"/><Relationship Id="rId3" Type="{rel}/slide" Target="slides/slide3.xml"/></Relationships>"#
            ),
        ),
        ("ppt/slides/slide1.xml", &slide("Welcome")),
        ("ppt/slides/slide2.xml", &slide("Agenda")),
        ("ppt/slides/slide3.xml", &slide("Walrus sanctuary")),
        (
            "ppt/slides/_rels/slide2.xml.rels",
            &format!(
                r#"<Relationships><Relationship Id="rId1" Type="{rel}/notesSlide" Target="../notesSlides/notesSlide1.xml"/></Relationships>"#
            ),
        ),
        ("ppt/notesSlides/notesSlide1.xml", &slide("Thank the volunteers")),
    ]);
    let got: Vec<(String, String)> = extract_pptx(&deck)
        .unwrap()
        .into_iter()
        .map(|s| (s.label, s.text))
        .collect();
    let want = [
        ("Slide 1", "Walrus sanctuary"),
        ("Slide 2", "Welcome"),
        ("Slide 3", "Agenda\n\n[Speaker Notes]\nThank the volunteers"),
    ];
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert_eq!((g.0.as_str(), g.1.as_str()), w);
    }
}

#[test]
fn xlsx_labels_use_real_sheet_names_and_row_numbers() {
    let book = make_zip(&[
        (
            "xl/workbook.xml",
            r#"<workbook><sheets><sheet name="R&amp;D Budget" sheetId="7" r:id="rId9"/><sheet name="Payroll" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
        ),
        (
            "xl/_rels/workbook.xml.rels",
            r#"<Relationships><Relationship Id="rId1" Type="t/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId9" Type="t/worksheet" Target="/xl/worksheets/sheet2.xml"/></Relationships>"#,
        ),
        (
            "xl/worksheets/sheet1.xml",
            r#"<worksheet><sheetData><row r="38"><c r="A38"><v>5200</v></c></row><row><c><v>17</v></c></row></sheetData></worksheet>"#,
        ),
        (
            "xl/worksheets/sheet2.xml",
            r#"<worksheet><sheetData><row r="1"><c t="inlineStr"><is><t>Lantern oil</t></is></c></row></sheetData></worksheet>"#,
        ),
    ]);
    let labels: Vec<String> = extract_xlsx(&book).unwrap().into_iter().map(|s| s.label).collect();
    assert_eq!(labels, ["R&D Budget · Rows 1-1", "Payroll · Rows 38-39"]);
}

/// Builds a two-page PDF the way browsers do: glyph numbers plus a ToUnicode map.
fn glyph_encoded_pdf(pages: &[&str]) -> Vec<u8> {
    let n = pages.len();
    let kids: String = (0..n).map(|i| format!("{} 0 R ", 7 + 2 * i)).collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {n} >>"),
        "<< /Type /Font /Subtype /Type0 /BaseFont /Demo /Encoding /Identity-H /DescendantFonts [4 0 R] /ToUnicode 6 0 R >>".to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Demo /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 600 /FontDescriptor 5 0 R >>".to_string(),
        "<< /Type /FontDescriptor /FontName /Demo /Flags 4 /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>".to_string(),
    ];
    // Typical TrueType layout: glyph number = character code - 29.
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange 1 beginbfrange <0003> <0060> <0020> endbfrange endcmap end end";
    objects.push(format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()));
    for (i, text) in pages.iter().enumerate() {
        let hex: String = text.bytes().map(|b| format!("{:04X}", b - 29)).collect();
        let content = format!("BT /F1 12 Tf 72 700 Td <{hex}> Tj ET");
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
            8 + 2 * i
        ));
        objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()));
    }
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes());
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer << /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objects.len() + 1).as_bytes(),
    );
    pdf
}

#[test]
fn glyph_encoded_pdf_is_read_as_text_and_never_as_noise() {
    let pdf = glyph_encoded_pdf(&[
        "The northern warehouse shipped four thousand umbrellas in October",
        "Page two covers the penguin conservation budget and the expedition",
    ]);
    let pages = extract_pdf(&pdf, None);
    let has_poppler = std::process::Command::new("pdftotext").arg("-v").output().is_ok();
    if has_poppler {
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[1].label, "Page 2");
        assert!(pages[1].text.contains("penguin conservation budget"), "{:?}", pages[1].text);
    } else {
        assert!(pages.is_empty(), "glyph numbers must not be indexed as text: {pages:?}");
    }
}
