//! On a page of three columns, lines of the second and third columns that
//! open with a semicolon or a closing bracket stay in their columns: a run
//! opening with closing punctuation goes on with the run before it on its
//! line only within its own column, not across the white corridor between
//! two columns (guard).

mod common;

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 14 Tf 150 750 Td (Notes on the Harbour Walls) Tj ET\n\
         BT /F1 9 Tf 50 720 Td (rope keel field gull quay ledger pier) Tj ET\n\
         BT /F1 9 Tf 214 720 Td (shore net rope keel stone shore oar) Tj ET\n\
         BT /F1 9 Tf 378 720 Td (\\) or river cart ledger rope bell ledger) Tj ET\n\
         BT /F1 9 Tf 50 708 Td (boat river lamp quay net mast stone) Tj ET\n\
         BT /F1 9 Tf 214 708 Td (; and lamp mill tide pier boat bell) Tj ET\n\
         BT /F1 9 Tf 378 708 Td (gull tide cart gull shore river tide) Tj ET\n\
         BT /F1 9 Tf 50 696 Td (bell river cart sail quay harbour boat) Tj ET\n\
         BT /F1 9 Tf 214 696 Td (lamp keel harbour lamp mast tide) Tj ET\n\
         BT /F1 9 Tf 378 696 Td (\\) or shore harbour stone quay oar) Tj ET\n\
         BT /F1 9 Tf 50 684 Td (net stone mast sail oar tide bell stone) Tj ET\n\
         BT /F1 9 Tf 214 684 Td (; and tide dock stone mast quay) Tj ET\n\
         BT /F1 9 Tf 378 684 Td (keel river river gull oar pier keel quay) Tj ET\n\
         BT /F1 9 Tf 50 672 Td (mast river lamp cart boat ledger keel) Tj ET\n\
         BT /F1 9 Tf 214 672 Td (river field pier net mast mast stone) Tj ET\n\
         BT /F1 9 Tf 378 672 Td (\\) or lamp mast field rope tide cart tide) Tj ET\n\
         BT /F1 9 Tf 50 660 Td (harbour cart keel shore harbour bell) Tj ET\n\
         BT /F1 9 Tf 214 660 Td (; and tide boat rope gull shore stone) Tj ET\n\
         BT /F1 9 Tf 378 660 Td (dock mill lamp net river harbour cart) Tj ET\n\
         BT /F1 9 Tf 50 648 Td (bell sail field boat mast stone bell) Tj ET\n\
         BT /F1 9 Tf 214 648 Td (boat lamp cart net field oar field quay) Tj ET\n\
         BT /F1 9 Tf 378 648 Td (\\) or mill ledger gull harbour river) Tj ET\n\
         BT /F1 9 Tf 50 636 Td (gull ledger lamp keel quay harbour) Tj ET\n\
         BT /F1 9 Tf 214 636 Td (; and river rope tide cart mill keel) Tj ET\n\
         BT /F1 9 Tf 378 636 Td (field mill quay sail oar gull quay stone) Tj ET\n\
         BT /F1 9 Tf 50 624 Td (mill lamp stone bell rope quay oar) Tj ET\n\
         BT /F1 9 Tf 214 624 Td (mast ledger pier gull keel keel sail) Tj ET\n\
         BT /F1 9 Tf 378 624 Td (\\) or lamp river gull net quay ledger) Tj ET\n\
         BT /F1 9 Tf 50 612 Td (stone ledger boat harbour tide ledger) Tj ET\n\
         BT /F1 9 Tf 214 612 Td (; and rope mast oar oar cart stone) Tj ET\n\
         BT /F1 9 Tf 378 612 Td (oar sail mast gull oar stone dock) Tj ET\n\
         BT /F1 9 Tf 50 600 Td (mast mast bell oar mill net net oar) Tj ET\n\
         BT /F1 9 Tf 214 600 Td (stone dock mast oar mill stone boat) Tj ET\n\
         BT /F1 9 Tf 378 600 Td (\\) or lamp lamp sail rope river sail) Tj ET\n\
         BT /F1 9 Tf 50 588 Td (river pier keel harbour field boat rope) Tj ET\n\
         BT /F1 9 Tf 214 588 Td (; and field mast keel sail boat river) Tj ET\n\
         BT /F1 9 Tf 378 588 Td (keel stone keel river pier bell bell) Tj ET\n\
         BT /F1 9 Tf 50 576 Td (stone stone tide river keel ledger) Tj ET\n\
         BT /F1 9 Tf 214 576 Td (stone harbour field keel sail oar oar) Tj ET\n\
         BT /F1 9 Tf 378 576 Td (\\) or harbour stone shore stone shore) Tj ET\n\
         BT /F1 9 Tf 50 564 Td (rope rope mast quay cart sail quay) Tj ET\n\
         BT /F1 9 Tf 214 564 Td (; and field pier boat rope quay tide) Tj ET\n\
         BT /F1 9 Tf 378 564 Td (lamp lamp river lamp stone dock) Tj ET\n\
         BT /F1 9 Tf 50 552 Td (field lamp harbour rope dock net tide) Tj ET\n\
         BT /F1 9 Tf 214 552 Td (dock stone boat harbour gull net pier) Tj ET\n\
         BT /F1 9 Tf 378 552 Td (\\) or harbour rope gull keel harbour) Tj ET\n\
         BT /F1 9 Tf 50 540 Td (net bell river gull sail shore keel boat) Tj ET\n\
         BT /F1 9 Tf 214 540 Td (; and river pier gull quay mill river) Tj ET\n\
         BT /F1 9 Tf 378 540 Td (field cart harbour mill lamp harbour) Tj ET\n\
         BT /F1 9 Tf 50 528 Td (rope boat bell keel shore sail mast) Tj ET\n\
         BT /F1 9 Tf 214 528 Td (cart bell tide stone gull mill rope rope) Tj ET\n\
         BT /F1 9 Tf 378 528 Td (\\) or mast rope rope cart ledger shore) Tj ET\n\
         BT /F1 9 Tf 50 516 Td (river shore stone ledger shore oar) Tj ET\n\
         BT /F1 9 Tf 214 516 Td (; and tide tide field pier quay dock) Tj ET\n\
         BT /F1 9 Tf 378 516 Td (shore rope keel keel pier cart tide oar) Tj ET\n\
         BT /F1 9 Tf 50 504 Td (stone harbour pier oar bell sail boat) Tj ET\n\
         BT /F1 9 Tf 214 504 Td (net net lamp rope harbour mill oar) Tj ET\n\
         BT /F1 9 Tf 378 504 Td (\\) or stone boat harbour shore river) Tj ET\n\
         BT /F1 9 Tf 50 492 Td (quay shore ledger lamp net cart dock) Tj ET\n\
         BT /F1 9 Tf 214 492 Td (; and cart mast net quay net field field) Tj ET\n\
         BT /F1 9 Tf 378 492 Td (tide shore cart mast ledger keel) Tj ET\n\
         BT /F1 9 Tf 50 480 Td (mast ledger harbour mill pier harbour) Tj ET\n\
         BT /F1 9 Tf 214 480 Td (sail net pier bell stone gull mill quay) Tj ET\n\
         BT /F1 9 Tf 378 480 Td (\\) or rope sail pier boat ledger shore) Tj ET\n\
         BT /F1 9 Tf 50 468 Td (pier field keel river oar gull field) Tj ET\n\
         BT /F1 9 Tf 214 468 Td (; and mast ledger oar pier lamp rope) Tj ET\n\
         BT /F1 9 Tf 378 468 Td (shore tide oar quay bell tide net tide) Tj ET\n\
         BT /F1 9 Tf 50 456 Td (mast bell harbour oar river field sail) Tj ET\n\
         BT /F1 9 Tf 214 456 Td (river field cart rope bell dock tide oar) Tj ET\n\
         BT /F1 9 Tf 378 456 Td (\\) or ledger mast stone field gull boat) Tj ET\n\
         BT /F1 9 Tf 50 444 Td (net ledger net harbour pier oar shore) Tj ET\n\
         BT /F1 9 Tf 214 444 Td (; and boat ledger harbour river mast) Tj ET\n\
         BT /F1 9 Tf 378 444 Td (tide pier shore mill quay shore mill) Tj ET\n\
         BT /F1 9 Tf 50 432 Td (river stone cart boat rope rope river) Tj ET\n\
         BT /F1 9 Tf 214 432 Td (ledger quay mast tide dock pier net) Tj ET\n\
         BT /F1 9 Tf 378 432 Td (\\) or cart net quay cart river cart quay) Tj ET\n\
         BT /F1 9 Tf 50 420 Td (bell sail ledger pier dock keel lamp) Tj ET\n\
         BT /F1 9 Tf 214 420 Td (; and sail net gull gull field keel field) Tj ET\n\
         BT /F1 9 Tf 378 420 Td (harbour tide river dock net rope mill) Tj ET\n\
         BT /F1 9 Tf 50 408 Td (tide harbour tide rope lamp gull mill) Tj ET\n\
         BT /F1 9 Tf 214 408 Td (boat harbour ledger pier dock bell) Tj ET\n\
         BT /F1 9 Tf 378 408 Td (\\) or field dock field shore oar ledger) Tj ET\n\
         BT /F1 9 Tf 50 396 Td (pier harbour quay tide stone river tide) Tj ET\n\
         BT /F1 9 Tf 214 396 Td (; and gull rope field field oar stone) Tj ET\n\
         BT /F1 9 Tf 378 396 Td (bell bell ledger river boat mast quay) Tj ET\n\
         BT /F1 9 Tf 50 384 Td (mast bell field pier tide dock field net) Tj ET\n\
         BT /F1 9 Tf 214 384 Td (bell river ledger oar shore gull rope) Tj ET\n\
         BT /F1 9 Tf 378 384 Td (\\) or mill bell oar bell lamp river field) Tj ET\n\
         BT /F1 9 Tf 50 372 Td (pier boat bell gull field rope field) Tj ET\n\
         BT /F1 9 Tf 214 372 Td (; and bell net ledger stone dock lamp) Tj ET\n\
         BT /F1 9 Tf 378 372 Td (shore bell sail harbour mill bell stone) Tj ET\n",
    )
}

#[test]
fn test_column_lines_opening_with_a_semicolon_or_a_bracket_stay_in_their_columns() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    for line in text.lines() {
        for mark in ["; and", ") or"] {
            if let Some(at) = line.find(mark) {
                assert_eq!(
                    at, 0,
                    "a column's line was joined to the one beside it: {line:?}\n{text}"
                );
            }
        }
    }
}
