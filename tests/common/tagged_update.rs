//! A structure tree added to a one-page PDF by an incremental update, for
//! fixtures whose page is built elsewhere (`stream_page`) and whose stream
//! marks its content with MCIDs. The update rewrites the catalog (object 1)
//! to name the tree and mark the document tagged, and the page (object 3) to
//! carry `/StructParents 0`; the tree's objects follow the file's last one.
#![allow(dead_code)]

/// One structure element: its type, its parent's index in the element list
/// (`None`: the tree's root) and its kids in order — MCIDs on the page or
/// other elements by index.
pub struct Elem {
    pub role: &'static str,
    pub parent: Option<usize>,
    pub kids: &'static [Kid],
}

/// A kid of a structure element.
pub enum Kid {
    Mcid(u32),
    Elem(usize),
}

/// `pdf` with a structure tree of `elems` over its page's marked content;
/// `mcids` is how many MCIDs the page's stream marks (0 to `mcids - 1`);
/// `roles` the tree's role map (a custom type and the standard one it maps to).
pub fn tagged(pdf: &[u8], elems: &[Elem], mcids: u32, roles: &[(&str, &str)]) -> Vec<u8> {
    let text = String::from_utf8_lossy(pdf);
    let trailer = &text[text.rfind("trailer").expect("trailer")..];
    let size: usize = trailer
        .split("/Size ")
        .nth(1)
        .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|s| s.parse().ok())
        .expect("size");
    let prev: usize = text[text.rfind("startxref").expect("startxref") + 10..]
        .split_whitespace()
        .next()
        .and_then(|s| s.parse().ok())
        .expect("startxref");
    let page_start = text.find("\n3 0 obj\n").expect("page object") + "\n3 0 obj\n".len();
    let page_end = page_start + text[page_start..].find("\nendobj").expect("page end");
    let page = &text[page_start..page_end];
    let page = format!("{}/StructParents 0 >>", &page[..page.rfind(">>").expect("page dict")]);
    let root = size;
    let parent_tree = size + 1;
    let first = size + 2;
    let num = |i: usize| first + i;
    let mut owner = vec![None; mcids as usize];
    let mut objects: Vec<(usize, String)> = vec![
        (
            1,
            format!(
                "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot {root} 0 R >>"
            ),
        ),
        (3, page),
    ];
    let mut top = String::new();
    for (i, e) in elems.iter().enumerate() {
        let mut kids = String::new();
        for k in e.kids {
            match k {
                Kid::Mcid(m) => {
                    owner[*m as usize] = Some(num(i));
                    kids.push_str(&format!("{m} "));
                },
                Kid::Elem(j) => kids.push_str(&format!("{} 0 R ", num(*j))),
            }
        }
        let parent = e.parent.map_or(root, num);
        if e.parent.is_none() {
            top.push_str(&format!("{} 0 R ", num(i)));
        }
        objects.push((
            num(i),
            format!("<< /Type /StructElem /S /{} /P {parent} 0 R /Pg 3 0 R /K [{kids}] >>", e.role),
        ));
    }
    let nums: String = owner
        .iter()
        .map(|o| o.map_or("null ".to_string(), |n| format!("{n} 0 R ")))
        .collect();
    let role_map: String = roles.iter().map(|(k, v)| format!("/{k} /{v} ")).collect();
    objects.push((
        root,
        format!(
            "<< /Type /StructTreeRoot /K [{top}] /ParentTree {parent_tree} 0 R /RoleMap << {role_map}>> >>"
        ),
    ));
    objects.push((parent_tree, format!("<< /Nums [0 [{nums}]] >>")));
    objects.sort_by_key(|o| o.0);
    let mut out = pdf.to_vec();
    let mut xref = String::from("xref\n0 1\n0000000000 65535 f \n");
    for (n, body) in &objects {
        xref.push_str(&format!("{n} 1\n{:010} 00000 n \n", out.len()));
        out.extend_from_slice(format!("{n} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let start = out.len();
    let size = objects.iter().map(|o| o.0).max().unwrap_or(0) + 1;
    out.extend_from_slice(xref.as_bytes());
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {size} /Root 1 0 R /Prev {prev} >>\nstartxref\n{start}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}
