//! The Python version range the READMEs advertise is the one the package
//! metadata enforces: the floor of `requires-python` (pip refuses older
//! interpreters) and the highest version classifier.

const PYPROJECT: &str = include_str!("../pyproject.toml");

const READMES: &[(&str, &str)] = &[
    ("README.md", include_str!("../README.md")),
    ("python/README.md", include_str!("../python/README.md")),
];

fn requires_python_floor() -> String {
    let line = PYPROJECT
        .lines()
        .find(|l| l.trim_start().starts_with("requires-python"))
        .expect("pyproject.toml declares requires-python");
    let bound = line
        .split(">=")
        .nth(1)
        .expect("requires-python has a >= lower bound");
    bound
        .trim_matches(|c: char| c == '"' || c.is_whitespace())
        .to_string()
}

fn highest_classifier() -> String {
    let minor = PYPROJECT
        .lines()
        .filter_map(|l| {
            l.trim()
                .strip_prefix("\"Programming Language :: Python :: 3.")
        })
        .filter_map(|rest| rest.trim_end_matches(&['"', ','][..]).parse::<u32>().ok())
        .max()
        .expect("pyproject.toml lists a Python 3.x classifier");
    format!("3.{minor}")
}

#[test]
fn test_readme_python_range_matches_package_metadata() {
    let floor = requires_python_floor();
    let top = highest_classifier();
    for (path, text) in READMES {
        let advertised = text.contains(&format!("Python {floor} through {top}"))
            || text.contains(&format!("Python {floor}–{top}"));
        assert!(
            advertised,
            "{path} must advertise Python {floor} to {top}, the range pyproject.toml \
             enforces"
        );
    }
}
