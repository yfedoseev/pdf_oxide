use super::*;
use crate::object::Object;

/// A device family written as a one-element array is that family, as
/// its bare name is.
#[test]
fn test_a_one_element_device_family_array_is_the_family() {
    for (name, family) in [
        ("DeviceRGB", ColorSpace::DeviceRGB),
        ("DeviceGray", ColorSpace::DeviceGray),
        ("DeviceCMYK", ColorSpace::DeviceCMYK),
    ] {
        let array = Object::Array(vec![Object::Name(name.to_string())]);
        assert_eq!(parse_color_space(&array).expect(name), family, "[/{name}]");
        let bare = Object::Name(name.to_string());
        assert_eq!(parse_color_space(&bare).expect(name), family, "/{name}");
    }
}

/// A family name the reader does not know is still refused in either
/// form.
#[test]
fn test_an_unknown_family_is_refused_in_either_form() {
    let array = Object::Array(vec![Object::Name("NoSuchSpace".to_string())]);
    assert!(parse_color_space(&array).is_err());
    assert!(parse_color_space(&Object::Name("NoSuchSpace".to_string())).is_err());
}
