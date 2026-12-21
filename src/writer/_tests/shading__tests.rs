use super::*;

#[test]
fn test_linear_gradient_two_color() {
    let gradient = LinearGradientBuilder::new()
        .from(0.0, 0.0)
        .to(100.0, 0.0)
        .add_stop(0.0, Color::new(1.0, 0.0, 0.0))
        .add_stop(1.0, Color::new(0.0, 0.0, 1.0))
        .build();

    if let (Object::Dictionary(dict), _) = gradient {
        assert!(dict.contains_key("ShadingType"));
        assert!(dict.contains_key("Coords"));
        assert!(dict.contains_key("Function"));
    } else {
        panic!("Expected dictionary");
    }
}

#[test]
fn test_radial_gradient() {
    let gradient = RadialGradientBuilder::centered(50.0, 50.0, 50.0)
        .add_stop(0.0, Color::white())
        .add_stop(1.0, Color::black())
        .build();

    if let Object::Dictionary(dict) = gradient {
        assert!(dict.contains_key("ShadingType"));
        if let Some(Object::Integer(st)) = dict.get("ShadingType") {
            assert_eq!(*st, 3); // Radial shading
        }
    } else {
        panic!("Expected dictionary");
    }
}

#[test]
fn test_gradient_presets() {
    let _ = GradientPresets::grayscale().build();
    let _ = GradientPresets::rainbow().build();
    let _ = GradientPresets::sunset().build();
}
