use super::TransferTables;

/// The tables map each component, interpolating between entries.
#[test]
fn test_transfer_tables_map_each_component() {
    let invert: Vec<f32> = (0..256).map(|i| 1.0 - i as f32 / 255.0).collect();
    let identity: Vec<f32> = (0..256).map(|i| i as f32 / 255.0).collect();
    let t = TransferTables([invert, identity.clone(), identity]);
    let (r, g, b) = t.map((0.0, 0.25, 1.0));
    assert!((r - 1.0).abs() < 1e-6 && (g - 0.25).abs() < 1e-3 && (b - 1.0).abs() < 1e-6);
    assert_eq!(t.map_bytes([0, 128, 255]), [255, 128, 255]);
}
