use deepseek_ultrafast_kv_transfer::digest;

pub fn fingerprint(profile: &str, numerics: &str, checkpoint: &str) -> String {
    digest(format!("{profile}\0woa64={numerics}\0checkpoint={checkpoint}").as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepseek_ultrafast_kv_transfer::Snapshot;

    #[test]
    fn changed_weights_reject_an_otherwise_compatible_snapshot() {
        let profile = "deepseek-ultrafast-kv-snapshot-v3-image-v2\0ns\0tp=4";
        let original = fingerprint(profile, "2048x4096/8:1", "weights-a");
        let snapshot = Snapshot::new(
            original.clone(),
            vec![1, 2],
            0,
            [0, 2, 2],
            vec![8],
            vec![0u8; 8].into(),
        );
        snapshot.validate(&original, 10, 8).unwrap();
        for incompatible in [
            fingerprint(profile, "2048x4096/8:1", "weights-b"),
            fingerprint(profile, "2048x4096/8:0", "weights-a"),
            fingerprint(profile, "-", "weights-a"),
        ] {
            assert!(snapshot.validate(&incompatible, 10, 8).is_err());
        }
    }
}
