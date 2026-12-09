//! Low-rate packets with in-band FEC (VAD and TOC bit 1): the redundant copy of the previous
//! frames sits in front of the main frames and must be stepped over, not read as the main frame.
//!
//! The vectors come from the C reference encoder and the shipped module's encoder with FEC and an
//! expected loss set, paired with what each reference decoder produced. See
//! `testdata/PROVENANCE.md`.

#![cfg(test)]

use super::decoder::MlowDecoder;

fn frames(json: &str) -> Vec<Vec<u8>> {
    let hex: Vec<String> = serde_json::from_str(json).expect("fixture frames");
    hex.iter()
        .map(|h| hex::decode(h).expect("fixture hex"))
        .collect()
}

fn pcm(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
        .collect()
}

fn corr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let (ma, mb) = (
        a.iter().map(|&v| f64::from(v)).sum::<f64>() / n,
        b.iter().map(|&v| f64::from(v)).sum::<f64>() / n,
    );
    let (mut sxy, mut sxx, mut syy) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (dx, dy) = (f64::from(x) - ma, f64::from(y) - mb);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    sxy / (sxx * syy).sqrt()
}

fn check_fec_against_reference(frames_json: &str, ref_raw: &[u8], min_snr_db: f64) {
    let packets = frames(frames_json);
    let with_fec = packets.iter().filter(|p| p[0] & 0x42 == 0x42).count();
    assert!(
        with_fec * 2 > packets.len(),
        "the fixture must stay mostly FEC packets, has {with_fec} of {}",
        packets.len()
    );
    assert!(
        packets.iter().all(|p| p[0] & 0x04 != 0),
        "the fixture must stay a pure low-rate stream"
    );
    let refp = pcm(ref_raw);
    let mut dec = MlowDecoder::new();
    let mut out = Vec::new();
    for p in &packets {
        out.extend_from_slice(&dec.decode(p));
        let r = dec.take_frame_report();
        assert_eq!(r.off_point, 0, "no low-rate packet may be refused");
        assert_eq!(
            r.concealed, 0,
            "every low-rate packet must parse to its end"
        );
    }
    assert_eq!(out.len(), refp.len(), "decoded length vs reference");
    let c = corr(&refp, &out);
    let (mut sig, mut err) = (0f64, 0f64);
    for (&r, &o) in refp.iter().zip(&out) {
        sig += f64::from(r) * f64::from(r);
        err += (f64::from(r) - f64::from(o)).powi(2);
    }
    let snr_db = 10.0 * (sig / err.max(1e-30)).log10();
    assert!(c > 0.999, "lag-0 corr {c:.6} vs the reference");
    assert!(snr_db > min_snr_db, "SNR {snr_db:.1} dB vs the reference");
}

#[test]
fn low_rate_fec_60ms_decode_matches_the_c_reference() {
    check_fec_against_reference(
        include_str!("testdata/lr_c_fec60_frames.json"),
        include_bytes!("testdata/lr_c_fec60_ref.raw"),
        30.0,
    );
}

#[test]
fn low_rate_fec_20ms_decode_matches_the_c_reference() {
    check_fec_against_reference(
        include_str!("testdata/lr_c_fec20_frames.json"),
        include_bytes!("testdata/lr_c_fec20_ref.raw"),
        30.0,
    );
}

#[test]
fn low_rate_fec_120ms_decode_matches_the_c_reference() {
    check_fec_against_reference(
        include_str!("testdata/lr_c_fec120_frames.json"),
        include_bytes!("testdata/lr_c_fec120_ref.raw"),
        30.0,
    );
}

#[test]
fn low_rate_fec_60ms_decode_matches_the_shipped_wasm() {
    check_fec_against_reference(
        include_str!("testdata/lr_wasm_fec60_frames.json"),
        include_bytes!("testdata/lr_wasm_fec60_ref.raw"),
        28.0,
    );
}

#[test]
fn low_rate_fec_120ms_decode_matches_the_shipped_wasm() {
    check_fec_against_reference(
        include_str!("testdata/lr_wasm_fec120_frames.json"),
        include_bytes!("testdata/lr_wasm_fec120_ref.raw"),
        28.0,
    );
}

/// Adversarial input on FEC packets: truncations and byte flips must neither panic nor produce
/// more audio than a TOC can declare (120 ms at 48 kHz).
#[test]
fn low_rate_fec_decode_survives_corrupt_input() {
    let packets = frames(include_str!("testdata/lr_c_fec60_frames.json"));
    let mut dec = MlowDecoder::new();
    for p in &packets {
        for cut in 1..p.len() {
            assert!(dec.decode(&p[..cut]).len() <= 5760);
        }
        for i in 0..p.len() {
            let mut bad = p.clone();
            bad[i] ^= 0xFF;
            assert!(dec.decode(&bad).len() <= 5760);
        }
    }
    let mut seed = 0x1234_5678u32;
    for n in 0..2000 {
        let mut body = vec![0x54 | (n as u8 & 0xA2)];
        for _ in 0..(n % 90) + 1 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            body.push((seed >> 24) as u8);
        }
        assert!(dec.decode(&body).len() <= 5760);
    }
}
