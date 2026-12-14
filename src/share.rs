/// Serializable view & styling state encoded into URL fragments (`#f=...&cx=...`).
#[derive(Debug, Clone, PartialEq)]
pub struct ShareState {
    pub f: String,
    pub cx: f64,
    pub cy: f64,
    pub hh: f64,
    pub p: u32,
    pub g: f32,
    pub h: f32,
    pub v: f32,
    pub d: f32,
    pub o: f32,
    pub bs: f32,
    pub bg: f32,
    pub bl: f32,
    pub co: f32,
    pub mi: u32,
    pub te: f32,
    pub dr: f32,
    pub di: f32,
    pub cr: f32,
    pub ci: f32,
    pub dc: bool,
}

impl Default for ShareState {
    fn default() -> Self {
        Self {
            f: "z^3 - 1".to_owned(),
            cx: 0.0,
            cy: 0.0,
            hh: 2.0,
            p: 0,
            g: 0.85,
            h: 0.0,
            v: 1.0,
            d: 1.0,
            o: 0.0,
            bs: 0.0,
            bg: 0.0,
            bl: 0.45,
            co: 0.0,
            mi: 64,
            te: -5.0,
            dr: 1.0,
            di: 0.0,
            cr: 1.0,
            ci: 0.0,
            dc: false,
        }
    }
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok()?;
            let val = u8::from_str_radix(hex, 16).ok()?;
            out.push(val);
            i += 3;
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

pub fn encode_hash(s: &ShareState) -> String {
    format!(
        "f={}&cx={:.16e}&cy={:.16e}&hh={:.16e}&p={}&g={:.3}&h={:.1}&v={:.3}&d={:.3}&o={:.3}&bs={:.3}&bg={:.3}&bl={:.3}&co={:.3}&mi={}&te={:.2}&dr={:.3}&di={:.3}&cr={:.3}&ci={:.3}&dc={}",
        percent_encode(&s.f),
        s.cx,
        s.cy,
        s.hh,
        s.p,
        s.g,
        s.h,
        s.v,
        s.d,
        s.o,
        s.bs,
        s.bg,
        s.bl,
        s.co,
        s.mi,
        s.te,
        s.dr,
        s.di,
        s.cr,
        s.ci,
        u8::from(s.dc),
    )
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn decode_hash(raw: &str) -> Option<ShareState> {
    let trimmed = raw.trim().strip_prefix('#').unwrap_or(raw.trim());
    if trimmed.is_empty() {
        return None;
    }

    let mut state = ShareState::default();
    let mut has_any = false;

    for pair in trimmed.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        match k {
            "f" => {
                if let Some(decoded) = percent_decode(v) {
                    if !decoded.trim().is_empty() {
                        state.f = decoded;
                        has_any = true;
                    }
                }
            }
            "cx" => {
                if let Ok(x) = v.parse::<f64>() {
                    if x.is_finite() {
                        state.cx = x;
                        has_any = true;
                    }
                }
            }
            "cy" => {
                if let Ok(x) = v.parse::<f64>() {
                    if x.is_finite() {
                        state.cy = x;
                        has_any = true;
                    }
                }
            }
            "hh" => {
                if let Ok(x) = v.parse::<f64>() {
                    if x.is_finite() && x > 0.0 {
                        state.hh = x;
                        has_any = true;
                    }
                }
            }
            "p" => {
                if let Ok(x) = v.parse::<u32>() {
                    state.p = x;
                    has_any = true;
                }
            }
            "g" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.g = x.clamp(0.0, 2.0);
                }
            }
            "h" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.h = x.clamp(-180.0, 180.0);
                }
            }
            "v" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.v = x.clamp(0.0, 2.0);
                }
            }
            "d" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.d = x.clamp(0.1, 25.0);
                }
            }
            "o" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.o = x.clamp(0.0, 1.0);
                }
            }
            "bs" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.bs = x.clamp(0.0, 1.0);
                }
            }
            "bg" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.bg = x.clamp(0.0, 1.0);
                }
            }
            "bl" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.bl = x.clamp(0.0, 2.0);
                }
            }
            "co" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.co = x.clamp(0.0, 1.0);
                }
            }
            "mi" => {
                if let Ok(x) = v.parse::<u32>() {
                    state.mi = x.clamp(8, 512);
                }
            }
            "te" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.te = x.clamp(-8.0, -2.0);
                }
            }
            "dr" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.dr = x.clamp(0.1, 2.0);
                }
            }
            "di" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.di = x.clamp(-1.5, 1.5);
                }
            }
            "cr" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.cr = x.clamp(-2.0, 2.0);
                }
            }
            "ci" => {
                if let Ok(x) = v.parse::<f32>() {
                    state.ci = x.clamp(-2.0, 2.0);
                }
            }
            "dc" => {
                state.dc = v == "1" || v.eq_ignore_ascii_case("true");
            }
            _ => {}
        }
    }

    has_any.then_some(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_complex_function_and_camera_state() {
        let orig = ShareState {
            f: "sin(exp(z)) + 2*z^3 - c".to_owned(),
            cx: -0.456789123456,
            cy: 1.234567890123,
            hh: 1.25e-10,
            p: 3,
            g: 1.2,
            h: -42.0,
            v: 1.4,
            d: 2.5,
            o: 0.35,
            bs: 0.4,
            bg: 0.6,
            bl: 0.8,
            co: 0.25,
            mi: 128,
            te: -6.5,
            dr: 0.9,
            di: 0.15,
            cr: -0.5,
            ci: 0.75,
            dc: true,
        };
        let hash = encode_hash(&orig);
        let decoded = decode_hash(&format!("#{hash}")).unwrap();
        assert_eq!(decoded.f, orig.f);
        assert!((decoded.cx - orig.cx).abs() < 1e-14);
        assert!((decoded.cy - orig.cy).abs() < 1e-14);
        assert!((decoded.hh - orig.hh).abs() < 1e-24);
        assert_eq!(decoded.p, orig.p);
        assert_eq!(decoded.mi, orig.mi);
        assert!(decoded.dc);
    }

    #[test]
    fn decodes_partial_hash_with_defaults() {
        let state = decode_hash("#f=z%5E5%20-%201&p=2").unwrap();
        assert_eq!(state.f, "z^5 - 1");
        assert_eq!(state.p, 2);
        assert_eq!(state.mi, 64);
        assert!(!state.dc);
    }
}
