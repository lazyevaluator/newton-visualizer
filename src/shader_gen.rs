use crate::expr::{BinOp, Expr, FuncName};
use std::fmt::Write;

/// Generates a complete WGSL vertex + fragment shader for the given parsed `Expr`.
pub fn generate_wgsl(expr: &Expr) -> String {
    let mut f32_body = String::new();
    let f32_var = emit_f32_expr(expr, &mut f32_body, &mut 0);

    let mut df64_body = String::new();
    let df64_var = emit_df64_expr(expr, &mut df64_body, &mut 0);

    format!(
        r#"{WGSL_HEADER}

fn eval_f_df(z: vec2<f32>) -> DualComplex {{
{f32_body}    return {f32_var};
}}

fn eval_f_df_df64(z: ComplexDF) -> DualComplexDF {{
{df64_body}    return {df64_var};
}}

{WGSL_MAIN}
"#
    )
}

fn emit_f32_expr(expr: &Expr, out: &mut String, next_id: &mut usize) -> String {
    let id = *next_id;
    *next_id += 1;
    let var = format!("t_{id}");

    match expr {
        Expr::Const(re, im) => {
            let _ = writeln!(
                out,
                "    let {var} = dc_const(vec2<f32>({:.9}, {:.9}));",
                *re as f32, *im as f32
            );
        }
        Expr::VarZ => {
            let _ = writeln!(out, "    let {var} = dc_var_z(z);");
        }
        Expr::Neg(inner) => {
            let a = emit_f32_expr(inner, out, next_id);
            let _ = writeln!(out, "    let {var} = dc_neg({a});");
        }
        Expr::Binary(op, lhs, rhs) => {
            if *op == BinOp::Pow {
                if let Expr::Const(re, im) = rhs.as_ref() {
                    if im.abs() < 1e-12 && (re.fract().abs() < 1e-12) && re.abs() <= 64.0 {
                        let n = *re as i32;
                        let a = emit_f32_expr(lhs, out, next_id);
                        let _ = writeln!(out, "    let {var} = dc_pow_i({a}, {n});");
                        return var;
                    }
                }
            }
            let a = emit_f32_expr(lhs, out, next_id);
            let b = emit_f32_expr(rhs, out, next_id);
            let fn_name = match op {
                BinOp::Add => "dc_add",
                BinOp::Sub => "dc_sub",
                BinOp::Mul => "dc_mul",
                BinOp::Div => "dc_div",
                BinOp::Pow => "dc_pow",
            };
            let _ = writeln!(out, "    let {var} = {fn_name}({a}, {b});");
        }
        Expr::Func(func, arg) => {
            let a = emit_f32_expr(arg, out, next_id);
            let fn_name = match func {
                FuncName::Sin => "dc_sin",
                FuncName::Cos => "dc_cos",
                FuncName::Tan => "dc_tan",
                FuncName::Sinh => "dc_sinh",
                FuncName::Cosh => "dc_cosh",
                FuncName::Tanh => "dc_tanh",
                FuncName::Exp => "dc_exp",
                FuncName::Ln => "dc_ln",
                FuncName::Sqrt => "dc_sqrt",
            };
            let _ = writeln!(out, "    let {var} = {fn_name}({a});");
        }
    }

    var
}

fn split_f64_to_df(val: f64) -> (f32, f32) {
    let hi = val as f32;
    let lo = (val - f64::from(hi)) as f32;
    (hi, lo)
}

fn emit_df64_expr(expr: &Expr, out: &mut String, next_id: &mut usize) -> String {
    let id = *next_id;
    *next_id += 1;
    let var = format!("d_{id}");

    match expr {
        Expr::Const(re, im) => {
            let (re_hi, re_lo) = split_f64_to_df(*re);
            let (im_hi, im_lo) = split_f64_to_df(*im);
            let _ = writeln!(
                out,
                "    let {var} = dcdf_const(ComplexDF(vec2<f32>({re_hi:.9}, {re_lo:.9}), vec2<f32>({im_hi:.9}, {im_lo:.9})));"
            );
        }
        Expr::VarZ => {
            let _ = writeln!(out, "    let {var} = dcdf_var_z(z);");
        }
        Expr::Neg(inner) => {
            let a = emit_df64_expr(inner, out, next_id);
            let _ = writeln!(out, "    let {var} = dcdf_neg({a});");
        }
        Expr::Binary(op, lhs, rhs) => {
            if *op == BinOp::Pow {
                if let Expr::Const(re, im) = rhs.as_ref() {
                    if im.abs() < 1e-12 && (re.fract().abs() < 1e-12) && re.abs() <= 64.0 {
                        let n = *re as i32;
                        let a = emit_df64_expr(lhs, out, next_id);
                        let _ = writeln!(out, "    let {var} = dcdf_pow_i({a}, {n});");
                        return var;
                    }
                }
            }
            let a = emit_df64_expr(lhs, out, next_id);
            let b = emit_df64_expr(rhs, out, next_id);
            let fn_name = match op {
                BinOp::Add => "dcdf_add",
                BinOp::Sub => "dcdf_sub",
                BinOp::Mul => "dcdf_mul",
                BinOp::Div => "dcdf_div",
                BinOp::Pow => "dcdf_pow",
            };
            let _ = writeln!(out, "    let {var} = {fn_name}({a}, {b});");
        }
        Expr::Func(func, arg) => {
            let a = emit_df64_expr(arg, out, next_id);
            let fn_name = match func {
                FuncName::Sin => "dcdf_sin",
                FuncName::Cos => "dcdf_cos",
                FuncName::Tan => "dcdf_tan",
                FuncName::Sinh => "dcdf_sinh",
                FuncName::Cosh => "dcdf_cosh",
                FuncName::Tanh => "dcdf_tanh",
                FuncName::Exp => "dcdf_exp",
                FuncName::Ln => "dcdf_ln",
                FuncName::Sqrt => "dcdf_sqrt",
            };
            let _ = writeln!(out, "    let {var} = {fn_name}({a});");
        }
    }

    var
}

const WGSL_HEADER: &str = r#"
struct Uniforms {
    // Double-float center: (center_x.hi, center_x.lo, center_y.hi, center_y.lo)
    center: vec4<f32>,
    // Double-float half-height in complex plane: (half_h.hi, half_h.lo, aspect, damping)
    view: vec4<f32>,
    // (max_iter, palette_id, shading_mode, precision_mode)
    params_u: vec4<u32>,
    // (tolerance, width, height, glow)
    params_f: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = positions[idx];
    var out: VertexOutput;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    // uv in [-1, 1] with y pointing up
    out.uv = p;
    return out;
}

// ---------------- Complex f32 ----------------

fn c_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn c_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let denom = dot(b, b);
    return vec2<f32>(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / max(denom, 1e-30);
}

fn c_exp(z: vec2<f32>) -> vec2<f32> {
    let r = exp(clamp(z.x, -80.0, 80.0));
    return vec2<f32>(r * cos(z.y), r * sin(z.y));
}

fn c_ln(z: vec2<f32>) -> vec2<f32> {
    let r = max(length(z), 1e-30);
    return vec2<f32>(log(r), atan2(z.y, z.x));
}

fn c_sqrt(z: vec2<f32>) -> vec2<f32> {
    let r = length(z);
    if (r < 1e-30) {
        return vec2<f32>(0.0, 0.0);
    }
    let re = sqrt(0.5 * (r + z.x));
    var im = sqrt(0.5 * max(r - z.x, 0.0));
    if (z.y < 0.0) {
        im = -im;
    }
    return vec2<f32>(re, im);
}

fn c_sin(z: vec2<f32>) -> vec2<f32> {
    let y = clamp(z.y, -80.0, 80.0);
    return vec2<f32>(sin(z.x) * cosh(y), cos(z.x) * sinh(y));
}

fn c_cos(z: vec2<f32>) -> vec2<f32> {
    let y = clamp(z.y, -80.0, 80.0);
    return vec2<f32>(cos(z.x) * cosh(y), -sin(z.x) * sinh(y));
}

fn c_tan(z: vec2<f32>) -> vec2<f32> {
    return c_div(c_sin(z), c_cos(z));
}

fn c_sinh(z: vec2<f32>) -> vec2<f32> {
    let x = clamp(z.x, -80.0, 80.0);
    return vec2<f32>(sinh(x) * cos(z.y), cosh(x) * sin(z.y));
}

fn c_cosh(z: vec2<f32>) -> vec2<f32> {
    let x = clamp(z.x, -80.0, 80.0);
    return vec2<f32>(cosh(x) * cos(z.y), sinh(x) * sin(z.y));
}

fn c_tanh(z: vec2<f32>) -> vec2<f32> {
    return c_div(c_sinh(z), c_cosh(z));
}

// ---------------- DualComplex f32 (Forward-Mode AD) ----------------

struct DualComplex {
    v: vec2<f32>,
    d: vec2<f32>,
};

fn dc_const(c: vec2<f32>) -> DualComplex {
    return DualComplex(c, vec2<f32>(0.0, 0.0));
}

fn dc_var_z(z: vec2<f32>) -> DualComplex {
    return DualComplex(z, vec2<f32>(1.0, 0.0));
}

fn dc_neg(a: DualComplex) -> DualComplex {
    return DualComplex(-a.v, -a.d);
}

fn dc_add(a: DualComplex, b: DualComplex) -> DualComplex {
    return DualComplex(a.v + b.v, a.d + b.d);
}

fn dc_sub(a: DualComplex, b: DualComplex) -> DualComplex {
    return DualComplex(a.v - b.v, a.d - b.d);
}

fn dc_mul(a: DualComplex, b: DualComplex) -> DualComplex {
    return DualComplex(c_mul(a.v, b.v), c_mul(a.d, b.v) + c_mul(a.v, b.d));
}

fn dc_div(a: DualComplex, b: DualComplex) -> DualComplex {
    let v = c_div(a.v, b.v);
    let num = c_mul(a.d, b.v) - c_mul(a.v, b.d);
    let den = c_mul(b.v, b.v);
    return DualComplex(v, c_div(num, den));
}

fn dc_pow_i(a: DualComplex, n_in: i32) -> DualComplex {
    if (n_in == 0) {
        return dc_const(vec2<f32>(1.0, 0.0));
    }
    var neg = false;
    var n = n_in;
    if (n < 0) {
        neg = true;
        n = -n;
    }
    var res = dc_const(vec2<f32>(1.0, 0.0));
    var base = a;
    var k = n;
    loop {
        if (k <= 0) {
            break;
        }
        if ((k & 1) == 1) {
            res = dc_mul(res, base);
        }
        k = k >> 1u;
        if (k > 0) {
            base = dc_mul(base, base);
        }
    }
    if (neg) {
        return dc_div(dc_const(vec2<f32>(1.0, 0.0)), res);
    }
    return res;
}

fn dc_exp(a: DualComplex) -> DualComplex {
    let ev = c_exp(a.v);
    return DualComplex(ev, c_mul(ev, a.d));
}

fn dc_ln(a: DualComplex) -> DualComplex {
    return DualComplex(c_ln(a.v), c_div(a.d, a.v));
}

fn dc_pow(a: DualComplex, b: DualComplex) -> DualComplex {
    return dc_exp(dc_mul(b, dc_ln(a)));
}

fn dc_sqrt(a: DualComplex) -> DualComplex {
    let sv = c_sqrt(a.v);
    return DualComplex(sv, c_div(a.d, 2.0 * sv));
}

fn dc_sin(a: DualComplex) -> DualComplex {
    return DualComplex(c_sin(a.v), c_mul(c_cos(a.v), a.d));
}

fn dc_cos(a: DualComplex) -> DualComplex {
    return DualComplex(c_cos(a.v), -c_mul(c_sin(a.v), a.d));
}

fn dc_tan(a: DualComplex) -> DualComplex {
    let tv = c_tan(a.v);
    let sec2 = vec2<f32>(1.0, 0.0) + c_mul(tv, tv);
    return DualComplex(tv, c_mul(sec2, a.d));
}

fn dc_sinh(a: DualComplex) -> DualComplex {
    return DualComplex(c_sinh(a.v), c_mul(c_cosh(a.v), a.d));
}

fn dc_cosh(a: DualComplex) -> DualComplex {
    return DualComplex(c_cosh(a.v), c_mul(c_sinh(a.v), a.d));
}

fn dc_tanh(a: DualComplex) -> DualComplex {
    let tv = c_tanh(a.v);
    let sech2 = vec2<f32>(1.0, 0.0) - c_mul(tv, tv);
    return DualComplex(tv, c_mul(sech2, a.d));
}

// ---------------- Double-Float (df64) Arithmetic ----------------

fn df_from_f32(a: f32) -> vec2<f32> {
    return vec2<f32>(a, 0.0);
}

fn df_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let e = b - (s - a);
    return vec2<f32>(s, e);
}

fn df_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn df_split(a: f32) -> vec2<f32> {
    let t = 4097.0 * a;
    let hi = t - (t - a);
    let lo = a - hi;
    return vec2<f32>(hi, lo);
}

fn df_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let sa = df_split(a);
    let sb = df_split(b);
    let err = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, err);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = df_two_sum(a.x, b.x);
    let t = a.y + b.y;
    return df_quick_two_sum(s.x, s.y + t);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, -b);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = df_two_prod(a.x, b.x);
    let e = a.x * b.y + a.y * b.x;
    return df_quick_two_sum(p.x, p.y + e);
}

fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = a.x / b.x;
    let r = df_sub(a, df_mul(df_from_f32(q1), b));
    let q2 = r.x / b.x;
    return df_quick_two_sum(q1, q2);
}

struct ComplexDF {
    re: vec2<f32>,
    im: vec2<f32>,
};

fn cdf_add(a: ComplexDF, b: ComplexDF) -> ComplexDF {
    return ComplexDF(df_add(a.re, b.re), df_add(a.im, b.im));
}

fn cdf_sub(a: ComplexDF, b: ComplexDF) -> ComplexDF {
    return ComplexDF(df_sub(a.re, b.re), df_sub(a.im, b.im));
}

fn cdf_neg(a: ComplexDF) -> ComplexDF {
    return ComplexDF(-a.re, -a.im);
}

fn cdf_mul(a: ComplexDF, b: ComplexDF) -> ComplexDF {
    let re = df_sub(df_mul(a.re, b.re), df_mul(a.im, b.im));
    let im = df_add(df_mul(a.re, b.im), df_mul(a.im, b.re));
    return ComplexDF(re, im);
}

fn cdf_div(a: ComplexDF, b: ComplexDF) -> ComplexDF {
    let denom = df_add(df_mul(b.re, b.re), df_mul(b.im, b.im));
    let safe_denom = select(denom, vec2<f32>(1e-30, 0.0), denom.x < 1e-30);
    let num_re = df_add(df_mul(a.re, b.re), df_mul(a.im, b.im));
    let num_im = df_sub(df_mul(a.im, b.re), df_mul(a.re, b.im));
    return ComplexDF(df_div(num_re, safe_denom), df_div(num_im, safe_denom));
}

fn cdf_to_f32(a: ComplexDF) -> vec2<f32> {
    return vec2<f32>(a.re.x, a.im.x);
}

fn cdf_from_f32(z: vec2<f32>) -> ComplexDF {
    return ComplexDF(df_from_f32(z.x), df_from_f32(z.y));
}

struct DualComplexDF {
    v: ComplexDF,
    d: ComplexDF,
};

fn dcdf_const(c: ComplexDF) -> DualComplexDF {
    return DualComplexDF(c, ComplexDF(vec2<f32>(0.0), vec2<f32>(0.0)));
}

fn dcdf_var_z(z: ComplexDF) -> DualComplexDF {
    return DualComplexDF(z, ComplexDF(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 0.0)));
}

fn dcdf_neg(a: DualComplexDF) -> DualComplexDF {
    return DualComplexDF(cdf_neg(a.v), cdf_neg(a.d));
}

fn dcdf_add(a: DualComplexDF, b: DualComplexDF) -> DualComplexDF {
    return DualComplexDF(cdf_add(a.v, b.v), cdf_add(a.d, b.d));
}

fn dcdf_sub(a: DualComplexDF, b: DualComplexDF) -> DualComplexDF {
    return DualComplexDF(cdf_sub(a.v, b.v), cdf_sub(a.d, b.d));
}

fn dcdf_mul(a: DualComplexDF, b: DualComplexDF) -> DualComplexDF {
    return DualComplexDF(
        cdf_mul(a.v, b.v),
        cdf_add(cdf_mul(a.d, b.v), cdf_mul(a.v, b.d))
    );
}

fn dcdf_div(a: DualComplexDF, b: DualComplexDF) -> DualComplexDF {
    let v = cdf_div(a.v, b.v);
    let num = cdf_sub(cdf_mul(a.d, b.v), cdf_mul(a.v, b.d));
    let den = cdf_mul(b.v, b.v);
    return DualComplexDF(v, cdf_div(num, den));
}

fn dcdf_pow_i(a: DualComplexDF, n_in: i32) -> DualComplexDF {
    let one = dcdf_const(ComplexDF(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 0.0)));
    if (n_in == 0) {
        return one;
    }
    var neg = false;
    var n = n_in;
    if (n < 0) {
        neg = true;
        n = -n;
    }
    var res = one;
    var base = a;
    var k = n;
    loop {
        if (k <= 0) {
            break;
        }
        if ((k & 1) == 1) {
            res = dcdf_mul(res, base);
        }
        k = k >> 1u;
        if (k > 0) {
            base = dcdf_mul(base, base);
        }
    }
    if (neg) {
        return dcdf_div(one, res);
    }
    return res;
}

fn dcdf_to_f32(a: DualComplexDF) -> DualComplex {
    return DualComplex(cdf_to_f32(a.v), cdf_to_f32(a.d));
}

fn dc_to_df(a: DualComplex) -> DualComplexDF {
    return DualComplexDF(cdf_from_f32(a.v), cdf_from_f32(a.d));
}

fn dcdf_exp(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_exp(dcdf_to_f32(a))); }
fn dcdf_ln(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_ln(dcdf_to_f32(a))); }
fn dcdf_pow(a: DualComplexDF, b: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_pow(dcdf_to_f32(a), dcdf_to_f32(b))); }
fn dcdf_sqrt(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_sqrt(dcdf_to_f32(a))); }
fn dcdf_sin(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_sin(dcdf_to_f32(a))); }
fn dcdf_cos(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_cos(dcdf_to_f32(a))); }
fn dcdf_tan(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_tan(dcdf_to_f32(a))); }
fn dcdf_sinh(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_sinh(dcdf_to_f32(a))); }
fn dcdf_cosh(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_cosh(dcdf_to_f32(a))); }
fn dcdf_tanh(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_tanh(dcdf_to_f32(a))); }
"#;

const WGSL_MAIN: &str = r#"
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> vec3<f32> {
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3<f32>(h) + k) * 6.0 - 3.0);
    return v * mix(vec3<f32>(1.0), clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

fn cosine_palette(t: f32, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    return a + b * cos(6.2831853 * (c * t + d));
}

fn palette_color(
    root_t: f32,
    iter_norm: f32,
    conv_order: f32,
    palette_id: u32,
    shading_mode: u32,
    glow: f32,
) -> vec3<f32> {
    var base = vec3<f32>(0.0);
    if (palette_id == 0u) {
        // Classic Root-Hue HSV
        base = hsv_to_rgb(root_t, 0.85, 1.0);
    } else if (palette_id == 1u) {
        // Ocean / Teal-Gold
        base = cosine_palette(
            root_t,
            vec3<f32>(0.45, 0.58, 0.70),
            vec3<f32>(0.42, 0.38, 0.30),
            vec3<f32>(1.0, 1.0, 1.0),
            vec3<f32>(0.15, 0.35, 0.55)
        );
    } else if (palette_id == 2u) {
        // Cyberpunk / Neon
        base = cosine_palette(
            root_t,
            vec3<f32>(0.52, 0.44, 0.62),
            vec3<f32>(0.50, 0.48, 0.42),
            vec3<f32>(1.0, 1.0, 1.0),
            vec3<f32>(0.80, 0.10, 0.45)
        );
    } else if (palette_id == 3u) {
        // Solar / Fire
        base = cosine_palette(
            root_t,
            vec3<f32>(0.62, 0.40, 0.25),
            vec3<f32>(0.42, 0.40, 0.28),
            vec3<f32>(1.0, 1.0, 1.0),
            vec3<f32>(0.00, 0.12, 0.32)
        );
    } else if (palette_id == 4u) {
        // Pastel
        base = hsv_to_rgb(root_t, 0.48, 1.0);
    } else {
        // Monochrome / Ink
        let shade = 0.30 + 0.70 * root_t;
        base = vec3<f32>(shade, shade, shade);
    }

    var color = base;
    if (shading_mode == 0u) {
        // Smooth exponential shading + luminous filament glow
        let brightness = exp(-1.55 * iter_norm);
        let filament = pow(clamp(iter_norm * 2.2, 0.0, 1.0), 1.4) * exp(-2.2 * iter_norm);
        color = base * (0.20 + 0.85 * brightness) + (base * 0.85 + vec3<f32>(0.25)) * filament * glow * 1.4;
    } else if (shading_mode == 1u) {
        // Discrete bands with subtle edge glow
        let brightness = 1.0 - 0.78 * iter_norm;
        color = base * clamp(brightness, 0.15, 1.0) + base * glow * 0.22 * (1.0 - iter_norm);
    } else if (shading_mode == 2u) {
        // Basin glow (electric halo along boundaries)
        let halo = clamp(pow(iter_norm, 0.58) * 1.45, 0.0, 1.0);
        let tinted_white = mix(base, vec3<f32>(1.0, 0.99, 0.96), 0.55);
        color = mix(base * 0.88, tinted_white * (1.0 + 0.65 * glow), halo * (0.65 + 0.35 * clamp(glow, 0.0, 1.0)));
    } else {
        // Convergence order: linear (p ~ 1, warm orange-red) vs quadratic (p ~ 2, cyan-blue)
        let t_quad = clamp(conv_order - 1.0, 0.0, 1.0);
        let linear_col = vec3<f32>(1.0, 0.32, 0.15);
        let quad_col = vec3<f32>(0.15, 0.78, 1.0);
        let order_col = mix(linear_col, quad_col, t_quad);
        let brightness = exp(-1.25 * iter_norm);
        color = mix(order_col, base, 0.22) * (0.28 + 0.72 * brightness);
    }

    // Soft radiant boost + gentle highlight compression so glow doesn't clip harshly
    let boosted = color * (1.0 + 0.32 * glow);
    return boosted / (vec3<f32>(1.0) + 0.22 * boosted);
}

fn is_bad_f32(x: f32) -> bool {
    return !(x > -1e30 && x < 1e30);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let max_iter = u.params_u.x;
    let palette_id = u.params_u.y;
    let shading_mode = u.params_u.z;
    let use_df64 = u.params_u.w == 1u;

    let aspect = u.view.z;
    let damping = u.view.w;
    let tol = u.params_f.x;
    let tol2 = tol * tol;

    var converged = false;
    var smooth_iter = 0.0;
    var conv_order = 2.0;
    var final_z = vec2<f32>(0.0, 0.0);

    if (!use_df64) {
        let half_h = u.view.x;
        let offset = vec2<f32>(in.uv.x * aspect * half_h, in.uv.y * half_h);
        var z = vec2<f32>(u.center.x, u.center.z) + offset;
        var prev_step2 = 1e12;

        for (var i: u32 = 0u; i < max_iter; i = i + 1u) {
            let res = eval_f_df(z);
            if (is_bad_f32(res.v.x) || is_bad_f32(res.v.y) || is_bad_f32(res.d.x) || is_bad_f32(res.d.y)) {
                break;
            }
            let df2 = dot(res.d, res.d);
            if (df2 < 1e-26) {
                break;
            }
            let step = c_div(res.v, res.d);
            let step2 = dot(step, step);
            let f2 = dot(res.v, res.v);

            if (step2 < tol2 && f2 < max(tol2 * 100.0, 1e-10)) {
                var frac = 0.0;
                if (shading_mode != 1u && prev_step2 > step2 && step2 > 0.0) {
                    let log_tol = log(tol2);
                    let log_prev = log(prev_step2);
                    let log_curr = log(step2);
                    let denom = log_curr - log_prev;
                    if (abs(denom) > 1e-6) {
                        frac = clamp((log_tol - log_prev) / denom, 0.0, 1.0);
                    }
                }
                smooth_iter = f32(i) + frac;
                if (prev_step2 < 0.25 && step2 > 1e-30) {
                    conv_order = clamp(log(step2) / log(prev_step2), 1.0, 2.0);
                } else {
                    conv_order = 2.0;
                }
                final_z = z - damping * step;
                converged = true;
                break;
            }

            z = z - damping * step;
            prev_step2 = step2;
        }
    } else {
        let half_h_df = vec2<f32>(u.view.x, u.view.y);
        let half_w_df = df_mul(half_h_df, df_from_f32(aspect));
        let ox = df_mul(half_w_df, df_from_f32(in.uv.x));
        let oy = df_mul(half_h_df, df_from_f32(in.uv.y));
        var z = ComplexDF(
            df_add(vec2<f32>(u.center.x, u.center.y), ox),
            df_add(vec2<f32>(u.center.z, u.center.w), oy)
        );
        var prev_step2 = 1e12;

        for (var i: u32 = 0u; i < max_iter; i = i + 1u) {
            let res = eval_f_df_df64(z);
            let vx = res.v.re.x;
            let vy = res.v.im.x;
            let dx = res.d.re.x;
            let dy = res.d.im.x;
            if (is_bad_f32(vx) || is_bad_f32(vy) || is_bad_f32(dx) || is_bad_f32(dy)) {
                break;
            }
            let df2 = dx * dx + dy * dy;
            if (df2 < 1e-26) {
                break;
            }
            let step = cdf_div(res.v, res.d);
            let sx = step.re.x;
            let sy = step.im.x;
            let step2 = sx * sx + sy * sy;
            let f2 = vx * vx + vy * vy;

            if (step2 < tol2 && f2 < max(tol2 * 100.0, 1e-10)) {
                var frac = 0.0;
                if (shading_mode != 1u && prev_step2 > step2 && step2 > 0.0) {
                    let log_tol = log(tol2);
                    let log_prev = log(prev_step2);
                    let log_curr = log(step2);
                    let denom = log_curr - log_prev;
                    if (abs(denom) > 1e-6) {
                        frac = clamp((log_tol - log_prev) / denom, 0.0, 1.0);
                    }
                }
                smooth_iter = f32(i) + frac;
                if (prev_step2 < 0.25 && step2 > 1e-30) {
                    conv_order = clamp(log(step2) / log(prev_step2), 1.0, 2.0);
                } else {
                    conv_order = 2.0;
                }
                let damped = ComplexDF(
                    df_mul(step.re, df_from_f32(damping)),
                    df_mul(step.im, df_from_f32(damping))
                );
                let z_end = cdf_sub(z, damped);
                final_z = cdf_to_f32(z_end);
                converged = true;
                break;
            }

            let damped = ComplexDF(
                df_mul(step.re, df_from_f32(damping)),
                df_mul(step.im, df_from_f32(damping))
            );
            z = cdf_sub(z, damped);
            prev_step2 = step2;
        }
    }

    if (!converged) {
        return vec4<f32>(0.04, 0.04, 0.06, 1.0);
    }

    let angle = atan2(final_z.y, final_z.x);
    let mag = length(final_z);
    let root_t = fract(angle / 6.2831853 + 0.13 * log(1.0 + mag));
    let iter_norm = clamp(smooth_iter / max(f32(max_iter), 1.0), 0.0, 1.0);
    let glow = u.params_f.w;
    let rgb = palette_color(root_t, iter_norm, conv_order, palette_id, shading_mode, glow);
    return vec4<f32>(rgb, 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::parse_expr;

    #[test]
    fn generates_wgsl_for_mixed_functions_with_glow() {
        let expr = parse_expr("sin(exp(z)) + z^3 - 1").unwrap();
        let wgsl = generate_wgsl(&expr);
        assert!(wgsl.contains("fn eval_f_df(z: vec2<f32>) -> DualComplex"));
        assert!(wgsl.contains("fn eval_f_df_df64(z: ComplexDF) -> DualComplexDF"));
        assert!(wgsl.contains("dc_sin("));
        assert!(wgsl.contains("dc_exp("));
        assert!(wgsl.contains("dc_pow_i("));
        assert!(wgsl.contains("let glow = u.params_f.w;"));
        assert!(wgsl.contains("conv_order"));
    }
}
