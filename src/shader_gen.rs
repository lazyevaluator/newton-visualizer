use crate::expr::{BinOp, Expr, FuncName};
use std::fmt::Write;

/// Generates a complete WGSL vertex + fragment shader for the given parsed `Expr`.
pub fn generate_wgsl(expr: &Expr) -> String {
    let mut f32_body = String::new();
    let f32_var = emit_f32_expr(expr, &mut f32_body, &mut 0);

    let mut df64_body = String::new();
    let df64_var = emit_df64_expr(expr, &mut df64_body, &mut 0);

    let mut qf96_body = String::new();
    let qf96_var = emit_qf96_expr(expr, &mut qf96_body, &mut 0);

    format!(
        r#"{WGSL_HEADER}

fn eval_f_df(z: vec2<f32>) -> DualComplex {{
{f32_body}    return {f32_var};
}}

fn eval_f_df_df64(z: ComplexDF) -> DualComplexDF {{
{df64_body}    return {df64_var};
}}

fn eval_f_df_qf96(z: ComplexQF) -> DualComplexQF {{
{qf96_body}    return {qf96_var};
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
        Expr::VarC => {
            let _ = writeln!(out, "    let {var} = dc_const(vec2<f32>(u.extra_c.x, u.extra_c.y));");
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
                        match n {
                            0 => {
                                let _ = writeln!(out, "    let {var} = dc_const(vec2<f32>(1.0, 0.0));");
                            }
                            1 => return a,
                            2 => {
                                let _ = writeln!(out, "    let {var} = dc_mul({a}, {a});");
                            }
                            3 => {
                                let sq = format!("{var}_sq");
                                let _ = writeln!(out, "    let {sq} = dc_mul({a}, {a});");
                                let _ = writeln!(out, "    let {var} = dc_mul({a}, {sq});");
                            }
                            4 => {
                                let sq = format!("{var}_sq");
                                let _ = writeln!(out, "    let {sq} = dc_mul({a}, {a});");
                                let _ = writeln!(out, "    let {var} = dc_mul({sq}, {sq});");
                            }
                            _ => {
                                let _ = writeln!(out, "    let {var} = dc_pow_i({a}, {n});");
                            }
                        }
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
                FuncName::Asin => "dc_asin",
                FuncName::Acos => "dc_acos",
                FuncName::Atan => "dc_atan",
                FuncName::Sinh => "dc_sinh",
                FuncName::Cosh => "dc_cosh",
                FuncName::Tanh => "dc_tanh",
                FuncName::Asinh => "dc_asinh",
                FuncName::Acosh => "dc_acosh",
                FuncName::Atanh => "dc_atanh",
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
        Expr::VarC => {
            let _ = writeln!(
                out,
                "    let {var} = dcdf_const(cdf_from_f32(vec2<f32>(u.extra_c.x, u.extra_c.y)));"
            );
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
                        match n {
                            0 => {
                                let _ = writeln!(out, "    let {var} = dcdf_const(ComplexDF(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 0.0)));");
                            }
                            1 => return a,
                            2 => {
                                let _ = writeln!(out, "    let {var} = dcdf_mul({a}, {a});");
                            }
                            3 => {
                                let sq = format!("{var}_sq");
                                let _ = writeln!(out, "    let {sq} = dcdf_mul({a}, {a});");
                                let _ = writeln!(out, "    let {var} = dcdf_mul({a}, {sq});");
                            }
                            4 => {
                                let sq = format!("{var}_sq");
                                let _ = writeln!(out, "    let {sq} = dcdf_mul({a}, {a});");
                                let _ = writeln!(out, "    let {var} = dcdf_mul({sq}, {sq});");
                            }
                            _ => {
                                let _ = writeln!(out, "    let {var} = dcdf_pow_i({a}, {n});");
                            }
                        }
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
                FuncName::Asin => "dcdf_asin",
                FuncName::Acos => "dcdf_acos",
                FuncName::Atan => "dcdf_atan",
                FuncName::Sinh => "dcdf_sinh",
                FuncName::Cosh => "dcdf_cosh",
                FuncName::Tanh => "dcdf_tanh",
                FuncName::Asinh => "dcdf_asinh",
                FuncName::Acosh => "dcdf_acosh",
                FuncName::Atanh => "dcdf_atanh",
                FuncName::Exp => "dcdf_exp",
                FuncName::Ln => "dcdf_ln",
                FuncName::Sqrt => "dcdf_sqrt",
            };
            let _ = writeln!(out, "    let {var} = {fn_name}({a});");
        }
    }

    var
}

fn split_f64_to_qf(val: f64) -> (f32, f32, f32) {
    let l0 = val as f32;
    let r1 = val - f64::from(l0);
    let l1 = r1 as f32;
    let l2 = (r1 - f64::from(l1)) as f32;
    (l0, l1, l2)
}

fn emit_qf96_expr(expr: &Expr, out: &mut String, next_id: &mut usize) -> String {
    let id = *next_id;
    *next_id += 1;
    let var = format!("q_{id}");

    match expr {
        Expr::Const(re, im) => {
            let (r0, r1, r2) = split_f64_to_qf(*re);
            let (i0, i1, i2) = split_f64_to_qf(*im);
            let _ = writeln!(
                out,
                "    let {var} = dcqf_const(ComplexQF(vec3<f32>({r0:.9}, {r1:.9}, {r2:.9}), vec3<f32>({i0:.9}, {i1:.9}, {i2:.9})));"
            );
        }
        Expr::VarZ => {
            let _ = writeln!(out, "    let {var} = dcqf_var_z(z);");
        }
        Expr::VarC => {
            let _ = writeln!(
                out,
                "    let {var} = dcqf_const(cqf_from_f32(vec2<f32>(u.extra_c.x, u.extra_c.y)));"
            );
        }
        Expr::Neg(inner) => {
            let a = emit_qf96_expr(inner, out, next_id);
            let _ = writeln!(out, "    let {var} = dcqf_neg({a});");
        }
        Expr::Binary(op, lhs, rhs) => {
            if *op == BinOp::Pow {
                if let Expr::Const(re, im) = rhs.as_ref() {
                    if im.abs() < 1e-12 && (re.fract().abs() < 1e-12) && re.abs() <= 64.0 {
                        let n = *re as i32;
                        let a = emit_qf96_expr(lhs, out, next_id);
                        match n {
                            0 => {
                                let _ = writeln!(out, "    let {var} = dcqf_const(ComplexQF(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0)));");
                            }
                            1 => return a,
                            2 => {
                                let _ = writeln!(out, "    let {var} = dcqf_mul({a}, {a});");
                            }
                            3 => {
                                let sq = format!("{var}_sq");
                                let _ = writeln!(out, "    let {sq} = dcqf_mul({a}, {a});");
                                let _ = writeln!(out, "    let {var} = dcqf_mul({a}, {sq});");
                            }
                            4 => {
                                let sq = format!("{var}_sq");
                                let _ = writeln!(out, "    let {sq} = dcqf_mul({a}, {a});");
                                let _ = writeln!(out, "    let {var} = dcqf_mul({sq}, {sq});");
                            }
                            _ => {
                                let _ = writeln!(out, "    let {var} = dcqf_pow_i({a}, {n});");
                            }
                        }
                        return var;
                    }
                }
            }
            let a = emit_qf96_expr(lhs, out, next_id);
            let b = emit_qf96_expr(rhs, out, next_id);
            let fn_name = match op {
                BinOp::Add => "dcqf_add",
                BinOp::Sub => "dcqf_sub",
                BinOp::Mul => "dcqf_mul",
                BinOp::Div => "dcqf_div",
                BinOp::Pow => "dcqf_pow",
            };
            let _ = writeln!(out, "    let {var} = {fn_name}({a}, {b});");
        }
        Expr::Func(func, arg) => {
            let a = emit_qf96_expr(arg, out, next_id);
            let fn_name = match func {
                FuncName::Sin => "dcqf_sin",
                FuncName::Cos => "dcqf_cos",
                FuncName::Tan => "dcqf_tan",
                FuncName::Asin => "dcqf_asin",
                FuncName::Acos => "dcqf_acos",
                FuncName::Atan => "dcqf_atan",
                FuncName::Sinh => "dcqf_sinh",
                FuncName::Cosh => "dcqf_cosh",
                FuncName::Tanh => "dcqf_tanh",
                FuncName::Asinh => "dcqf_asinh",
                FuncName::Acosh => "dcqf_acosh",
                FuncName::Atanh => "dcqf_atanh",
                FuncName::Exp => "dcqf_exp",
                FuncName::Ln => "dcqf_ln",
                FuncName::Sqrt => "dcqf_sqrt",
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
    // (c_re, c_im, damp_im, _pad)
    extra_c: vec4<f32>,
    // 3rd limbs for qf96: (center_x.l2, center_y.l2, half_h.l2, _pad)
    qf_lo: vec4<f32>,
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
    if (z.x > 85.0) {
        return vec2<f32>(1e35, 1e35);
    }
    if (z.x < -85.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let r = exp(z.x);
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
    if (abs(z.y) > 85.0) {
        return vec2<f32>(1e35, 1e35);
    }
    return vec2<f32>(sin(z.x) * cosh(z.y), cos(z.x) * sinh(z.y));
}

fn c_cos(z: vec2<f32>) -> vec2<f32> {
    if (abs(z.y) > 85.0) {
        return vec2<f32>(1e35, 1e35);
    }
    return vec2<f32>(cos(z.x) * cosh(z.y), -sin(z.x) * sinh(z.y));
}

fn c_tan(z: vec2<f32>) -> vec2<f32> {
    return c_div(c_sin(z), c_cos(z));
}

fn c_sinh(z: vec2<f32>) -> vec2<f32> {
    if (abs(z.x) > 85.0) {
        return vec2<f32>(1e35, 1e35);
    }
    return vec2<f32>(sinh(z.x) * cos(z.y), cosh(z.x) * sin(z.y));
}

fn c_cosh(z: vec2<f32>) -> vec2<f32> {
    if (abs(z.x) > 85.0) {
        return vec2<f32>(1e35, 1e35);
    }
    return vec2<f32>(cosh(z.x) * cos(z.y), sinh(z.x) * sin(z.y));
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
    let d = c_div(a.d - c_mul(v, b.d), b.v);
    return DualComplex(v, d);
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

fn dc_asinh(a: DualComplex) -> DualComplex {
    let z2 = c_mul(a.v, a.v);
    let root = c_sqrt(vec2<f32>(1.0, 0.0) + z2);
    let val = c_ln(a.v + root);
    return DualComplex(val, c_div(a.d, root));
}

fn dc_acosh(a: DualComplex) -> DualComplex {
    let r1 = c_sqrt(a.v - vec2<f32>(1.0, 0.0));
    let r2 = c_sqrt(a.v + vec2<f32>(1.0, 0.0));
    let root = c_mul(r1, r2);
    let val = c_ln(a.v + root);
    return DualComplex(val, c_div(a.d, root));
}

fn dc_atanh(a: DualComplex) -> DualComplex {
    let one = vec2<f32>(1.0, 0.0);
    let val = 0.5 * c_ln(c_div(one + a.v, one - a.v));
    return DualComplex(val, c_div(a.d, one - c_mul(a.v, a.v)));
}

fn dc_asin(a: DualComplex) -> DualComplex {
    let iz = vec2<f32>(-a.v.y, a.v.x);
    let asinh_iz = c_ln(iz + c_sqrt(vec2<f32>(1.0, 0.0) + c_mul(iz, iz)));
    let val = vec2<f32>(asinh_iz.y, -asinh_iz.x);
    let root = c_sqrt(vec2<f32>(1.0, 0.0) - c_mul(a.v, a.v));
    return DualComplex(val, c_div(a.d, root));
}

fn dc_acos(a: DualComplex) -> DualComplex {
    let s = dc_asin(a);
    return DualComplex(vec2<f32>(1.5707963, 0.0) - s.v, -s.d);
}

fn dc_atan(a: DualComplex) -> DualComplex {
    let one = vec2<f32>(1.0, 0.0);
    let iz = vec2<f32>(-a.v.y, a.v.x);
    let atanh_iz = 0.5 * c_ln(c_div(one + iz, one - iz));
    let val = vec2<f32>(atanh_iz.y, -atanh_iz.x);
    return DualComplex(val, c_div(a.d, one + c_mul(a.v, a.v)));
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
    let d = cdf_div(cdf_sub(a.d, cdf_mul(v, b.d)), b.v);
    return DualComplexDF(v, d);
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
fn dcdf_asin(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_asin(dcdf_to_f32(a))); }
fn dcdf_acos(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_acos(dcdf_to_f32(a))); }
fn dcdf_atan(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_atan(dcdf_to_f32(a))); }
fn dcdf_asinh(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_asinh(dcdf_to_f32(a))); }
fn dcdf_acosh(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_acosh(dcdf_to_f32(a))); }
fn dcdf_atanh(a: DualComplexDF) -> DualComplexDF { return dc_to_df(dc_atanh(dcdf_to_f32(a))); }

// ---------------- Triple-Float (qf96, ~72-bit) Arithmetic ----------------

fn qf_from_f32(a: f32) -> vec3<f32> {
    return vec3<f32>(a, 0.0, 0.0);
}

fn qf_add(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let s0 = df_two_sum(a.x, b.x);
    let s1 = df_two_sum(a.y, b.y);
    let t0 = df_two_sum(s0.y, s1.x);
    let r0 = df_quick_two_sum(s0.x, t0.x);
    let r1 = df_quick_two_sum(r0.y, t0.y + s1.y + a.z + b.z);
    return vec3<f32>(r0.x, r1.x, r1.y);
}

fn qf_sub(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return qf_add(a, -b);
}

fn qf_mul(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let p0 = df_two_prod(a.x, b.x);
    let p1 = df_two_prod(a.x, b.y);
    let p2 = df_two_prod(a.y, b.x);
    let cross = df_two_sum(p1.x, p2.x);
    let lo = p1.y + p2.y + cross.y + a.x * b.z + a.z * b.x + a.y * b.y;
    let t = df_two_sum(p0.y, cross.x);
    let r0 = df_quick_two_sum(p0.x, t.x);
    let r1 = df_quick_two_sum(r0.y, t.y + lo);
    return vec3<f32>(r0.x, r1.x, r1.y);
}

fn qf_div(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let q0 = a.x / b.x;
    let r1 = qf_sub(a, qf_mul(qf_from_f32(q0), b));
    let q1 = r1.x / b.x;
    let r2 = qf_sub(r1, qf_mul(qf_from_f32(q1), b));
    let q2 = r2.x / b.x;
    return qf_add(vec3<f32>(q0, q1, 0.0), qf_from_f32(q2));
}

struct ComplexQF {
    re: vec3<f32>,
    im: vec3<f32>,
};

fn cqf_add(a: ComplexQF, b: ComplexQF) -> ComplexQF {
    return ComplexQF(qf_add(a.re, b.re), qf_add(a.im, b.im));
}

fn cqf_sub(a: ComplexQF, b: ComplexQF) -> ComplexQF {
    return ComplexQF(qf_sub(a.re, b.re), qf_sub(a.im, b.im));
}

fn cqf_neg(a: ComplexQF) -> ComplexQF {
    return ComplexQF(-a.re, -a.im);
}

fn cqf_mul(a: ComplexQF, b: ComplexQF) -> ComplexQF {
    let re = qf_sub(qf_mul(a.re, b.re), qf_mul(a.im, b.im));
    let im = qf_add(qf_mul(a.re, b.im), qf_mul(a.im, b.re));
    return ComplexQF(re, im);
}

fn cqf_div(a: ComplexQF, b: ComplexQF) -> ComplexQF {
    let denom = qf_add(qf_mul(b.re, b.re), qf_mul(b.im, b.im));
    let safe_denom = select(denom, vec3<f32>(1e-30, 0.0, 0.0), denom.x < 1e-30);
    let num_re = qf_add(qf_mul(a.re, b.re), qf_mul(a.im, b.im));
    let num_im = qf_sub(qf_mul(a.im, b.re), qf_mul(a.re, b.im));
    return ComplexQF(qf_div(num_re, safe_denom), qf_div(num_im, safe_denom));
}

fn cqf_to_f32(a: ComplexQF) -> vec2<f32> {
    return vec2<f32>(a.re.x, a.im.x);
}

fn cqf_from_f32(z: vec2<f32>) -> ComplexQF {
    return ComplexQF(qf_from_f32(z.x), qf_from_f32(z.y));
}

struct DualComplexQF {
    v: ComplexQF,
    d: ComplexQF,
};

fn dcqf_const(c: ComplexQF) -> DualComplexQF {
    return DualComplexQF(c, ComplexQF(vec3<f32>(0.0), vec3<f32>(0.0)));
}

fn dcqf_var_z(z: ComplexQF) -> DualComplexQF {
    return DualComplexQF(z, ComplexQF(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0)));
}

fn dcqf_neg(a: DualComplexQF) -> DualComplexQF {
    return DualComplexQF(cqf_neg(a.v), cqf_neg(a.d));
}

fn dcqf_add(a: DualComplexQF, b: DualComplexQF) -> DualComplexQF {
    return DualComplexQF(cqf_add(a.v, b.v), cqf_add(a.d, b.d));
}

fn dcqf_sub(a: DualComplexQF, b: DualComplexQF) -> DualComplexQF {
    return DualComplexQF(cqf_sub(a.v, b.v), cqf_sub(a.d, b.d));
}

fn dcqf_mul(a: DualComplexQF, b: DualComplexQF) -> DualComplexQF {
    return DualComplexQF(
        cqf_mul(a.v, b.v),
        cqf_add(cqf_mul(a.d, b.v), cqf_mul(a.v, b.d))
    );
}

fn dcqf_div(a: DualComplexQF, b: DualComplexQF) -> DualComplexQF {
    let v = cqf_div(a.v, b.v);
    let d = cqf_div(cqf_sub(a.d, cqf_mul(v, b.d)), b.v);
    return DualComplexQF(v, d);
}

fn dcqf_pow_i(a: DualComplexQF, n_in: i32) -> DualComplexQF {
    let one = dcqf_const(ComplexQF(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0)));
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
            res = dcqf_mul(res, base);
        }
        k = k >> 1u;
        if (k > 0) {
            base = dcqf_mul(base, base);
        }
    }
    if (neg) {
        return dcqf_div(one, res);
    }
    return res;
}

fn dcqf_to_f32(a: DualComplexQF) -> DualComplex {
    return DualComplex(cqf_to_f32(a.v), cqf_to_f32(a.d));
}

fn dc_to_qf(a: DualComplex) -> DualComplexQF {
    return DualComplexQF(cqf_from_f32(a.v), cqf_from_f32(a.d));
}

fn dcqf_exp(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_exp(dcqf_to_f32(a))); }
fn dcqf_ln(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_ln(dcqf_to_f32(a))); }
fn dcqf_pow(a: DualComplexQF, b: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_pow(dcqf_to_f32(a), dcqf_to_f32(b))); }
fn dcqf_sqrt(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_sqrt(dcqf_to_f32(a))); }
fn dcqf_sin(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_sin(dcqf_to_f32(a))); }
fn dcqf_cos(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_cos(dcqf_to_f32(a))); }
fn dcqf_tan(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_tan(dcqf_to_f32(a))); }
fn dcqf_asin(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_asin(dcqf_to_f32(a))); }
fn dcqf_acos(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_acos(dcqf_to_f32(a))); }
fn dcqf_atan(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_atan(dcqf_to_f32(a))); }
fn dcqf_sinh(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_sinh(dcqf_to_f32(a))); }
fn dcqf_cosh(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_cosh(dcqf_to_f32(a))); }
fn dcqf_tanh(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_tanh(dcqf_to_f32(a))); }
fn dcqf_asinh(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_asinh(dcqf_to_f32(a))); }
fn dcqf_acosh(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_acosh(dcqf_to_f32(a))); }
fn dcqf_atanh(a: DualComplexQF) -> DualComplexQF { return dc_to_qf(dc_atanh(dcqf_to_f32(a))); }
"#;

const WGSL_MAIN: &str = r#"
fn is_bad_f32(x: f32) -> bool {
    return !(x > -1e30 && x < 1e30);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let max_iter = u.params_u.x;
    let domain_mode = u.params_u.z == 1u;
    let prec_mode = u.params_u.w;

    let aspect = u.view.z;
    let damp = vec2<f32>(u.view.w, u.extra_c.z);
    let tol = u.params_f.x;
    let tol2 = tol * tol;
    let f_tol2 = max(tol2 * 100.0, 1e-10);

    if (domain_mode) {
        let half_h = u.view.x;
        let offset = vec2<f32>(in.uv.x * aspect * half_h, in.uv.y * half_h);
        let z0 = vec2<f32>(u.center.x, u.center.z) + offset;
        let fz = eval_f_df(z0).v;
        if (is_bad_f32(fz.x) || is_bad_f32(fz.y)) {
            return vec4<f32>(0.0, 0.0, 1.0, 2.0);
        }
        let mag = length(fz);
        let phase_t = fract(atan2(fz.y, fz.x) / 6.2831853);
        let log_mag = log2(max(mag, 1e-20));
        let mag_shade = 1.0 - exp(-0.55 * mag);
        return vec4<f32>(phase_t, log_mag, mag_shade, 2.0);
    }

    var converged = false;
    var smooth_iter = 0.0;
    var conv_order = 2.0;
    var final_z = vec2<f32>(0.0, 0.0);

    if (prec_mode == 0u) {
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
            let step = vec2<f32>(
                res.v.x * res.d.x + res.v.y * res.d.y,
                res.v.y * res.d.x - res.v.x * res.d.y
            ) / df2;
            let step2 = dot(step, step);
            let f2 = dot(res.v, res.v);

            if (step2 < tol2 && f2 < f_tol2) {
                var frac = 0.0;
                if (prev_step2 > step2 && step2 > 0.0) {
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
                } else if (prec_mode == 1u) {
                    conv_order = 2.0;
                }
                final_z = z - c_mul(damp, step);
                converged = true;
                break;
            }

            z = z - c_mul(damp, step);
            prev_step2 = step2;
        }
    } else if (prec_mode == 1u) {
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

            if (step2 < tol2 && f2 < f_tol2) {
                var frac = 0.0;
                if (prev_step2 > step2 && step2 > 0.0) {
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
                } else if (prec_mode == 1u) {
                    conv_order = 2.0;
                }
                let damped = cdf_mul(step, cdf_from_f32(damp));
                let z_end = cdf_sub(z, damped);
                final_z = cdf_to_f32(z_end);
                converged = true;
                break;
            }

            let damped = cdf_mul(step, cdf_from_f32(damp));
            z = cdf_sub(z, damped);
            prev_step2 = step2;
        }
    } else {
        let half_h_qf = vec3<f32>(u.view.x, u.view.y, u.qf_lo.z);
        let half_w_qf = qf_mul(half_h_qf, qf_from_f32(aspect));
        let ox = qf_mul(half_w_qf, qf_from_f32(in.uv.x));
        let oy = qf_mul(half_h_qf, qf_from_f32(in.uv.y));
        var z = ComplexQF(
            qf_add(vec3<f32>(u.center.x, u.center.y, u.qf_lo.x), ox),
            qf_add(vec3<f32>(u.center.z, u.center.w, u.qf_lo.y), oy)
        );
        var prev_step2 = 1e12;

        for (var i: u32 = 0u; i < max_iter; i = i + 1u) {
            let res = eval_f_df_qf96(z);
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
            let step = cqf_div(res.v, res.d);
            let sx = step.re.x;
            let sy = step.im.x;
            let step2 = sx * sx + sy * sy;
            let f2 = vx * vx + vy * vy;

            if (step2 < tol2 && f2 < f_tol2) {
                var frac = 0.0;
                if (prev_step2 > step2 && step2 > 0.0) {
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
                let damped = cqf_mul(step, cqf_from_f32(damp));
                let z_end = cqf_sub(z, damped);
                final_z = cqf_to_f32(z_end);
                converged = true;
                break;
            }

            let damped = cqf_mul(step, cqf_from_f32(damp));
            z = cqf_sub(z, damped);
            prev_step2 = step2;
        }
    }

    if (!converged) {
        return vec4<f32>(0.0, -1.0, 0.0, 0.0);
    }

    if (length(final_z) < max(tol * 10.0, 5e-4)) {
        final_z = vec2<f32>(0.0, 0.0);
    }
    let angle = atan2(final_z.y, final_z.x);
    let mag = length(final_z);
    let root_t = fract(angle / 6.2831853 + 0.13 * log(1.0 + mag));
    let iter_norm = clamp(smooth_iter / max(f32(max_iter), 1.0), 0.0, 1.0);
    return vec4<f32>(root_t, iter_norm, conv_order, 0.0);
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
        assert!(wgsl.contains("dc_mul("));
        assert!(wgsl.contains("conv_order"));
        assert!(wgsl.contains("eval_f_df_qf96"));
        assert!(wgsl.contains("domain_mode"));
    }
}
