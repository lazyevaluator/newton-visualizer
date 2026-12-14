use crate::expr::{BinOp, Expr};

/// Simple 2D complex number for root finding on the CPU.
#[derive(Debug, Clone, Copy, PartialEq)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
    const ONE: Self = Self { re: 1.0, im: 0.0 };

    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn abs2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    fn abs(self) -> f64 {
        self.abs2().sqrt()
    }

    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }

    fn div(self, rhs: Self) -> Self {
        let d = rhs.abs2().max(1e-300);
        Self::new(
            (self.re * rhs.re + self.im * rhs.im) / d,
            (self.im * rhs.re - self.re * rhs.im) / d,
        )
    }
}

const MAX_POLY_DEGREE: usize = 32;

fn trim_poly(coeffs: &mut Vec<C64>) {
    while coeffs.len() > 1 && coeffs.last().is_some_and(|c| c.abs2() < 1e-24) {
        coeffs.pop();
    }
}

fn add_poly(a: &[C64], b: &[C64]) -> Vec<C64> {
    let len = a.len().max(b.len());
    let mut out = vec![C64::ZERO; len];
    for (i, &c) in a.iter().enumerate() {
        out[i] = out[i].add(c);
    }
    for (i, &c) in b.iter().enumerate() {
        out[i] = out[i].add(c);
    }
    trim_poly(&mut out);
    out
}

fn sub_poly(a: &[C64], b: &[C64]) -> Vec<C64> {
    let len = a.len().max(b.len());
    let mut out = vec![C64::ZERO; len];
    for (i, &c) in a.iter().enumerate() {
        out[i] = out[i].add(c);
    }
    for (i, &c) in b.iter().enumerate() {
        out[i] = out[i].sub(c);
    }
    trim_poly(&mut out);
    out
}

fn mul_poly(a: &[C64], b: &[C64]) -> Option<Vec<C64>> {
    let deg = (a.len() - 1) + (b.len() - 1);
    if deg > MAX_POLY_DEGREE {
        return None;
    }
    let mut out = vec![C64::ZERO; deg + 1];
    for (i, &ca) in a.iter().enumerate() {
        for (j, &cb) in b.iter().enumerate() {
            out[i + j] = out[i + j].add(ca.mul(cb));
        }
    }
    trim_poly(&mut out);
    Some(out)
}

fn pow_poly(base: &[C64], exp: u32) -> Option<Vec<C64>> {
    let mut res = vec![C64::ONE];
    let mut b = base.to_vec();
    let mut e = exp;
    while e > 0 {
        if e & 1 == 1 {
            res = mul_poly(&res, &b)?;
        }
        e >>= 1;
        if e > 0 {
            b = mul_poly(&b, &b)?;
        }
    }
    Some(res)
}

fn is_zero_poly(p: &[C64]) -> bool {
    p.len() == 1 && p[0].abs2() < 1e-24
}

/// Extracts a rational function `P(z) / Q(z)` if `expr` is built from polynomial/rational ops.
/// Returns `None` for transcendental/non-rational expressions.
fn extract_rational(expr: &Expr, c_param: C64) -> Option<(Vec<C64>, Vec<C64>)> {
    match expr {
        Expr::Const(re, im) => Some((vec![C64::new(*re, *im)], vec![C64::ONE])),
        Expr::VarZ => Some((vec![C64::ZERO, C64::ONE], vec![C64::ONE])),
        Expr::VarC => Some((vec![c_param], vec![C64::ONE])),
        Expr::Neg(inner) => {
            let (p, q) = extract_rational(inner, c_param)?;
            Some((p.into_iter().map(C64::neg).collect(), q))
        }
        Expr::Binary(op, lhs, rhs) => match op {
            BinOp::Add => {
                let (p1, q1) = extract_rational(lhs, c_param)?;
                let (p2, q2) = extract_rational(rhs, c_param)?;
                let num = add_poly(&mul_poly(&p1, &q2)?, &mul_poly(&p2, &q1)?);
                let den = mul_poly(&q1, &q2)?;
                Some((num, den))
            }
            BinOp::Sub => {
                let (p1, q1) = extract_rational(lhs, c_param)?;
                let (p2, q2) = extract_rational(rhs, c_param)?;
                let num = sub_poly(&mul_poly(&p1, &q2)?, &mul_poly(&p2, &q1)?);
                let den = mul_poly(&q1, &q2)?;
                Some((num, den))
            }
            BinOp::Mul => {
                let (p1, q1) = extract_rational(lhs, c_param)?;
                let (p2, q2) = extract_rational(rhs, c_param)?;
                Some((mul_poly(&p1, &p2)?, mul_poly(&q1, &q2)?))
            }
            BinOp::Div => {
                let (p1, q1) = extract_rational(lhs, c_param)?;
                let (p2, q2) = extract_rational(rhs, c_param)?;
                if is_zero_poly(&p2) {
                    return None;
                }
                Some((mul_poly(&p1, &q2)?, mul_poly(&q1, &p2)?))
            }
            BinOp::Pow => {
                if let Expr::Const(re, im) = rhs.as_ref() {
                    if im.abs() < 1e-12 && re.fract().abs() < 1e-12 && re.abs() <= 32.0 {
                        let (p, q) = extract_rational(lhs, c_param)?;
                        let n = *re as i32;
                        if n >= 0 {
                            return Some((pow_poly(&p, n as u32)?, pow_poly(&q, n as u32)?));
                        } else if !is_zero_poly(&p) {
                            let k = (-n) as u32;
                            return Some((pow_poly(&q, k)?, pow_poly(&p, k)?));
                        }
                    }
                }
                None
            }
        },
        Expr::Func(_, _) => None,
    }
}

fn eval_poly_and_deriv(coeffs: &[C64], z: C64) -> (C64, C64) {
    let mut val = C64::ZERO;
    let mut deriv = C64::ZERO;
    for &c in coeffs.iter().rev() {
        deriv = deriv.mul(z).add(val);
        val = val.mul(z).add(c);
    }
    (val, deriv)
}

/// Finds all distinct roots of `expr` when it is a non-constant polynomial or rational function.
/// Returns `None` if `expr` is transcendental or constant.
pub fn find_finite_roots(expr: &Expr, c_param: (f64, f64)) -> Option<Vec<(f64, f64)>> {
    let (mut coeffs, denom) = extract_rational(expr, C64::new(c_param.0, c_param.1))?;
    trim_poly(&mut coeffs);
    if coeffs.len() <= 1 || is_zero_poly(&denom) {
        return None;
    }

    let mut roots: Vec<C64> = Vec::new();

    // Factor out exact roots at z = 0 first.
    let zero_mult = coeffs.iter().take_while(|c| c.abs2() < 1e-24).count();
    if zero_mult > 0 {
        roots.push(C64::ZERO);
        coeffs.drain(0..zero_mult);
    }

    let deg = coeffs.len() - 1;
    if deg >= 1 {
        let lead = coeffs[deg];
        for c in &mut coeffs {
            *c = c.div(lead);
        }

        let max_coeff = coeffs[..deg].iter().map(|c| c.abs()).fold(0.0_f64, f64::max);
        let radius = (1.0 + max_coeff).max(1.0);

        let mut z_vals: Vec<C64> = (0..deg)
            .map(|k| {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / (deg as f64) + 0.137;
                C64::new(radius * angle.cos(), radius * angle.sin())
            })
            .collect();

        for _ in 0..160 {
            let mut max_step = 0.0_f64;
            for k in 0..deg {
                let zk = z_vals[k];
                let (p, dp) = eval_poly_and_deriv(&coeffs, zk);
                if p.abs2() < 1e-24 || dp.abs2() < 1e-28 {
                    continue;
                }
                let w = p.div(dp);
                let mut sum_inv = C64::ZERO;
                for (j, &zj) in z_vals.iter().enumerate() {
                    if j != k {
                        let diff = zk.sub(zj);
                        if diff.abs2() > 1e-24 {
                            sum_inv = sum_inv.add(C64::ONE.div(diff));
                        }
                    }
                }
                let denom_ab = C64::ONE.sub(w.mul(sum_inv));
                let step = w.div(denom_ab);
                z_vals[k] = zk.sub(step);
                max_step = max_step.max(step.abs());
            }
            if max_step < 1e-12 {
                break;
            }
        }

        for z in z_vals {
            let (val, _) = eval_poly_and_deriv(&coeffs, z);
            if val.abs() < 1e-4 {
                roots.push(z);
            }
        }
    }

    // Exclude poles/cancelled roots where Q(z) == 0, and deduplicate.
    let mut unique: Vec<(f64, f64)> = Vec::new();
    for r in roots {
        let (q_val, _) = eval_poly_and_deriv(&denom, r);
        if q_val.abs() < 1e-4 {
            continue;
        }
        if !unique
            .iter()
            .any(|&(ux, uy)| (r.re - ux).hypot(r.im - uy) < 1e-3)
        {
            unique.push((r.re, r.im));
        }
    }

    Some(unique)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::parse_expr;

    #[test]
    fn finds_cube_roots_of_unity() {
        let expr = parse_expr("z^3 - 1").unwrap();
        let roots = find_finite_roots(&expr, (1.0, 0.0)).unwrap();
        assert_eq!(roots.len(), 3);
        for (re, im) in roots {
            let z = C64::new(re, im);
            let z3 = z.mul(z).mul(z);
            assert!((z3.re - 1.0).abs() < 1e-6);
            assert!(z3.im.abs() < 1e-6);
        }
    }

    #[test]
    fn merges_multiple_roots() {
        let expr = parse_expr("(z - 1)^2 * (z + 1)").unwrap();
        let roots = find_finite_roots(&expr, (1.0, 0.0)).unwrap();
        assert_eq!(roots.len(), 2);
        assert!(roots.iter().any(|&(x, y)| (x - 1.0).hypot(y) < 1e-3));
        assert!(roots.iter().any(|&(x, y)| (x + 1.0).hypot(y) < 1e-3));
    }

    #[test]
    fn finds_zero_root_with_multiplicity() {
        let expr = parse_expr("z^4 - z^2").unwrap();
        let roots = find_finite_roots(&expr, (1.0, 0.0)).unwrap();
        assert_eq!(roots.len(), 3);
        assert!(roots.iter().any(|&(x, y)| x.hypot(y) < 1e-6));
    }

    #[test]
    fn rational_function_excludes_poles() {
        let expr = parse_expr("(z^2 - 1) / (z - 1)").unwrap();
        let roots = find_finite_roots(&expr, (1.0, 0.0)).unwrap();
        assert_eq!(roots.len(), 1);
        assert!((roots[0].0 + 1.0).abs() < 1e-4);
    }

    #[test]
    fn parametric_c_updates_roots() {
        let expr = parse_expr("z^2 - c").unwrap();
        let roots = find_finite_roots(&expr, (-4.0, 0.0)).unwrap();
        assert_eq!(roots.len(), 2);
        assert!(roots.iter().any(|&(x, y)| x.abs() < 1e-4 && (y - 2.0).abs() < 1e-4));
    }

    #[test]
    fn returns_none_for_transcendental_functions() {
        assert!(find_finite_roots(&parse_expr("sin(z)").unwrap(), (1.0, 0.0)).is_none());
        assert!(find_finite_roots(&parse_expr("exp(z) - 1").unwrap(), (1.0, 0.0)).is_none());
        assert!(find_finite_roots(&parse_expr("z^4 + 0.5*sin(z) - 1").unwrap(), (1.0, 0.0)).is_none());
    }
}
