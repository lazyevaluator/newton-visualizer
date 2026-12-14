use crate::expr::{BinOp, Expr, FuncName};

#[derive(Debug, Clone, Copy)]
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

    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite() && self.abs2() < 1e60
    }

    fn add(self, r: Self) -> Self {
        Self::new(self.re + r.re, self.im + r.im)
    }

    fn sub(self, r: Self) -> Self {
        Self::new(self.re - r.re, self.im - r.im)
    }

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }

    fn mul(self, r: Self) -> Self {
        Self::new(
            self.re * r.re - self.im * r.im,
            self.re * r.im + self.im * r.re,
        )
    }

    fn div(self, r: Self) -> Self {
        let d = r.abs2().max(1e-300);
        Self::new(
            (self.re * r.re + self.im * r.im) / d,
            (self.im * r.re - self.re * r.im) / d,
        )
    }

    fn exp(self) -> Self {
        if self.re > 700.0 {
            return Self::new(f64::INFINITY, f64::INFINITY);
        }
        if self.re < -700.0 {
            return Self::ZERO;
        }
        let r = self.re.exp();
        Self::new(r * self.im.cos(), r * self.im.sin())
    }

    fn ln(self) -> Self {
        Self::new(self.abs().max(1e-300).ln(), self.im.atan2(self.re))
    }

    fn sqrt(self) -> Self {
        let r = self.abs();
        if r < 1e-300 {
            return Self::ZERO;
        }
        let re = (0.5 * (r + self.re)).sqrt();
        let mut im = (0.5 * (r - self.re).max(0.0)).sqrt();
        if self.im < 0.0 {
            im = -im;
        }
        Self::new(re, im)
    }

    fn sin(self) -> Self {
        if self.im.abs() > 700.0 {
            return Self::new(f64::INFINITY, f64::INFINITY);
        }
        Self::new(
            self.re.sin() * self.im.cosh(),
            self.re.cos() * self.im.sinh(),
        )
    }

    fn cos(self) -> Self {
        if self.im.abs() > 700.0 {
            return Self::new(f64::INFINITY, f64::INFINITY);
        }
        Self::new(
            self.re.cos() * self.im.cosh(),
            -self.re.sin() * self.im.sinh(),
        )
    }

    fn tan(self) -> Self {
        self.sin().div(self.cos())
    }

    fn sinh(self) -> Self {
        if self.re.abs() > 700.0 {
            return Self::new(f64::INFINITY, f64::INFINITY);
        }
        Self::new(
            self.re.sinh() * self.im.cos(),
            self.re.cosh() * self.im.sin(),
        )
    }

    fn cosh(self) -> Self {
        if self.re.abs() > 700.0 {
            return Self::new(f64::INFINITY, f64::INFINITY);
        }
        Self::new(
            self.re.cosh() * self.im.cos(),
            self.re.sinh() * self.im.sin(),
        )
    }

    fn tanh(self) -> Self {
        self.sinh().div(self.cosh())
    }
}

#[derive(Debug, Clone, Copy)]
struct Dual {
    v: C64,
    d: C64,
}

impl Dual {
    fn eval(expr: &Expr, z: C64, c: C64) -> Self {
        match expr {
            Expr::Const(re, im) => Self {
                v: C64::new(*re, *im),
                d: C64::ZERO,
            },
            Expr::VarZ => Self { v: z, d: C64::ONE },
            Expr::VarC => Self { v: c, d: C64::ZERO },
            Expr::Neg(inner) => {
                let a = Self::eval(inner, z, c);
                Self {
                    v: a.v.neg(),
                    d: a.d.neg(),
                }
            }
            Expr::Binary(op, lhs, rhs) => {
                if *op == BinOp::Pow {
                    if let Expr::Const(re, im) = rhs.as_ref() {
                        if im.abs() < 1e-12 && re.fract().abs() < 1e-12 && re.abs() <= 64.0 {
                            let a = Self::eval(lhs, z, c);
                            return Self::pow_i(a, *re as i32);
                        }
                    }
                }
                let a = Self::eval(lhs, z, c);
                let b = Self::eval(rhs, z, c);
                match op {
                    BinOp::Add => Self {
                        v: a.v.add(b.v),
                        d: a.d.add(b.d),
                    },
                    BinOp::Sub => Self {
                        v: a.v.sub(b.v),
                        d: a.d.sub(b.d),
                    },
                    BinOp::Mul => Self {
                        v: a.v.mul(b.v),
                        d: a.d.mul(b.v).add(a.v.mul(b.d)),
                    },
                    BinOp::Div => Self {
                        v: a.v.div(b.v),
                        d: a.d.mul(b.v).sub(a.v.mul(b.d)).div(b.v.mul(b.v)),
                    },
                    BinOp::Pow => {
                        let ln_a = Self {
                            v: a.v.ln(),
                            d: a.d.div(a.v),
                        };
                        let prod = Self {
                            v: b.v.mul(ln_a.v),
                            d: b.d.mul(ln_a.v).add(b.v.mul(ln_a.d)),
                        };
                        let ev = prod.v.exp();
                        Self {
                            v: ev,
                            d: ev.mul(prod.d),
                        }
                    }
                }
            }
            Expr::Func(func, arg) => {
                let a = Self::eval(arg, z, c);
                match func {
                    FuncName::Sin => Self {
                        v: a.v.sin(),
                        d: a.v.cos().mul(a.d),
                    },
                    FuncName::Cos => Self {
                        v: a.v.cos(),
                        d: a.v.sin().neg().mul(a.d),
                    },
                    FuncName::Tan => {
                        let tv = a.v.tan();
                        let sec2 = C64::ONE.add(tv.mul(tv));
                        Self {
                            v: tv,
                            d: sec2.mul(a.d),
                        }
                    }
                    FuncName::Asin => {
                        let iz = C64::new(-a.v.im, a.v.re);
                        let asinh_iz = iz.add(C64::ONE.add(iz.mul(iz)).sqrt()).ln();
                        let val = C64::new(asinh_iz.im, -asinh_iz.re);
                        let root = C64::ONE.sub(a.v.mul(a.v)).sqrt();
                        Self {
                            v: val,
                            d: a.d.div(root),
                        }
                    }
                    FuncName::Acos => {
                        let iz = C64::new(-a.v.im, a.v.re);
                        let asinh_iz = iz.add(C64::ONE.add(iz.mul(iz)).sqrt()).ln();
                        let asin_v = C64::new(asinh_iz.im, -asinh_iz.re);
                        let root = C64::ONE.sub(a.v.mul(a.v)).sqrt();
                        Self {
                            v: C64::new(std::f64::consts::FRAC_PI_2, 0.0).sub(asin_v),
                            d: a.d.div(root).neg(),
                        }
                    }
                    FuncName::Atan => {
                        let iz = C64::new(-a.v.im, a.v.re);
                        let atanh_iz = C64::ONE.add(iz).div(C64::ONE.sub(iz)).ln().mul(C64::new(0.5, 0.0));
                        let val = C64::new(atanh_iz.im, -atanh_iz.re);
                        Self {
                            v: val,
                            d: a.d.div(C64::ONE.add(a.v.mul(a.v))),
                        }
                    }
                    FuncName::Sinh => Self {
                        v: a.v.sinh(),
                        d: a.v.cosh().mul(a.d),
                    },
                    FuncName::Cosh => Self {
                        v: a.v.cosh(),
                        d: a.v.sinh().mul(a.d),
                    },
                    FuncName::Tanh => {
                        let tv = a.v.tanh();
                        let sech2 = C64::ONE.sub(tv.mul(tv));
                        Self {
                            v: tv,
                            d: sech2.mul(a.d),
                        }
                    }
                    FuncName::Asinh => {
                        let root = C64::ONE.add(a.v.mul(a.v)).sqrt();
                        Self {
                            v: a.v.add(root).ln(),
                            d: a.d.div(root),
                        }
                    }
                    FuncName::Acosh => {
                        let root = a.v.sub(C64::ONE).sqrt().mul(a.v.add(C64::ONE).sqrt());
                        Self {
                            v: a.v.add(root).ln(),
                            d: a.d.div(root),
                        }
                    }
                    FuncName::Atanh => {
                        let val = C64::ONE
                            .add(a.v)
                            .div(C64::ONE.sub(a.v))
                            .ln()
                            .mul(C64::new(0.5, 0.0));
                        Self {
                            v: val,
                            d: a.d.div(C64::ONE.sub(a.v.mul(a.v))),
                        }
                    }
                    FuncName::Exp => {
                        let ev = a.v.exp();
                        Self {
                            v: ev,
                            d: ev.mul(a.d),
                        }
                    }
                    FuncName::Ln => Self {
                        v: a.v.ln(),
                        d: a.d.div(a.v),
                    },
                    FuncName::Sqrt => {
                        let sv = a.v.sqrt();
                        Self {
                            v: sv,
                            d: a.d.div(sv.mul(C64::new(2.0, 0.0))),
                        }
                    }
                }
            }
        }
    }

    fn pow_i(a: Self, n_in: i32) -> Self {
        if n_in == 0 {
            return Self {
                v: C64::ONE,
                d: C64::ZERO,
            };
        }
        let neg = n_in < 0;
        let mut k = n_in.unsigned_abs();
        let mut res = Self {
            v: C64::ONE,
            d: C64::ZERO,
        };
        let mut base = a;
        while k > 0 {
            if k & 1 == 1 {
                res = Self {
                    v: res.v.mul(base.v),
                    d: res.d.mul(base.v).add(res.v.mul(base.d)),
                };
            }
            k >>= 1;
            if k > 0 {
                base = Self {
                    v: base.v.mul(base.v),
                    d: base.d.mul(base.v).add(base.v.mul(base.d)),
                };
            }
        }
        if neg {
            Self {
                v: C64::ONE.div(res.v),
                d: res.d.neg().div(res.v.mul(res.v)),
            }
        } else {
            res
        }
    }
}

/// A single step in a Newton iteration orbit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitStep {
    pub iter: u32,
    pub z: (f64, f64),
    pub step_mag: f64,
}

/// Full result of computing a Newton orbit from `z0`.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitResult {
    pub points: Vec<(f64, f64)>,
    pub steps: Vec<OrbitStep>,
    pub converged: bool,
}

/// Computes the Newton iteration orbit `[z_0, z_1, ...]` starting at `z0` for display and inspection.
pub fn compute_newton_orbit(
    expr: &Expr,
    z0: (f64, f64),
    c_param: (f64, f64),
    damping: (f64, f64),
    max_iter: u32,
    tol: f64,
) -> OrbitResult {
    let mut z = C64::new(z0.0, z0.1);
    let c = C64::new(c_param.0, c_param.1);
    let damp = C64::new(damping.0, damping.1);
    let tol2 = tol * tol;
    let max_steps = max_iter.min(64);
    let mut points = Vec::with_capacity(max_steps as usize + 1);
    let mut steps = Vec::with_capacity(max_steps as usize);
    points.push(z0);
    let mut converged = false;

    for iter in 0..max_steps {
        let res = Dual::eval(expr, z, c);
        if !res.v.is_finite() || !res.d.is_finite() || res.d.abs2() < 1e-26 {
            break;
        }
        let step = res.v.div(res.d);
        if !step.is_finite() {
            break;
        }
        let next = z.sub(damp.mul(step));
        if !next.is_finite() {
            break;
        }
        points.push((next.re, next.im));
        steps.push(OrbitStep {
            iter,
            z: (next.re, next.im),
            step_mag: step.abs(),
        });
        if step.abs2() < tol2 && res.v.abs2() < (tol2 * 100.0).max(1e-10) {
            converged = true;
            break;
        }
        z = next;
    }

    OrbitResult {
        points,
        steps,
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::parse_expr;

    #[test]
    fn orbit_converges_to_root() {
        let expr = parse_expr("z^3 - 1").unwrap();
        let res = compute_newton_orbit(&expr, (1.3, 0.25), (1.0, 0.0), (1.0, 0.0), 32, 1e-6);
        assert!(res.converged);
        assert!(res.points.len() >= 3);
        let &(end_x, end_y) = res.points.last().unwrap();
        assert!((end_x - 1.0).abs() < 1e-5);
        assert!(end_y.abs() < 1e-5);
        assert!(res.steps.last().unwrap().step_mag < 1e-6);
    }
}
