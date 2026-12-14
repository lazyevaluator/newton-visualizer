use std::fmt;

/// Parsed abstract syntax tree for a complex function `f(z)`.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Real or purely imaginary constant `(re, im)`.
    Const(f64, f64),
    /// The complex variable `z`.
    VarZ,
    /// Interactive complex parameter `c`.
    VarC,
    /// Unary negation `-x`.
    Neg(Box<Expr>),
    /// Binary operation.
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// Built-in complex function call.
    Func(FuncName, Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FuncName {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Exp,
    Ln,
    Sqrt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub position: usize,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (at column {})", self.message, self.position + 1)
    }
}

impl std::error::Error for ParseError {}

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokenKind,
    pos: usize,
}

fn tokenize(input: &str) -> Result<Vec<Token>, ParseError> {
    let bytes = input.as_bytes();
    let mut tokens = Vec::new();
    let mut idx = 0;

    while idx < bytes.len() {
        let ch = bytes[idx] as char;
        if ch.is_ascii_whitespace() {
            idx += 1;
            continue;
        }

        let start = idx;
        if ch.is_ascii_digit() || ch == '.' {
            let mut has_dot = ch == '.';
            idx += 1;
            while idx < bytes.len() {
                let c = bytes[idx] as char;
                if c.is_ascii_digit() {
                    idx += 1;
                } else if c == '.' && !has_dot {
                    has_dot = true;
                    idx += 1;
                } else {
                    break;
                }
            }
            if idx < bytes.len() && (bytes[idx] == b'e' || bytes[idx] == b'E') {
                let exp_pos = idx;
                idx += 1;
                if idx < bytes.len() && (bytes[idx] == b'+' || bytes[idx] == b'-') {
                    idx += 1;
                }
                let digits_start = idx;
                while idx < bytes.len() && (bytes[idx] as char).is_ascii_digit() {
                    idx += 1;
                }
                if idx == digits_start {
                    return Err(ParseError {
                        message: "Invalid exponent in number".to_owned(),
                        position: exp_pos,
                    });
                }
            }
            let slice = &input[start..idx];
            let val: f64 = slice.parse().map_err(|_| ParseError {
                message: format!("Invalid number '{slice}'"),
                position: start,
            })?;
            tokens.push(Token {
                kind: TokenKind::Number(val),
                pos: start,
            });
            continue;
        }

        if ch.is_ascii_alphabetic() || ch == '_' {
            idx += 1;
            while idx < bytes.len() {
                let c = bytes[idx] as char;
                if c.is_ascii_alphanumeric() || c == '_' {
                    idx += 1;
                } else {
                    break;
                }
            }
            let ident = input[start..idx].to_ascii_lowercase();
            tokens.push(Token {
                kind: TokenKind::Ident(ident),
                pos: start,
            });
            continue;
        }

        let kind = match ch {
            '+' => TokenKind::Plus,
            '-' => TokenKind::Minus,
            '*' => {
                if idx + 1 < bytes.len() && bytes[idx + 1] == b'*' {
                    idx += 1;
                    TokenKind::Caret
                } else {
                    TokenKind::Star
                }
            }
            '/' => TokenKind::Slash,
            '^' => TokenKind::Caret,
            '(' => TokenKind::LParen,
            ')' => TokenKind::RParen,
            ',' => TokenKind::Comma,
            _ => {
                return Err(ParseError {
                    message: format!("Unexpected character '{ch}'"),
                    position: start,
                });
            }
        };
        tokens.push(Token { kind, pos: start });
        idx += 1;
    }

    Ok(tokens)
}

fn is_constant_or_var(ident: &str) -> bool {
    matches!(ident, "z" | "c" | "i" | "j" | "pi" | "e")
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    end_pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn peek_next(&self) -> Option<&Token> {
        self.tokens.get(self.pos + 1)
    }

    fn current_pos(&self) -> usize {
        self.peek().map_or(self.end_pos, |t| t.pos)
    }

    fn can_start_implicit_mul(&self) -> bool {
        matches!(
            self.peek().map(|t| &t.kind),
            Some(TokenKind::Number(_) | TokenKind::Ident(_) | TokenKind::LParen)
        )
    }

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_add_sub()
    }

    fn parse_add_sub(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_mul_div()?;
        while let Some(tok) = self.peek() {
            let op = match tok.kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_mul_div()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek().map(|t| &t.kind) {
                Some(TokenKind::Star) => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = Expr::Binary(BinOp::Mul, Box::new(lhs), Box::new(rhs));
                }
                Some(TokenKind::Slash) => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = Expr::Binary(BinOp::Div, Box::new(lhs), Box::new(rhs));
                }
                _ if self.can_start_implicit_mul() => {
                    let rhs = self.parse_unary()?;
                    lhs = Expr::Binary(BinOp::Mul, Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        match self.peek().map(|t| &t.kind) {
            Some(TokenKind::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(TokenKind::Minus) => {
                self.pos += 1;
                let inner = self.parse_unary()?;
                Ok(Expr::Neg(Box::new(inner)))
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Expr, ParseError> {
        let base = self.parse_primary()?;
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Caret)) {
            self.pos += 1;
            // Right-associative; allows unary signs in exponent (e.g. z^-2)
            let exp = self.parse_unary()?;
            Ok(Expr::Binary(BinOp::Pow, Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        let tok = self.peek().cloned().ok_or_else(|| ParseError {
            message: "Unexpected end of expression".to_owned(),
            position: self.end_pos,
        })?;

        match tok.kind {
            TokenKind::Number(val) => {
                self.pos += 1;
                Ok(Expr::Const(val, 0.0))
            }
            TokenKind::LParen => {
                self.pos += 1;
                let inner = self.parse_expr()?;
                match self.peek() {
                    Some(Token {
                        kind: TokenKind::RParen,
                        ..
                    }) => {
                        self.pos += 1;
                        Ok(inner)
                    }
                    _ => Err(ParseError {
                        message: "Expected closing ')'".to_owned(),
                        position: self.current_pos(),
                    }),
                }
            }
            TokenKind::Ident(ref name) => {
                if !is_constant_or_var(name)
                    && matches!(
                        self.peek_next().map(|t| &t.kind),
                        Some(TokenKind::LParen)
                    )
                {
                    let fn_name = name.clone();
                    let fn_pos = tok.pos;
                    self.pos += 2; // consume ident and '('

                    if fn_name == "pow" {
                        let base = self.parse_expr()?;
                        match self.peek() {
                            Some(Token {
                                kind: TokenKind::Comma,
                                ..
                            }) => {
                                self.pos += 1;
                            }
                            _ => {
                                return Err(ParseError {
                                    message: "Expected ',' in pow(a, b)".to_owned(),
                                    position: self.current_pos(),
                                });
                            }
                        }
                        let exp = self.parse_expr()?;
                        match self.peek() {
                            Some(Token {
                                kind: TokenKind::RParen,
                                ..
                            }) => {
                                self.pos += 1;
                                return Ok(Expr::Binary(BinOp::Pow, Box::new(base), Box::new(exp)));
                            }
                            _ => {
                                return Err(ParseError {
                                    message: "Expected closing ')' after pow arguments".to_owned(),
                                    position: self.current_pos(),
                                });
                            }
                        }
                    }

                    let func = match fn_name.as_str() {
                        "sin" => FuncName::Sin,
                        "cos" => FuncName::Cos,
                        "tan" => FuncName::Tan,
                        "asin" => FuncName::Asin,
                        "acos" => FuncName::Acos,
                        "atan" => FuncName::Atan,
                        "sinh" => FuncName::Sinh,
                        "cosh" => FuncName::Cosh,
                        "tanh" => FuncName::Tanh,
                        "asinh" => FuncName::Asinh,
                        "acosh" => FuncName::Acosh,
                        "atanh" => FuncName::Atanh,
                        "exp" => FuncName::Exp,
                        "ln" | "log" => FuncName::Ln,
                        "sqrt" => FuncName::Sqrt,
                        _ => {
                            return Err(ParseError {
                                message: format!("Unknown function '{fn_name}'"),
                                position: fn_pos,
                            });
                        }
                    };

                    let arg = self.parse_expr()?;
                    match self.peek() {
                        Some(Token {
                            kind: TokenKind::RParen,
                            ..
                        }) => {
                            self.pos += 1;
                            Ok(Expr::Func(func, Box::new(arg)))
                        }
                        _ => Err(ParseError {
                            message: format!("Expected closing ')' after {fn_name}(...)"),
                            position: self.current_pos(),
                        }),
                    }
                } else {
                    self.pos += 1;
                    match name.as_str() {
                        "z" => Ok(Expr::VarZ),
                        "c" => Ok(Expr::VarC),
                        "i" | "j" => Ok(Expr::Const(0.0, 1.0)),
                        "pi" => Ok(Expr::Const(std::f64::consts::PI, 0.0)),
                        "e" => Ok(Expr::Const(std::f64::consts::E, 0.0)),
                        other => Err(ParseError {
                            message: format!("Unknown identifier '{other}'"),
                            position: tok.pos,
                        }),
                    }
                }
            }
            _ => Err(ParseError {
                message: "Expected number, variable 'z', or function".to_owned(),
                position: tok.pos,
            }),
        }
    }
}

/// Parses a complex function expression such as `z^3 - 1` or `sin(exp(z)) - 1`.
pub fn parse_expr(input: &str) -> Result<Expr, ParseError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(ParseError {
            message: "Function cannot be empty".to_owned(),
            position: 0,
        });
    }

    let tokens = tokenize(input)?;
    if tokens.is_empty() {
        return Err(ParseError {
            message: "Function cannot be empty".to_owned(),
            position: 0,
        });
    }

    let mut parser = Parser {
        tokens,
        pos: 0,
        end_pos: input.len(),
    };
    let expr = parser.parse_expr()?;

    if let Some(extra) = parser.peek() {
        return Err(ParseError {
            message: format!("Unexpected token '{:?}'", extra.kind),
            position: extra.pos,
        });
    }

    Ok(expr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_polynomial_with_implicit_mul() {
        let expr = parse_expr("2z^3 - 3z").unwrap();
        assert_eq!(
            expr,
            Expr::Binary(
                BinOp::Sub,
                Box::new(Expr::Binary(
                    BinOp::Mul,
                    Box::new(Expr::Const(2.0, 0.0)),
                    Box::new(Expr::Binary(
                        BinOp::Pow,
                        Box::new(Expr::VarZ),
                        Box::new(Expr::Const(3.0, 0.0)),
                    )),
                )),
                Box::new(Expr::Binary(
                    BinOp::Mul,
                    Box::new(Expr::Const(3.0, 0.0)),
                    Box::new(Expr::VarZ),
                )),
            )
        );
    }

    #[test]
    fn parses_nested_trig_exp() {
        let expr = parse_expr("sin(exp(z)) + cos(z^2) - 1").unwrap();
        matches!(expr, Expr::Binary(BinOp::Sub, _, _));
    }

    #[test]
    fn unary_minus_binds_looser_than_power() {
        let expr = parse_expr("-z^2").unwrap();
        assert_eq!(
            expr,
            Expr::Neg(Box::new(Expr::Binary(
                BinOp::Pow,
                Box::new(Expr::VarZ),
                Box::new(Expr::Const(2.0, 0.0)),
            )))
        );
    }

    #[test]
    fn rejects_unknown_function() {
        let err = parse_expr("foo(z)").unwrap_err();
        assert!(err.message.contains("Unknown function"));
    }

    #[test]
    fn parses_param_c_and_inverse_trig() {
        let expr = parse_expr("asin(z) + atanh(z) - c").unwrap();
        assert!(matches!(expr, Expr::Binary(BinOp::Sub, _, _)));
    }
}
