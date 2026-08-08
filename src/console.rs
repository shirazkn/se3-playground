use std::collections::HashMap;
use crate::se3::{self, Mat4};

// (param_names, body_expr_string)
pub type MapDef = (Vec<String>, String);

// ── EvalResult ────────────────────────────────────────────────────────────

pub struct EvalResult {
    pub output:      String,
    pub is_error:    bool,
    pub is_info:     bool,
    pub new_slider:  Option<(String, f32, f32, f32)>,
    pub assignment:  Option<(String, String)>,
    pub deleted:     Option<String>,
    pub cleared:     bool,
    pub new_map:     Option<(String, MapDef)>,
    pub unnamed_mat: Option<Mat4>,
}

impl EvalResult {
    fn err(s: impl Into<String>) -> Self {
        Self { output: s.into(), is_error: true, ..Self::default() }
    }
    fn info(s: impl Into<String>) -> Self {
        Self { output: s.into(), is_info: true, ..Self::default() }
    }
    fn empty() -> Self { Self::default() }
}

impl Default for EvalResult {
    fn default() -> Self {
        Self {
            output: String::new(),
            is_error: false, is_info: false,
            new_slider: None, assignment: None, deleted: None,
            cleared: false, new_map: None, unnamed_mat: None,
        }
    }
}

// ── Tokeniser ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Ident(String),
    Number(f32),
    Plus, Minus, Star, Slash, Caret,
    Equals, LParen, RParen, Comma,
}

fn tokenize(s: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = s.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            ' ' | '\t' => i += 1,
            '+' => { tokens.push(Token::Plus);   i += 1; }
            '-' => { tokens.push(Token::Minus);  i += 1; }
            '*' => { tokens.push(Token::Star);   i += 1; }
            '/' => { tokens.push(Token::Slash);  i += 1; }
            '^' => { tokens.push(Token::Caret);  i += 1; }
            '=' => { tokens.push(Token::Equals); i += 1; }
            '(' => { tokens.push(Token::LParen); i += 1; }
            ')' => { tokens.push(Token::RParen); i += 1; }
            ',' => { tokens.push(Token::Comma);  i += 1; }
            '0'..='9' | '.' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') { i += 1; }
                let ns: String = chars[start..i].iter().collect();
                tokens.push(Token::Number(ns.parse().map_err(|_| format!("bad number: '{}'", ns))?));
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') { i += 1; }
                tokens.push(Token::Ident(chars[start..i].iter().collect()));
            }
            c => return Err(format!("unexpected char: '{}'", c)),
        }
    }
    Ok(tokens)
}

// ── Parser ────────────────────────────────────────────────────────────────

struct Parser<'a> {
    tokens:  &'a [Token],
    pos:     usize,
    env:     &'a HashMap<String, Mat4>,
    scalars: &'a HashMap<String, f32>,
    maps:    &'a HashMap<String, MapDef>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> { self.tokens.get(self.pos) }

    fn consume(&mut self) -> Option<&Token> {
        let t = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(t)
    }

    fn expect_rparen(&mut self) -> Result<(), String> {
        match self.consume() {
            Some(Token::RParen) => Ok(()),
            other => Err(format!("expected ')', got {:?}", other)),
        }
    }

    fn expect_comma(&mut self) -> Result<(), String> {
        match self.consume() {
            Some(Token::Comma) => Ok(()),
            other => Err(format!("expected ',', got {:?}", other)),
        }
    }

    // ── SE(3) expression parser ───────────────────────────────────────────

    // expr = term ('*' term)*
    fn parse_expr(&mut self) -> Result<Mat4, String> {
        let mut result = self.parse_term()?;
        while matches!(self.peek(), Some(Token::Star)) {
            self.consume();
            result = se3::mat4_mul(&result, &self.parse_term()?);
        }
        Ok(result)
    }

    // term = '(' expr ')' | Ident [call]
    fn parse_term(&mut self) -> Result<Mat4, String> {
        match self.peek() {
            Some(Token::LParen) => {
                self.consume();
                let r = self.parse_expr()?;
                self.expect_rparen()?;
                Ok(r)
            }
            Some(Token::Ident(_)) => {
                let name = match self.consume() {
                    Some(Token::Ident(n)) => n.clone(),
                    _ => unreachable!(),
                };
                self.resolve(name)
            }
            other => Err(format!("unexpected token: {:?}", other)),
        }
    }

    fn resolve(&mut self, name: String) -> Result<Mat4, String> {
        if !matches!(self.peek(), Some(Token::LParen)) {
            return match name.as_str() {
                "I" | "id" | "identity" => Ok(se3::identity()),
                other => self.env.get(other).copied()
                    .ok_or_else(|| format!("undefined: '{}'", other)),
            };
        }
        self.consume(); // '('

        // User-defined map: evaluate body with params bound to scalar args
        if let Some((params, body)) = self.maps.get(&name).cloned() {
            let mut args = Vec::new();
            for i in 0..params.len() {
                if i > 0 { self.expect_comma()?; }
                args.push(self.parse_scalar_expr()?);
            }
            self.expect_rparen()?;
            let mut local = self.scalars.iter().map(|(k,v)|(k.clone(),*v)).collect::<HashMap<_,_>>();
            for (p, v) in params.iter().zip(args.iter()) { local.insert(p.clone(), *v); }
            return eval_expr_internal(&body, self.env, &local, self.maps);
        }

        match name.as_str() {
            "Rx" | "rx" => {
                let d = self.parse_scalar_expr()?; self.expect_rparen()?;
                Ok(se3::rot_x(d))
            }
            "Ry" | "ry" => {
                let d = self.parse_scalar_expr()?; self.expect_rparen()?;
                Ok(se3::rot_y(d))
            }
            "Rz" | "rz" => {
                let d = self.parse_scalar_expr()?; self.expect_rparen()?;
                Ok(se3::rot_z(d))
            }
            "T" | "Trans" | "trans" => {
                let x = self.parse_scalar_expr()?; self.expect_comma()?;
                let y = self.parse_scalar_expr()?; self.expect_comma()?;
                let z = self.parse_scalar_expr()?; self.expect_rparen()?;
                Ok(se3::translate(x, y, z))
            }
            "R" | "Ra" | "rot_axis" => {
                let ax = self.parse_scalar_expr()?; self.expect_comma()?;
                let ay = self.parse_scalar_expr()?; self.expect_comma()?;
                let az = self.parse_scalar_expr()?; self.expect_comma()?;
                let d  = self.parse_scalar_expr()?; self.expect_rparen()?;
                Ok(se3::rot_axis(ax, ay, az, d))
            }
            "inv" => {
                let m = self.parse_expr()?; self.expect_rparen()?;
                Ok(se3::se3_inv(&m))
            }
            other => Err(format!("unknown function: '{}'", other)),
        }
    }

    // ── Scalar expression parser ──────────────────────────────────────────
    // All trig functions use radians. Use the constant `deg` (= π/180)
    // for degree-to-radian conversion: sin(t*deg).

    // scalar_expr = scalar_term (('+' | '-') scalar_term)*
    fn parse_scalar_expr(&mut self) -> Result<f32, String> {
        let mut val = self.parse_scalar_term()?;
        loop {
            match self.peek() {
                Some(Token::Plus)  => { self.consume(); val += self.parse_scalar_term()?; }
                Some(Token::Minus) => { self.consume(); val -= self.parse_scalar_term()?; }
                _ => break,
            }
        }
        Ok(val)
    }

    // scalar_term = scalar_power (('*' | '/') scalar_power)*
    fn parse_scalar_term(&mut self) -> Result<f32, String> {
        let mut val = self.parse_scalar_power()?;
        loop {
            match self.peek() {
                Some(Token::Star)  => { self.consume(); val *= self.parse_scalar_power()?; }
                Some(Token::Slash) => {
                    self.consume();
                    let d = self.parse_scalar_power()?;
                    if d == 0.0 { return Err("division by zero".to_string()); }
                    val /= d;
                }
                _ => break,
            }
        }
        Ok(val)
    }

    // scalar_power = scalar_unary ('^' scalar_power)?   [right-associative]
    fn parse_scalar_power(&mut self) -> Result<f32, String> {
        let base = self.parse_scalar_unary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.consume();
            Ok(base.powf(self.parse_scalar_power()?))
        } else {
            Ok(base)
        }
    }

    // scalar_unary = '-' scalar_unary | scalar_atom
    fn parse_scalar_unary(&mut self) -> Result<f32, String> {
        if matches!(self.peek(), Some(Token::Minus)) {
            self.consume();
            Ok(-self.parse_scalar_unary()?)
        } else {
            self.parse_scalar_atom()
        }
    }

    // scalar_atom = Number | '(' scalar_expr ')' | Ident ['(' args ')']
    fn parse_scalar_atom(&mut self) -> Result<f32, String> {
        let tok = self.tokens.get(self.pos).cloned();
        match tok {
            Some(Token::Number(n)) => { self.pos += 1; Ok(n) }
            Some(Token::LParen) => {
                self.pos += 1;
                let v = self.parse_scalar_expr()?;
                self.expect_rparen()?;
                Ok(v)
            }
            Some(Token::Ident(name)) => {
                self.pos += 1;
                // Built-in constants (dimensionless)
                match name.as_str() {
                    "pi"  => return Ok(std::f32::consts::PI),
                    "tau" => return Ok(std::f32::consts::TAU),
                    "e"   => return Ok(std::f32::consts::E),
                    "deg" => return Ok(std::f32::consts::PI / 180.0), // π/180
                    _ => {}
                }
                // Function call?
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.pos += 1; // consume '('
                    let v = match name.as_str() {
                        "sin"   => { let x = self.parse_scalar_expr()?; Ok(x.sin()) }
                        "cos"   => { let x = self.parse_scalar_expr()?; Ok(x.cos()) }
                        "tan"   => { let x = self.parse_scalar_expr()?; Ok(x.tan()) }
                        "asin"  => { let x = self.parse_scalar_expr()?; Ok(x.asin()) }
                        "acos"  => { let x = self.parse_scalar_expr()?; Ok(x.acos()) }
                        "atan"  => { let x = self.parse_scalar_expr()?; Ok(x.atan()) }
                        "atan2" => {
                            let y = self.parse_scalar_expr()?; self.expect_comma()?;
                            let x = self.parse_scalar_expr()?;
                            Ok(y.atan2(x))
                        }
                        "sqrt"  => { let x = self.parse_scalar_expr()?; Ok(x.sqrt()) }
                        "abs"   => { let x = self.parse_scalar_expr()?; Ok(x.abs()) }
                        "ln"    => { let x = self.parse_scalar_expr()?; Ok(x.ln()) }
                        "log"   => { let x = self.parse_scalar_expr()?; Ok(x.log10()) }
                        "exp"   => { let x = self.parse_scalar_expr()?; Ok(x.exp()) }
                        "floor" => { let x = self.parse_scalar_expr()?; Ok(x.floor()) }
                        "ceil"  => { let x = self.parse_scalar_expr()?; Ok(x.ceil()) }
                        "round" => { let x = self.parse_scalar_expr()?; Ok(x.round()) }
                        "sign"  => { let x = self.parse_scalar_expr()?; Ok(x.signum()) }
                        "min"   => {
                            let a = self.parse_scalar_expr()?; self.expect_comma()?;
                            let b = self.parse_scalar_expr()?; Ok(a.min(b))
                        }
                        "max"   => {
                            let a = self.parse_scalar_expr()?; self.expect_comma()?;
                            let b = self.parse_scalar_expr()?; Ok(a.max(b))
                        }
                        "clamp" => {
                            let x = self.parse_scalar_expr()?; self.expect_comma()?;
                            let lo = self.parse_scalar_expr()?; self.expect_comma()?;
                            let hi = self.parse_scalar_expr()?; Ok(x.clamp(lo, hi))
                        }
                        other => Err(format!("unknown function: '{}'", other)),
                    }?;
                    self.expect_rparen()?;
                    Ok(v)
                } else {
                    // Scalar variable
                    self.scalars.get(&name).copied()
                        .ok_or_else(|| format!("'{}' is not defined as a scalar", name))
                }
            }
            other => Err(format!("expected a number or scalar expression, got {:?}", other)),
        }
    }
}

// ── Slider helpers ────────────────────────────────────────────────────────

// Parse a constant number (optional leading minus) at `pos`, return (value, next_pos)
fn token_number(tokens: &[Token], pos: usize) -> Option<(f32, usize)> {
    match tokens.get(pos) {
        Some(Token::Number(n)) => Some((*n, pos + 1)),
        Some(Token::Minus) => match tokens.get(pos + 1) {
            Some(Token::Number(n)) => Some((-n, pos + 2)),
            _ => None,
        },
        _ => None,
    }
}

// NAME = interval(a, b)  or  NAME = interval(a, b, init)
fn try_parse_slider(tokens: &[Token]) -> Option<(String, f32, f32, f32)> {
    let name = match tokens.first() { Some(Token::Ident(n)) => n.clone(), _ => return None };
    if !matches!(tokens.get(1), Some(Token::Equals)) { return None; }
    if !matches!(tokens.get(2), Some(Token::Ident(s)) if s == "interval") { return None; }
    if !matches!(tokens.get(3), Some(Token::LParen)) { return None; }

    let (a, p1) = token_number(tokens, 4)?;
    if !matches!(tokens.get(p1), Some(Token::Comma)) { return None; }
    let (b, p2) = token_number(tokens, p1 + 1)?;
    let (min, max) = if a <= b { (a, b) } else { (b, a) };

    if matches!(tokens.get(p2), Some(Token::RParen)) && tokens.len() == p2 + 1 {
        return Some((name, min, max, (min + max) / 2.0));
    }
    if matches!(tokens.get(p2), Some(Token::Comma)) {
        let (init, p3) = token_number(tokens, p2 + 1)?;
        if matches!(tokens.get(p3), Some(Token::RParen)) && tokens.len() == p3 + 1 {
            return Some((name, min, max, init.clamp(min, max)));
        }
    }
    None
}

// NAME = NUMBER  (direct scalar assignment)
fn try_parse_scalar_assign(tokens: &[Token]) -> Option<(String, f32)> {
    let name = match tokens.first() { Some(Token::Ident(n)) => n.clone(), _ => return None };
    if !matches!(tokens.get(1), Some(Token::Equals)) { return None; }
    let (val, end) = token_number(tokens, 2)?;
    if end != tokens.len() { return None; }
    Some((name, val))
}

// def NAME(p1, p2, ...) = body
fn try_parse_map_def(tokens: &[Token], full_cmd: &str) -> Option<EvalResult> {
    // tokens here are everything AFTER 'def'
    let name = match tokens.first() { Some(Token::Ident(n)) => n.clone(), _ => return None };
    if !matches!(tokens.get(1), Some(Token::LParen)) { return None; }

    let mut params = Vec::new();
    let mut pos = 2;
    loop {
        match tokens.get(pos) {
            Some(Token::RParen) => { pos += 1; break; }
            Some(Token::Ident(p)) => { params.push(p.clone()); pos += 1; }
            _ => return None,
        }
        match tokens.get(pos) {
            Some(Token::Comma)  => { pos += 1; }
            Some(Token::RParen) => { pos += 1; break; }
            _ => return None,
        }
    }
    if !matches!(tokens.get(pos), Some(Token::Equals)) { return None; }

    // Body: everything after the first '=' in the original command
    let body = full_cmd.trim()
        .trim_start_matches("def").trim()
        .splitn(2, '=').nth(1)?.trim().to_string();
    if body.is_empty() { return None; }

    let sig = if params.is_empty() {
        format!("{} → SE(3)", name)
    } else {
        format!("{}({}) → SE(3)", name, params.join(", "))
    };
    Some(EvalResult {
        output: sig,
        is_info: true,
        new_map: Some((name, (params, body))),
        ..Default::default()
    })
}

// ── Help ──────────────────────────────────────────────────────────────────

const HELP: &str = "\
Constructors:
  Rx(θ)  Ry(θ)  Rz(θ)       rotation by θ degrees
  T(x, y, z)                 translation
  R(ax, ay, az, θ)           axis-angle rotation
  I                           identity

Composition & inverse:
  A * B                       group product (right-to-left)
  inv(A)                      group inverse

Variables & scalars:
  A = Rx(45)                  bind frame A
  t = interval(-180, 180)     scalar parameter with slider  [t ∈ ℝ]
  t = interval(-180, 180, 0)  with initial value
  t = 45                      set scalar directly
  del A                       remove A
  vars                        list all bindings
  clear                       clear workspace

User-defined maps  (f : ℝⁿ → SE(3)):
  def f(x) = Rx(x) * T(1,0,0)
  def g(a,b) = Rz(a) * T(0,0,b)
  A = f(t)                    call a map

Scalar arithmetic:
  +  -  *  /  ^               operators (^ = power)
  pi  tau  e  deg             constants  (deg = π/180)
  sin  cos  tan               trig (radians); use deg for conversion
  asin  acos  atan  atan2
  sqrt  abs  exp  ln  log
  floor  ceil  round  sign  min  max  clamp

Notes:
  Prefix name with _ to hide frame from viewer  (_tmp = Rx(t))
  Axes: X = red · Y = green · Z = blue";

// ── eval_expr_internal ────────────────────────────────────────────────────

fn eval_expr_internal(
    expr:    &str,
    env:     &HashMap<String, Mat4>,
    scalars: &HashMap<String, f32>,
    maps:    &HashMap<String, MapDef>,
) -> Result<Mat4, String> {
    let tokens = tokenize(expr)?;
    if tokens.is_empty() { return Err("empty expression".to_string()); }
    let mut p = Parser { tokens: &tokens, pos: 0, env, scalars, maps };
    let result = p.parse_expr()?;
    if p.pos != tokens.len() {
        return Err(format!("unexpected token {:?} (missing '*'?)", p.tokens.get(p.pos)));
    }
    Ok(result)
}

// ── Public API ────────────────────────────────────────────────────────────

pub fn eval_expr(
    expr:    &str,
    env:     &HashMap<String, Mat4>,
    scalars: &HashMap<String, f32>,
    maps:    &HashMap<String, MapDef>,
) -> Result<Mat4, String> {
    eval_expr_internal(expr, env, scalars, maps)
}

pub fn eval(
    cmd:     &str,
    poses:   &mut HashMap<String, Mat4>,
    scalars: &mut HashMap<String, f32>,
    maps:    &mut HashMap<String, MapDef>,
) -> EvalResult {
    let cmd = cmd.trim();

    match cmd.to_ascii_lowercase().as_str() {
        "help" | "?" => return EvalResult::info(HELP),
        "clear" | "reset" => {
            poses.clear(); scalars.clear(); maps.clear();
            return EvalResult { output: "Workspace cleared.".into(), is_info: true, cleared: true, ..Default::default() };
        }
        "vars" | "ls" => {
            let mut keys: Vec<_> = poses.keys()
                .chain(scalars.keys())
                .cloned()
                .collect();
            let map_keys: Vec<_> = maps.keys()
                .map(|k| format!("{}(…)", k))
                .collect();
            keys.sort(); keys.dedup();
            let mut all = keys;
            all.extend(map_keys);
            all.sort();
            return if all.is_empty() {
                EvalResult::info("No variables defined.")
            } else {
                EvalResult::info(all.join("  "))
            };
        }
        "" => return EvalResult::empty(),
        _ => {}
    }

    // del / rm
    if let Some(rest) = cmd.strip_prefix("del ").or_else(|| cmd.strip_prefix("rm ")) {
        let name = rest.trim().to_string();
        let had_pose   = poses.remove(&name).is_some();
        let had_scalar = scalars.remove(&name).is_some();
        let had_map    = maps.remove(&name).is_some();
        return if had_pose || had_scalar || had_map {
            EvalResult { output: format!("Removed '{}'.", name), is_info: true,
                         deleted: Some(name), ..Default::default() }
        } else {
            EvalResult::err(format!("'{}' not defined.", name))
        };
    }

    let tokens = match tokenize(cmd) {
        Ok(t) => t,
        Err(e) => return EvalResult::err(format!("Syntax error: {}", e)),
    };
    if tokens.is_empty() { return EvalResult::empty(); }

    // def NAME(params) = body
    if matches!(tokens.first(), Some(Token::Ident(n)) if n == "def") {
        return match try_parse_map_def(&tokens[1..], cmd) {
            Some(r) => r,
            None    => EvalResult::err("Syntax: def f(x, ...) = expr"),
        };
    }

    // NAME = interval(a, b[, init])
    if let Some((name, min, max, init)) = try_parse_slider(&tokens) {
        return EvalResult {
            output: format!("{} ∈ [{}, {}]", name, min, max),
            is_info: true,
            new_slider: Some((name, min, max, init)),
            ..Default::default()
        };
    }

    // NAME = NUMBER
    if let Some((name, val)) = try_parse_scalar_assign(&tokens) {
        scalars.insert(name.clone(), val);
        return EvalResult {
            output: format!("{} = {}", name, val),
            is_info: true,
            ..Default::default()
        };
    }

    // Detect assignment: IDENT '=' expr
    let (assign_name, expr_tokens): (Option<String>, &[Token]) =
        if tokens.len() >= 2
            && matches!(&tokens[0], Token::Ident(_))
            && matches!(&tokens[1], Token::Equals)
        {
            match &tokens[0] {
                Token::Ident(n) => (Some(n.clone()), &tokens[2..]),
                _ => unreachable!(),
            }
        } else {
            (None, tokens.as_slice())
        };

    // Try scalar expression first (e.g. _Y = atan2(a, b) or bare atan2(a, b))
    {
        let mut sp = Parser { tokens: expr_tokens, pos: 0, env: poses, scalars, maps };
        if let Ok(val) = sp.parse_scalar_expr() {
            if sp.pos == expr_tokens.len() {
                if let Some(ref name) = assign_name {
                    scalars.insert(name.clone(), val);
                    return EvalResult {
                        output: format!("{} = {}", name, val),
                        is_info: true,
                        ..Default::default()
                    };
                } else {
                    // Bare scalar expression: just print the value
                    return EvalResult {
                        output: format!("{}", val),
                        is_info: true,
                        ..Default::default()
                    };
                }
            }
        }
    }

    let (result, consumed) = {
        let mut p = Parser { tokens: expr_tokens, pos: 0, env: poses, scalars, maps };
        let r = p.parse_expr();
        (r, p.pos)
    };

    match result {
        Ok(mat) => {
            if consumed != expr_tokens.len() {
                return EvalResult::err(format!(
                    "Error: unexpected token {:?} (missing '*'?)",
                    expr_tokens.get(consumed)
                ));
            }
            let assignment = if let Some(ref name) = assign_name {
                poses.insert(name.clone(), mat);
                let expr_src = cmd.find('=')
                    .map(|i| cmd[i+1..].trim().to_string())
                    .unwrap_or_default();
                Some((name.clone(), expr_src))
            } else {
                None
            };
            let unnamed_mat = if assignment.is_none() { Some(mat) } else { None };
            EvalResult { output: se3::display(&mat), assignment, unnamed_mat, ..Default::default() }
        }
        Err(e) => EvalResult::err(format!("Error: {}", e)),
    }
}
