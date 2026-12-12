// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency JSON parser and compact single-line emitter for `fabimacptx`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Null,
    Bool(bool),
    Num(Number),
    Str(String),
    Arr(Vec<Val>),
    Obj(BTreeMap<String, Val>),
}

impl Val {
    pub fn as_obj(&self) -> Result<&BTreeMap<String, Val>, String> {
        match self {
            Self::Obj(m) => Ok(m),
            _ => Err("expected JSON object".to_owned()),
        }
    }

    pub fn as_arr(&self) -> Result<&[Val], String> {
        match self {
            Self::Arr(a) => Ok(a),
            _ => Err("expected JSON array".to_owned()),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::Str(s) => Ok(s),
            _ => Err("expected JSON string".to_owned()),
        }
    }

    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            Self::Num(Number::Unsigned(u)) => Ok(*u as f64),
            Self::Num(Number::Signed(i)) => Ok(*i as f64),
            Self::Num(Number::Float(f)) => Ok(*f),
            _ => Err("expected JSON number".to_owned()),
        }
    }

    pub fn as_u64(&self) -> Result<u64, String> {
        match self {
            Self::Num(Number::Unsigned(u)) => Ok(*u),
            Self::Num(Number::Signed(i)) => {
                u64::try_from(*i).map_err(|_| format!("expected non-negative integer, got {i}"))
            }
            Self::Num(Number::Float(n)) => {
                if !n.is_finite()
                    || *n < 0.0
                    || n.fract() != 0.0
                    || *n >= 18_446_744_073_709_551_616.0
                {
                    return Err(format!("expected non-negative u64 integer, got {n}"));
                }
                Ok(*n as u64)
            }
            _ => Err("expected JSON number".to_owned()),
        }
    }

    pub fn as_u32(&self) -> Result<u32, String> {
        u32::try_from(self.as_u64()?).map_err(|_| "integer exceeds u32".to_owned())
    }

    pub fn as_i32(&self) -> Result<i32, String> {
        match self {
            Self::Num(Number::Unsigned(u)) => {
                i32::try_from(*u).map_err(|_| format!("integer {u} exceeds i32"))
            }
            Self::Num(Number::Signed(i)) => {
                i32::try_from(*i).map_err(|_| format!("integer {i} exceeds i32"))
            }
            Self::Num(Number::Float(n)) => {
                if !n.is_finite()
                    || n.fract() != 0.0
                    || *n < f64::from(i32::MIN)
                    || *n > f64::from(i32::MAX)
                {
                    return Err(format!("expected i32, got {n}"));
                }
                Ok(*n as i32)
            }
            _ => Err("expected JSON number".to_owned()),
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self
            .bytes
            .get(self.pos)
            .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Result<u8, String> {
        let b = self
            .peek()
            .ok_or_else(|| format!("unexpected EOF at byte {}", self.pos))?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_val(&mut self) -> Result<Val, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(Val::Str),
            Some(b't') => self.expect_lit(b"true", Val::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", Val::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", Val::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            Some(c) => Err(format!(
                "unexpected char '{}' at byte {}",
                char::from(c),
                self.pos
            )),
            None => Err("unexpected EOF".to_owned()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: Val) -> Result<Val, String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at byte {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.next()? != b'"' {
            return Err("expected '\"'".to_owned());
        }
        let mut out = String::new();
        loop {
            let b = self.next()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => return Err(format!("unsupported escape \\{}", char::from(esc))),
                    }
                }
                _ => out.push(char::from(b)),
            }
        }
    }

    fn parse_num(&mut self) -> Result<Val, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self
            .peek()
            .is_some_and(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
        {
            self.pos += 1;
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid utf8 in number".to_owned())?;
        let is_float = slice.contains(['.', 'e', 'E']);
        if !is_float {
            if slice.starts_with('-') {
                if let Ok(i) = slice.parse::<i64>() {
                    return Ok(Val::Num(Number::Signed(i)));
                }
            } else if let Ok(u) = slice.parse::<u64>() {
                return Ok(Val::Num(Number::Unsigned(u)));
            }
        }
        let n: f64 = slice
            .parse()
            .map_err(|_| format!("invalid number `{slice}` at byte {start}"))?;
        Ok(Val::Num(Number::Float(n)))
    }

    fn parse_arr(&mut self) -> Result<Val, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Val::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.next()? {
                b',' => {}
                b']' => return Ok(Val::Arr(items)),
                c => return Err(format!("expected ',' or ']', got '{}'", char::from(c))),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<Val, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Val::Obj(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.next()? != b':' {
                return Err(format!("expected ':' after key `{k}`"));
            }
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            match self.next()? {
                b',' => {}
                b'}' => return Ok(Val::Obj(map)),
                c => return Err(format!("expected ',' or '}}', got '{}'", char::from(c))),
            }
        }
    }
}

pub fn parse(input: &str) -> Result<Val, String> {
    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = p.parse_val()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing JSON bytes at offset {}", p.pos));
    }
    Ok(val)
}

pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}
