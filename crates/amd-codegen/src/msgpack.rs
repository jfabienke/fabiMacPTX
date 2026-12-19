// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency MessagePack encoder and independent bounded decoder for AMDHSA metadata 1.2.

use std::fmt;

/// Typed MessagePack value subset needed by AMDHSA metadata notes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MpValue {
    Bool(bool),
    UInt(u64),
    Str(String),
    Array(Vec<MpValue>),
    Map(Vec<(MpValue, MpValue)>),
}

impl MpValue {
    /// Looks up a string key in a MessagePack map.
    #[must_use]
    pub fn map_get(&self, key: &str) -> Option<&Self> {
        let Self::Map(entries) = self else {
            return None;
        };
        entries.iter().find_map(|(k, v)| match k {
            Self::Str(s) if s == key => Some(v),
            _ => None,
        })
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(v) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

/// Errors encountered while decoding MessagePack bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MpError {
    UnexpectedEof { offset: usize },
    UnsupportedTag { offset: usize, tag: u8 },
    InvalidUtf8 { offset: usize },
    TrailingBytes { offset: usize, remaining: usize },
}

impl fmt::Display for MpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof { offset } => {
                write!(f, "messagepack EOF at byte {offset}")
            }
            Self::UnsupportedTag { offset, tag } => {
                write!(f, "unsupported messagepack tag {tag:#04x} at byte {offset}")
            }
            Self::InvalidUtf8 { offset } => {
                write!(f, "invalid UTF-8 string in messagepack at byte {offset}")
            }
            Self::TrailingBytes { offset, remaining } => {
                write!(
                    f,
                    "{remaining} trailing bytes after messagepack root at byte {offset}"
                )
            }
        }
    }
}

impl std::error::Error for MpError {}

/// Encodes a [`MpValue`] in canonical compact MessagePack form.
pub fn encode(val: &MpValue, out: &mut Vec<u8>) {
    match val {
        MpValue::Bool(false) => out.push(0xc2),
        MpValue::Bool(true) => out.push(0xc3),
        MpValue::UInt(v) => {
            if *v <= 0x7f {
                out.push(*v as u8);
            } else if *v <= u64::from(u8::MAX) {
                out.push(0xcc);
                out.push(*v as u8);
            } else if *v <= u64::from(u16::MAX) {
                out.push(0xcd);
                out.extend_from_slice(&(*v as u16).to_be_bytes());
            } else if *v <= u64::from(u32::MAX) {
                out.push(0xce);
                out.extend_from_slice(&(*v as u32).to_be_bytes());
            } else {
                out.push(0xcf);
                out.extend_from_slice(&v.to_be_bytes());
            }
        }
        MpValue::Str(s) => {
            let bytes = s.as_bytes();
            let len = bytes.len();
            if len <= 31 {
                out.push(0xa0 | (len as u8));
            } else if len <= usize::from(u8::MAX) {
                out.push(0xd9);
                out.push(len as u8);
            } else if len <= usize::from(u16::MAX) {
                out.push(0xda);
                out.extend_from_slice(&(len as u16).to_be_bytes());
            } else {
                out.push(0xdb);
                out.extend_from_slice(&(len as u32).to_be_bytes());
            }
            out.extend_from_slice(bytes);
        }
        MpValue::Array(items) => {
            let len = items.len();
            if len <= 15 {
                out.push(0x90 | (len as u8));
            } else if len <= usize::from(u16::MAX) {
                out.push(0xdc);
                out.extend_from_slice(&(len as u16).to_be_bytes());
            } else {
                out.push(0xdd);
                out.extend_from_slice(&(len as u32).to_be_bytes());
            }
            for item in items {
                encode(item, out);
            }
        }
        MpValue::Map(entries) => {
            let len = entries.len();
            if len <= 15 {
                out.push(0x80 | (len as u8));
            } else if len <= usize::from(u16::MAX) {
                out.push(0xde);
                out.extend_from_slice(&(len as u16).to_be_bytes());
            } else {
                out.push(0xdf);
                out.extend_from_slice(&(len as u32).to_be_bytes());
            }
            for (k, v) in entries {
                encode(k, out);
                encode(v, out);
            }
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take_u8(&mut self) -> Result<u8, MpError> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or(MpError::UnexpectedEof { offset: self.pos })?;
        self.pos += 1;
        Ok(b)
    }

    fn take_slice(&mut self, n: usize) -> Result<&'a [u8], MpError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(MpError::UnexpectedEof { offset: self.pos })?;
        if end > self.data.len() {
            return Err(MpError::UnexpectedEof { offset: self.pos });
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn take_u16_be(&mut self) -> Result<u16, MpError> {
        let s = self.take_slice(2)?;
        Ok(u16::from_be_bytes([s[0], s[1]]))
    }

    fn take_u32_be(&mut self) -> Result<u32, MpError> {
        let s = self.take_slice(4)?;
        Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn take_u64_be(&mut self) -> Result<u64, MpError> {
        let s = self.take_slice(8)?;
        Ok(u64::from_be_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_str(&mut self, len: usize) -> Result<MpValue, MpError> {
        let start = self.pos;
        let bytes = self.take_slice(len)?;
        let s = std::str::from_utf8(bytes).map_err(|_| MpError::InvalidUtf8 { offset: start })?;
        Ok(MpValue::Str(s.to_owned()))
    }

    fn read_val(&mut self) -> Result<MpValue, MpError> {
        let start = self.pos;
        let tag = self.take_u8()?;
        match tag {
            0x00..=0x7f => Ok(MpValue::UInt(u64::from(tag))),
            0x80..=0x8f => self.read_map(usize::from(tag & 0x0f)),
            0x90..=0x9f => self.read_array(usize::from(tag & 0x0f)),
            0xa0..=0xbf => self.read_str(usize::from(tag & 0x1f)),
            0xc2 => Ok(MpValue::Bool(false)),
            0xc3 => Ok(MpValue::Bool(true)),
            0xcc => Ok(MpValue::UInt(u64::from(self.take_u8()?))),
            0xcd => Ok(MpValue::UInt(u64::from(self.take_u16_be()?))),
            0xce => Ok(MpValue::UInt(u64::from(self.take_u32_be()?))),
            0xcf => Ok(MpValue::UInt(self.take_u64_be()?)),
            0xd9 => {
                let n = usize::from(self.take_u8()?);
                self.read_str(n)
            }
            0xda => {
                let n = usize::from(self.take_u16_be()?);
                self.read_str(n)
            }
            0xdb => {
                let n = self.take_u32_be()? as usize;
                self.read_str(n)
            }
            0xdc => {
                let n = usize::from(self.take_u16_be()?);
                self.read_array(n)
            }
            0xdd => {
                let n = self.take_u32_be()? as usize;
                self.read_array(n)
            }
            0xde => {
                let n = usize::from(self.take_u16_be()?);
                self.read_map(n)
            }
            0xdf => {
                let n = self.take_u32_be()? as usize;
                self.read_map(n)
            }
            _ => Err(MpError::UnsupportedTag { offset: start, tag }),
        }
    }

    fn read_array(&mut self, len: usize) -> Result<MpValue, MpError> {
        let mut items = Vec::with_capacity(len.min(64));
        for _ in 0..len {
            items.push(self.read_val()?);
        }
        Ok(MpValue::Array(items))
    }

    fn read_map(&mut self, len: usize) -> Result<MpValue, MpError> {
        let mut entries = Vec::with_capacity(len.min(64));
        for _ in 0..len {
            let k = self.read_val()?;
            let v = self.read_val()?;
            entries.push((k, v));
        }
        Ok(MpValue::Map(entries))
    }
}

/// Decodes a complete MessagePack payload and rejects trailing bytes.
///
/// # Errors
/// Returns [`MpError`] on truncation, unsupported tags, invalid UTF-8, or trailing bytes.
pub fn decode_exact(bytes: &[u8]) -> Result<MpValue, MpError> {
    let mut r = Reader {
        data: bytes,
        pos: 0,
    };
    let val = r.read_val()?;
    if r.pos != bytes.len() {
        return Err(MpError::TrailingBytes {
            offset: r.pos,
            remaining: bytes.len() - r.pos,
        });
    }
    Ok(val)
}
