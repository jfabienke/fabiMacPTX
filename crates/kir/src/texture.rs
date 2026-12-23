// SPDX-License-Identifier: MIT OR Apache-2.0
//! Buffer-backed RGBA sampler. Dimensions and flags occupy four words,
//! followed by tightly packed RGBA32 texels in x-major order.
use crate::interp::FloatMode;
use crate::ir::{Alu, Float, Sample, Scalar};
use crate::{Error, error, softfloat};

pub const NORMALIZED: u32 = 1;
pub const LINEAR: u32 = 2;
pub const UINT: u32 = 4;
pub const MIP_TAG: u32 = 0x4b4d0001;
const TAG: u32 = 0x4b540000;

/// Validate and encode a texture header. The sampler uses clamp-to-edge
/// addressing, one level and one to three dimensions.
pub fn header(shape: &[u32], flags: u32, channels: usize) -> Result<[u32; 4], Error> {
    if !(1..=3).contains(&shape.len())
        || shape.iter().any(|&n| n == 0 || n > 1 << 24)
        || flags & !(NORMALIZED | LINEAR | UINT) != 0
        || flags & (LINEAR | UINT) == LINEAR | UINT
    {
        return Err(error(
            "invalid texture extent, channel type or sampler mode",
        ));
    }
    let count = shape
        .iter()
        .try_fold(4usize, |n, &m| n.checked_mul(m as usize));
    if count != Some(channels) || channels > 0x3fff_fffc {
        return Err(error(
            "texture needs four channels per texel and a 32-bit byte extent",
        ));
    }
    let mut result = [1, 1, 1, TAG | (shape.len() as u32) << 8 | flags];
    result[..shape.len()].copy_from_slice(shape);
    Ok(result)
}

pub(crate) fn sample(
    kind: Sample,
    data: &[u8],
    coords: [u32; 3],
    mode: FloatMode,
) -> Result<[u32; 4], Error> {
    let bytes = data
        .first_chunk::<16>()
        .ok_or_else(|| error("unbound texture descriptor"))?;
    let h: [u32; 4] =
        std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|j| bytes[4 * i + j])));
    if kind == Sample::Level2 {
        let level = f32::from_bits(coords[2]);
        if !level.is_finite() || h[3] != MIP_TAG || !(1..=25).contains(&h[0]) {
            return Err(error("invalid mipmap or level"));
        }
        let slot = 16 + 4 * ((level + 0.5) as usize).min(h[0] as usize - 1);
        let offset = data
            .get(slot..slot + 4)
            .ok_or_else(|| error("truncated mipmap table"))?;
        let start =
            u32::from_le_bytes(offset.try_into().map_err(|_| error("mipmap offset"))?) as usize;
        if !start.is_multiple_of(4) || start < 16 + 4 * h[0] as usize {
            return Err(error("invalid mipmap offset"));
        }
        let level = data
            .get(start..)
            .ok_or_else(|| error("unbound mipmap level"))?;
        return sample(Sample::Float2, level, coords, mode);
    }
    let fp = footprint(kind, h, data.len(), coords, mode)?;
    let alu = |op, a: f32, b: f32| {
        let args = [u64::from(a.to_bits()), u64::from(b.to_bits())];
        let value = match mode {
            FloatMode::G13 => softfloat::g13_arithmetic(Scalar::F32, op, &args, Float::default()),
            FloatMode::Ptx => softfloat::arithmetic(Scalar::F32, op, &args, Float::default()),
        };
        f32::from_bits(value as u32)
    };
    let mut pixels = [[0; 4]; 8];
    let mut taps = fp.taps;
    for (pixel, &base) in pixels.iter_mut().zip(&fp.offsets).take(taps) {
        for (c, word) in pixel.iter_mut().enumerate() {
            let p = base + 4 * c;
            *word = u32::from_le_bytes(std::array::from_fn(|i| data[p + i]));
        }
    }
    for t in fp.weights.into_iter().take(kind.filtered_axes()) {
        taps /= 2;
        for i in 0..taps {
            for c in 0..4 {
                let a = f32::from_bits(pixels[2 * i][c]);
                let b = f32::from_bits(pixels[2 * i + 1][c]);
                let left = alu(Alu::Mul, a, alu(Alu::Sub, 1., t));
                let right = alu(Alu::Mul, b, t);
                pixels[i][c] = alu(Alu::Add, left, right).to_bits();
            }
        }
    }
    Ok(pixels[0])
}

/// Byte offsets in corner order, followed by linear interpolation in axis order.
/// Only the first `taps` offsets are valid.
pub struct Footprint {
    pub offsets: [usize; 8],
    pub taps: usize,
    pub weights: [f32; 3],
}

/// Resolve one level of a texture without consulting its pixel data.
pub fn footprint(
    kind: Sample,
    h: [u32; 4],
    len: usize,
    coords: [u32; 3],
    mode: FloatMode,
) -> Result<Footprint, Error> {
    if kind == Sample::Level2 {
        return Err(error("resolve mipmap level first"));
    }
    let dims = kind.dimensions();
    let flags = h[3] & 255;
    let count = h[..dims]
        .iter()
        .try_fold(4usize, |n, &m| n.checked_mul(m as usize))
        .ok_or_else(|| error("texture size overflow"))?;
    if h != header(&h[..dims], flags, count)?
        || len < 16
        || count > (len - 16) / 4
        || (flags & UINT != 0) != kind.integer_channels()
        || kind.integer_coordinates() && flags & (NORMALIZED | LINEAR) != 0
    {
        return Err(error("texture binding and sample operation disagree"));
    }
    let alu = |op, a: f32, b: f32| {
        let args = [u64::from(a.to_bits()), u64::from(b.to_bits())];
        let value = match mode {
            FloatMode::G13 => softfloat::g13_arithmetic(Scalar::F32, op, &args, Float::default()),
            FloatMode::Ptx => softfloat::arithmetic(Scalar::F32, op, &args, Float::default()),
        };
        f32::from_bits(value as u32)
    };
    if kind == Sample::Cube {
        let [x, y, z] = coords.map(f32::from_bits);
        let m = x.abs().max(y.abs()).max(z.abs());
        if ![x, y, z].iter().all(|v| v.is_finite())
            || m == 0.
            || h[0] != h[1]
            || h[2] != 6
            || flags & NORMALIZED == 0
        {
            return Err(error(
                "cube requires a finite nonzero direction and six normalized square faces",
            ));
        }
        let (u, v, layer) = if m == x.abs() {
            if x < 0. { (z, -y, 1) } else { (-z, -y, 0) }
        } else if m == y.abs() {
            if y < 0. { (x, -z, 3) } else { (x, z, 2) }
        } else if z < 0. {
            (-x, -y, 5)
        } else {
            (x, -y, 4)
        };
        let coord = |a| alu(Alu::Mul, alu(Alu::Add, alu(Alu::Div, a, m), 1.), 0.5).to_bits();
        return footprint(Sample::Layered2, h, len, [coord(u), coord(v), layer], mode);
    }
    let linear = flags & LINEAR != 0;
    let mut low = [0usize; 3];
    let mut weights = [0.0; 3];
    for axis in 0..dims {
        let last = h[axis] - 1;
        if kind.integer_coordinates() || axis >= kind.filtered_axes() {
            low[axis] = (coords[axis] as i32).clamp(0, last as i32) as usize;
            continue;
        }
        let mut x = f32::from_bits(coords[axis]);
        if !x.is_finite() {
            return Err(error("nonfinite texture coordinate"));
        }
        if flags & NORMALIZED != 0 {
            x = alu(Alu::Mul, x, h[axis] as f32);
        }
        if linear {
            x = alu(Alu::Add, x, -0.5);
        }
        x = x.clamp(0.0, last as f32);
        low[axis] = x as usize;
        weights[axis] = alu(Alu::Sub, x, low[axis] as f32);
    }
    let mut offsets = [0; 8];
    let taps = if linear { 1 << kind.filtered_axes() } else { 1 };
    for (corner, offset) in offsets.iter_mut().take(taps).enumerate() {
        let mut index = 0;
        for axis in (0..dims).rev() {
            let n = h[axis] as usize;
            index = index * n + (low[axis] + ((corner >> axis) & 1)).min(n - 1);
        }
        *offset = 16 + index * 16;
    }
    Ok(Footprint {
        offsets,
        taps,
        weights,
    })
}

/// Surface dimensions count bytes per row, rows per plane, and planes.
pub const SURFACE_TAG: u32 = 0x4b53_0001;
pub fn surface_header(shape: &[u32], bytes: usize) -> Result<[u32; 4], Error> {
    if !(1..=3).contains(&shape.len())
        || shape.contains(&0)
        || shape
            .iter()
            .try_fold(1usize, |x, &v| x.checked_mul(v as usize))
            != Some(bytes)
        || bytes > u32::MAX as usize - 16
    {
        return Err(error("invalid surface dimensions or payload length"));
    }
    let mut h = [1, 1, 1, SURFACE_TAG];
    h[..shape.len()].copy_from_slice(shape);
    Ok(h)
}

pub(crate) fn surface_offset(data: &[u8], x: u32, y: u32, z: u32, bytes: u8) -> Result<u32, Error> {
    let header = data
        .first_chunk::<16>()
        .ok_or_else(|| error("unbound surface"))?;
    let [width, height, depth, tag] = header
        .as_chunks::<4>()
        .0
        .first_chunk::<4>()
        .ok_or_else(|| error("invalid header"))?
        .map(u32::from_le_bytes);
    surface_address([width, height, depth, tag], data.len(), [x, y, z], bytes)
}

/// Check a byte-addressed surface access using only its descriptor.
pub fn surface_address(
    [width, height, depth, tag]: [u32; 4],
    len: usize,
    [x, y, z]: [u32; 3],
    bytes: u8,
) -> Result<u32, Error> {
    let n = u32::from(bytes);
    let size = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .ok_or_else(|| error("surface too large"))?;
    if tag != SURFACE_TAG
        || size > u32::MAX - 16
        || n == 0
        || len < 16
        || size as usize > len - 16
        || x.checked_add(n).is_none_or(|end| end > width)
        || y >= height
        || z >= depth
        || !(width | x).is_multiple_of(n)
    {
        return Err(error("surface access trap"));
    }
    Ok(16 + (z * height + y) * width + x)
}
