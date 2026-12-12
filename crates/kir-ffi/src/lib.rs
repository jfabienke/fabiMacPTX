//! Experimental C interface for typed f32 maps over x, y and a scalar alpha.
//! Handle IDs are thread-local and never dereferenced as foreign pointers.
use kir::builder::{Index, ReadWrite, Value, View};
use kir_runtime::{Argument, Device, Executable, FloatMode, KernelBuilder, Target, launch_1d};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

struct Map {
    device: Device,
    builder: Option<KernelBuilder>,
    values: Vec<Value<f32>>,
    index: Index,
    y: View<f32, ReadWrite>,
    executable: Option<Executable>,
}

thread_local! {
    static MAPS:RefCell<HashMap<u64,Map>>=RefCell::new(HashMap::new());
}

fn with_map(id: u64, action: impl FnOnce(&mut Map) -> Option<u32>) -> u32 {
    MAPS.with(|maps| {
        maps.borrow_mut()
            .get_mut(&id)
            .and_then(action)
            .unwrap_or_default()
    })
}

/// Select 0 for CPU (G13 numerical mode), 1 for differential G13 simulation.
#[unsafe(no_mangle)]
pub extern "C" fn kir_map_new(target: u32) -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let device = Device::new(match target {
        0 => Target::Cpu(FloatMode::G13),
        1 => Target::G13Simulator,
        _ => return 0,
    });
    let mut k = KernelBuilder::new("map");
    let n = k.scalar::<i32>("n");
    let alpha = k.scalar::<f32>("alpha");
    let x = k.input::<f32>("x");
    let y = k.inout::<f32>("y");
    let index = k.global_id_x_i32();
    k.return_if_ge(index, n);
    let values = vec![k.load(x, index), k.load(y, index), alpha];
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    MAPS.with(|maps| {
        maps.borrow_mut().insert(
            id,
            Map {
                device,
                builder: Some(k),
                values,
                index,
                y,
                executable: None,
            },
        )
    });
    id
}

#[unsafe(no_mangle)]
pub extern "C" fn kir_map_free(id: u64) {
    MAPS.with(|maps| maps.borrow_mut().remove(&id));
}

#[unsafe(no_mangle)]
pub extern "C" fn kir_map_op(id: u64, op: u32, a: u32, b: u32, c: u32) -> u32 {
    with_map(id, |map| {
        let get = |idx: u32| map.values.get(idx.checked_sub(1)? as usize).copied();
        let k = map.builder.as_mut()?;
        let (a, b) = (get(a)?, get(b)?);
        let v = match op {
            1 => k.add(a, b),
            2 => k.mul(a, b),
            3 => k.fma(a, b, get(c)?),
            _ => return None,
        };
        map.values.push(v);
        u32::try_from(map.values.len()).ok()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn kir_map_compile(id: u64, result: u32) -> u32 {
    with_map(id, |map| {
        let v = *map.values.get(result.checked_sub(1)? as usize)?;
        let mut k = map.builder.take()?;
        k.store(map.y, map.index, v);
        map.executable = Some(
            map.device
                .compile(&k.finish().ok()?, Default::default())
                .ok()?,
        );
        Some(1)
    })
}

/// Launch one compiled map with fresh bindings. Output is written only on success.
///
/// # Safety
/// For nonzero n, x and y must each address n initialized, aligned f32 values
/// for the call. y must be writable and callers must prevent concurrent access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kir_map_run(
    id: u64,
    n: u32,
    alpha: f32,
    x: *const f32,
    y: *mut f32,
) -> u32 {
    if x.is_null()
        || y.is_null()
        || !x.is_aligned()
        || !y.is_aligned()
        || n == 0
        || n > i32::MAX as u32 - 255
        || n as usize > isize::MAX as usize / 4
    {
        return 0;
    }
    with_map(id, |map| {
        let exe = map.executable.as_ref()?;
        // SAFETY: The caller guarantees initialized slices. Copy each before writing y.
        let input = map
            .device
            .buffer_from(unsafe { std::slice::from_raw_parts(x, n as usize) });
        // SAFETY: The caller guarantees y is readable for n floats.
        let mut output = map
            .device
            .buffer_from(unsafe { std::slice::from_raw_parts(y, n as usize) });
        exe.launch(
            launch_1d(n.div_ceil(256), 256),
            &mut [
                Argument::scalar(n as i32),
                Argument::scalar(alpha),
                input.input(),
                output.inout(),
            ],
        )
        .ok()?;
        // SAFETY: y is writable by contract and the source is a separate allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(output.read().as_ptr(), y, n as usize);
        }
        Some(1)
    })
}
