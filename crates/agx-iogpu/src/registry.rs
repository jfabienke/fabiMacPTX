// SPDX-License-Identifier: MIT OR Apache-2.0
//! Read the loaded driver identities and accelerator health without subprocesses.
use crate::transport::TransportError;
use std::ffi::{CStr, c_char, c_void};
use std::ptr;

type Cf = *const c_void;
#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IORegistryEntryCreateCFProperty(service: u32, key: Cf, allocator: Cf, options: u32) -> Cf;
    fn KextManagerCopyLoadedKextInfo(identifiers: Cf, keys: Cf) -> Cf;
    fn sysctlbyname(
        name: *const c_char,
        old: *mut u8,
        size: *mut usize,
        new: Cf,
        newlen: usize,
    ) -> i32;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(allocator: Cf, bytes: *const c_char, encoding: u32) -> Cf;
    fn CFGetTypeID(object: Cf) -> usize;
    fn CFArrayCreate(allocator: Cf, values: *const Cf, count: isize, callbacks: Cf) -> Cf;
    fn CFDataGetTypeID() -> usize;
    fn CFDataGetLength(bytes: Cf) -> isize;
    fn CFDataGetBytePtr(bytes: Cf) -> *const u8;
    fn CFDictionaryGetTypeID() -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFDictionaryGetValue(dict: Cf, key: Cf) -> Cf;
    fn CFNumberGetValue(number: Cf, kind: isize, out: *mut i64) -> u8;
    fn CFRelease(object: Cf);
}

struct Owned(Cf);

impl Owned {
    fn key(name: &CStr) -> Result<Self, TransportError> {
        // SAFETY: name is NUL terminated. CoreFoundation copies it as UTF-8.
        let key = unsafe { CFStringCreateWithCString(ptr::null(), name.as_ptr(), 0x0800_0100) };
        if key.is_null() {
            return Err(TransportError::CommandFailed("registry key allocation"));
        }
        Ok(Self(key))
    }

    fn array(values: &[&Self]) -> Result<Self, TransportError> {
        let items: Vec<_> = values.iter().map(|v| v.0).collect();
        unsafe extern "C" {
            static kCFTypeArrayCallBacks: u8;
        }
        // SAFETY: All values are live CFStrings. The standard callbacks retain them.
        let a = unsafe {
            CFArrayCreate(
                ptr::null(),
                items.as_ptr(),
                items.len() as isize,
                (&raw const kCFTypeArrayCallBacks).cast(),
            )
        };
        if a.is_null() {
            return Err(TransportError::CommandFailed("driver query array"));
        }
        Ok(Self(a))
    }

    fn uuid(&self, bundle: &Self, key: &Self) -> Result<String, TransportError> {
        let missing = TransportError::CommandFailed("missing loaded driver UUID");
        // SAFETY: CF type identifiers are constants with no arguments.
        let dictionary = unsafe { CFDictionaryGetTypeID() };
        // SAFETY: self owns the non-null result of the loaded driver query.
        if unsafe { CFGetTypeID(self.0) } != dictionary {
            return Err(missing);
        }
        // SAFETY: The dictionary retains the borrowed record for this call.
        let record = unsafe { CFDictionaryGetValue(self.0, bundle.0) };
        // SAFETY: The borrowed record is checked for null before use.
        if record.is_null() || unsafe { CFGetTypeID(record) } != dictionary {
            return Err(missing);
        }
        // SAFETY: record is a live dictionary and key is a retained CFString.
        let data = unsafe { CFDictionaryGetValue(record, key.0) };
        // SAFETY: The type identifier has no arguments.
        let data_type = unsafe { CFDataGetTypeID() };
        // SAFETY: The borrowed data is checked for null before use.
        if data.is_null() || unsafe { CFGetTypeID(data) } != data_type {
            return Err(missing);
        }
        // SAFETY: The value has been verified to be CFData.
        if unsafe { CFDataGetLength(data) } != 16 {
            return Err(missing);
        }
        // SAFETY: CFData has 16 bytes and remains owned by the query result.
        let p = unsafe { CFDataGetBytePtr(data) };
        if p.is_null() {
            return Err(missing);
        }
        // SAFETY: The verified length covers this byte-aligned 16-byte copy.
        let bytes = unsafe { p.cast::<[u8; 16]>().read() };
        let hex = format!("{:032X}", u128::from_be_bytes(bytes));
        Ok(format!(
            "{}-{}-{}-{}-{}",
            &hex[..8],
            &hex[8..12],
            &hex[12..16],
            &hex[16..20],
            &hex[20..]
        ))
    }
}
impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: Only non-null +1 references from Create functions enter Owned.
        unsafe { CFRelease(self.0) };
    }
}

fn sysctl(key: &CStr) -> Result<String, TransportError> {
    let mut bytes = [0; 128];
    let mut len = bytes.len();
    let invalid = TransportError::CommandFailed("host identity sysctl");
    // SAFETY: NUL-terminated key and writable bounded output. No write request.
    let result =
        unsafe { sysctlbyname(key.as_ptr(), bytes.as_mut_ptr(), &mut len, ptr::null(), 0) };
    if result != 0 || len > bytes.len() {
        return Err(invalid);
    }
    CStr::from_bytes_with_nul(&bytes[..len])
        .ok()
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
        .ok_or(invalid)
}

pub(crate) fn checked_model() -> Result<String, TransportError> {
    let model = sysctl(c"hw.model")?;
    super::transport::check_live_env(&model)?;
    let build = sysctl(c"kern.osversion")?;
    let gpu = Owned::key(c"com.apple.iokit.IOGPUFamily")?;
    let agx = Owned::key(c"com.apple.AGXG13X")?;
    let uuid = Owned::key(c"OSBundleUUID")?;
    let bundles = Owned::array(&[&gpu, &agx])?;
    let keys = Owned::array(&[&uuid])?;
    // SAFETY: Both arrays contain retained CFString objects. Copy transfers ownership.
    let info = unsafe { KextManagerCopyLoadedKextInfo(bundles.0, keys.0) };
    if info.is_null() {
        return Err(TransportError::CommandFailed("loaded GPU driver query"));
    }
    let info = Owned(info);
    crate::gate::check_build_allowlist(
        &build,
        &info.uuid(&gpu, &uuid)?,
        &info.uuid(&agx, &uuid)?,
        "G13",
    )
    .and_then(|profile| profile.check_compute_model(&model))
    .map_err(TransportError::Gate)?;
    Ok(model)
}

pub(crate) struct Health {
    stats: Owned,
    count: Owned,
}

#[test]
#[ignore = "read-only check on a qualified session host"]
fn registry_profile_agrees_with_command_line_checks() {
    let host = crate::transport::verify_live_host().expect("verified host");
    assert_eq!(checked_model().expect("native checks"), host.hw_model);
}
impl Health {
    pub fn new() -> Result<Self, TransportError> {
        Ok(Self {
            stats: Owned::key(c"PerformanceStatistics")?,
            count: Owned::key(c"recoveryCount")?,
        })
    }

    pub fn read(&self, service: u32) -> Result<u64, TransportError> {
        // SAFETY: The worker retains the service and key for this call.
        let stats =
            unsafe { IORegistryEntryCreateCFProperty(service, self.stats.0, ptr::null(), 0) };
        if stats.is_null() {
            return Err(TransportError::CommandFailed("missing GPU statistics"));
        }
        let stats = Owned(stats);
        // SAFETY: These two functions return constant type IDs without arguments.
        let dictionary_type = unsafe { CFDictionaryGetTypeID() };
        // SAFETY: No arguments or object lifetime requirements.
        let number_type = unsafe { CFNumberGetTypeID() };
        // SAFETY: A non-null CoreFoundation object is retained by stats.
        if unsafe { CFGetTypeID(stats.0) } != dictionary_type {
            return Err(TransportError::CommandFailed("invalid GPU statistics"));
        }
        // SAFETY: The type was checked above and both objects are live.
        let number = unsafe { CFDictionaryGetValue(stats.0, self.count.0) };
        // SAFETY: A non-null borrowed value remains valid while stats is live.
        if number.is_null() || unsafe { CFGetTypeID(number) } != number_type {
            return Err(TransportError::CommandFailed("missing GPU recoveryCount"));
        }
        let mut value = 0_i64;
        // SAFETY: The value is a CFNumber. kCFNumberSInt64Type (4) matches i64.
        if unsafe { CFNumberGetValue(number, 4, &mut value) } == 0 || value < 0 {
            return Err(TransportError::CommandFailed("invalid GPU recoveryCount"));
        }
        Ok(value as u64)
    }
}
