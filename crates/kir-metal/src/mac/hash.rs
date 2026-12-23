// SPDX-License-Identifier: MIT OR Apache-2.0
pub(crate) fn sha256(bytes: &[u8]) -> Result<[u8; 32], String> {
    unsafe extern "C" {
        fn CC_SHA256(data: *const u8, len: u32, digest: *mut u8) -> *mut u8;
    }
    let len = bytes
        .len()
        .try_into()
        .map_err(|_| "oversized digest input")?;
    let mut digest = [0; 32];
    // SAFETY: CommonCrypto reads len bytes, writes 32 bytes and retains neither pointer.
    let result = unsafe { CC_SHA256(bytes.as_ptr(), len, digest.as_mut_ptr()) };
    if result.is_null() {
        return Err("SHA-256 failed".into());
    }
    Ok(digest)
}
