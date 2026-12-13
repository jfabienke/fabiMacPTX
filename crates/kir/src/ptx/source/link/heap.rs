// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded arena allocator. Lower through the ordinary frontend so both the
//! interpreter and the G13 backend execute the same checked atomic protocol.
use super::super::lex;
use super::{Entry, Error, Item, Space, TextEntry, emit, error, inline, list, object, signature};

// Sixteen CAS words followed by sixteen aligned 64 KiB slots. Exhaustion
// traps because offset zero is a valid global address in the arena ABI.
const HEAP: &str = ".global .align 16 .b8 __kir_heap[1048640]";
const ALLOC: &str = r#"
(.param .b64 result) malloc (.param .b64 bytes) {
    .reg .b64 %base, %off, %addr, %n;
    .reg .b32 %slot, %old;
    .reg .pred %p;
    ld.param.u64 %n, [bytes];
    setp.gt.u64 %p, %n, 65536;
    @%p trap;
    mov.u64 %base, __kir_heap;
    mov.u32 %slot, 0;
retry:
    mul.wide.u32 %off, %slot, 4;
    add.u64 %addr, %base, %off;
    atom.acquire.gpu.global.cas.b32 %old, [%addr], 0, 1;
    setp.eq.u32 %p, %old, 0;
    @%p bra claimed;
    add.u32 %slot, %slot, 1;
    setp.lt.u32 %p, %slot, 16;
    @%p bra retry;
    trap;
claimed:
    mul.wide.u32 %off, %slot, 65536;
    add.u64 %addr, %base, %off;
    add.u64 %addr, %addr, 64;
    st.param.b64 [result], %addr;
    ret;
}"#;
const FREE: &str = r#"
free (.param .b64 pointer) {
    .reg .b64 %base, %off, %addr;
    .reg .b32 %old;
    .reg .pred %p;
    ld.param.u64 %addr, [pointer];
    setp.eq.u64 %p, %addr, 0;
    @%p ret;
    mov.u64 %base, __kir_heap;
    sub.u64 %off, %addr, %base;
    sub.u64 %off, %off, 64;
    setp.ge.u64 %p, %off, 1048576;
    @%p trap;
    and.b64 %addr, %off, 65535;
    setp.ne.u64 %p, %addr, 0;
    @%p trap;
    shr.u64 %off, %off, 14;
    add.u64 %addr, %base, %off;
    atom.release.gpu.global.cas.b32 %old, [%addr], 1, 0;
    setp.ne.u32 %p, %old, 1;
    @%p trap;
    ret;
}"#;

fn builtin(item: &Item) -> bool {
    matches!(item, Item::Inst(i) if matches!(i.opcode.as_str(),"call"|"call.uni") &&
        i.operands.iter().any(|a|matches!(a.as_str(),"malloc"|"free")))
}

pub(in super::super) fn lower(entry: &mut Entry) -> Result<(), Error> {
    if !entry.body.iter().any(builtin) {
        return Ok(());
    }
    if entry.address_bits != 64
        || entry
            .objects
            .iter()
            .chain(&entry.params)
            .any(|p| p.name == "__kir_heap")
    {
        return Err(error(
            "device heap requires a 64-bit module and reserved __kir_heap symbol",
        ));
    }
    entry.objects.push(object(&lex(HEAP)?, Space::Global)?);
    for (site, item) in std::mem::take(&mut entry.body).into_iter().enumerate() {
        if !builtin(&item) {
            entry.body.push(item);
            continue;
        }
        let Item::Inst(i) = item else { unreachable!() };
        let (source, actual) = match &i.operands[..] {
            [out, name, args]
                if name == "malloc" && list(out)?.len() == 1 && list(args)?.len() == 1 =>
            {
                (ALLOC, vec![list(out)?[0], list(args)?[0]])
            }
            [name, args] if name == "free" && list(args)?.len() == 1 => (FREE, list(args)?),
            _ => return Err(error("invalid device allocator signature")),
        };
        if actual.iter().any(|&a| {
            !entry
                .objects
                .iter()
                .any(|p| p.name == a && p.space == Space::Param && p.size == 8 && p.align >= 8)
        }) {
            return Err(error("device allocator requires aligned 64-bit parameters"));
        }
        let tokens = lex(source)?;
        let start = tokens
            .iter()
            .position(|&s| s == "{")
            .ok_or_else(|| error("missing heap routine"))?;
        let sig = signature(&tokens[..start])?;
        let func = TextEntry {
            name: &sig.name,
            address_bits: 64,
            params: vec![],
            objects: vec![],
            body: tokens[start + 1..tokens.len() - 1].to_vec(),
            functions: Default::default(),
        }
        .parse_body()?;
        let prefix = format!("$heap{site}_");
        let done = format!("{prefix}done");
        if let Some(mut g) = i.guard {
            g.inverted = !g.inverted;
            emit(&mut entry.body, "bra", &[&done], Some(g));
        }
        inline(entry, func, &sig, &actual, &prefix, &done)?;
        entry.body.push(Item::Label(done));
    }
    Ok(())
}
