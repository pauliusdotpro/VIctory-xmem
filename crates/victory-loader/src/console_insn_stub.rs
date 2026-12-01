//! Code that does what an SSE4a `extrq` or `insertq` with immediate length and index does, in
//! SSE2, for a processor without SSE4a (Intel's): the title's code jumps to it in place of the
//! instruction once that faulted ([`super::patch_sse4a`]).
//!
//! The low quadword comes out as [`super::decode::extrq`] / [`super::decode::insertq`] give it,
//! the fields past bit 63 and of length 0 included, and the high quadword zeroed, as the
//! emulation does. No general register and no flag is touched; `insertq` borrows a third XMM
//! register, kept on the stack meanwhile (below `rsp` only once `rsp` was moved there).
//!
//! After VIctory-Hydra (ToLIManl, commit 8321f5f): a shift and an `and` with a mask of the
//! field kept next to the code, rather than general registers saved with the flags.

/// An SSE4a instruction with immediate field length and index (XMM registers 0 to 15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sse4a {
    /// `extrq xmm, len, idx`
    Extrq { xmm: u8, len: u8, idx: u8 },
    /// `insertq dst, src, len, idx`
    Insertq { dst: u8, src: u8, len: u8, idx: u8 },
}

/// The low bits of a field of SSE4a's six-bit length (0 is all 64).
fn ones(len: u8) -> u64 {
    match len & 63 {
        0 => u64::MAX,
        n => (1 << n) - 1,
    }
}

/// `prefix [REX] 0F op` and a ModRM of `md`, `reg` and `rm` (registers 0 to 15).
fn op(prefix: u8, op: u8, md: u8, reg: u8, rm: u8) -> Vec<u8> {
    let rex = 0x40 | (reg >> 3 & 1) << 2 | (rm >> 3 & 1);
    let mut code = vec![prefix];
    if rex != 0x40 {
        code.push(rex);
    }
    code.extend([0x0f, op, md << 6 | (reg & 7) << 3 | (rm & 7)]);
    code
}

/// `pand xmm, [rip + d]` with the displacement to be filled in: noted in `fix` with its end
/// and the constant `k` it is for.
fn pand(code: &mut Vec<u8>, fix: &mut Vec<(usize, usize)>, xmm: u8, k: usize) {
    code.extend(op(0x66, 0xdb, 0, xmm, 5));
    code.extend([0; 4]);
    fix.push((code.len(), k));
}

/// `psrlq` (`ext` 2) or `psllq` (6) `xmm, n`.
fn shift(code: &mut Vec<u8>, ext: u8, xmm: u8, n: u8) {
    code.extend(op(0x66, 0x73, 3, ext, xmm));
    code.push(n);
}

/// The code at `stub` (16-byte aligned: `pand` reads its masks there aligned) for `what`,
/// ending in a jump to `back`, the instruction after the replaced one. `None` where `stub` is
/// not aligned or the jump does not reach.
pub(crate) fn sse4a_stub(stub: usize, back: usize, what: Sse4a) -> Option<Vec<u8>> {
    if !stub.is_multiple_of(16) {
        return None;
    }
    let mut code = Vec::with_capacity(96);
    let mut fix = Vec::new();
    let masks = match what {
        Sse4a::Extrq { xmm, len, idx } => {
            // (v >> idx) & ones: the high quadword shifted too, and and-ed with 0
            shift(&mut code, 2, xmm, idx & 63);
            pand(&mut code, &mut fix, xmm, 0);
            vec![ones(len)]
        }
        Sse4a::Insertq { dst, src, len, idx } => {
            let idx = idx & 63;
            let t = (0..16).find(|&r| r != dst && r != src)?;
            code.extend([0x48, 0x8d, 0x64, 0x24, 0xf0]); // lea rsp, [rsp - 16] (no flags)
            code.extend(op(0xf3, 0x7f, 0, t, 4)); // movdqu [rsp], t
            code.push(0x24);
            code.extend(op(0x66, 0x6f, 3, t, src)); // movdqa t, src
            pand(&mut code, &mut fix, t, 0); // the field's bits of src
            shift(&mut code, 6, t, idx); // psllq t, idx
            pand(&mut code, &mut fix, dst, 1); // dst without the field
            code.extend(op(0x66, 0xeb, 3, dst, t)); // por dst, t
            code.extend(op(0xf3, 0x6f, 0, t, 4)); // movdqu t, [rsp]
            code.push(0x24);
            code.extend([0x48, 0x8d, 0x64, 0x24, 0x10]); // lea rsp, [rsp + 16]
            // (bits shifted past 63 are dropped, as `decode::insertq`'s are)
            vec![ones(len), !(ones(len) << idx)]
        }
    };
    let end = stub + code.len();
    code.extend(super::jump(end, back)?);
    code.resize(code.len().next_multiple_of(16), 0xcc);
    // The masks, each the low quadword of 16 aligned bytes (the high one 0).
    let base = code.len();
    for m in &masks {
        code.extend(m.to_le_bytes());
        code.extend([0; 8]);
    }
    for (end, k) in fix {
        let rel = i32::try_from(base + 16 * k - end).ok()?;
        code[end - 4..end].copy_from_slice(&rel.to_le_bytes());
    }
    Some(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodings() {
        assert_eq!(op(0x66, 0x73, 3, 2, 9), [0x66, 0x41, 0x0f, 0x73, 0xd1]); // psrlq xmm9
        assert_eq!(op(0x66, 0xdb, 0, 9, 5), [0x66, 0x44, 0x0f, 0xdb, 0x0d]); // pand xmm9, [rip]
        assert_eq!(op(0xf3, 0x7f, 0, 8, 4), [0xf3, 0x44, 0x0f, 0x7f, 0x04]); // movdqu [rsp], xmm8
        assert_eq!(op(0x66, 0xeb, 3, 0, 1), [0x66, 0x0f, 0xeb, 0xc1]); // por xmm0, xmm1
        assert_eq!(op(0x66, 0x6f, 3, 10, 12), [0x66, 0x45, 0x0f, 0x6f, 0xd4]); // movdqa xmm10, xmm12
    }

    /// `extrq xmm1, 8, 4` at 0x10000, back to 0x20000: the shift, the `and` with its mask at
    /// 32, the jump, and the mask.
    #[test]
    fn an_extrq_stub() {
        let code = sse4a_stub(
            0x10000,
            0x20000,
            Sse4a::Extrq {
                xmm: 1,
                len: 8,
                idx: 4,
            },
        )
        .unwrap();
        let rel = (0x20000i32 - (0x10000 + 18)).to_le_bytes();
        assert_eq!(code[..5], [0x66, 0x0f, 0x73, 0xd1, 4]);
        assert_eq!(code[5..13], [0x66, 0x0f, 0xdb, 0x0d, 19, 0, 0, 0]);
        assert_eq!(code[13..18], [0xe9, rel[0], rel[1], rel[2], rel[3]]);
        assert_eq!(
            code[32..48],
            [0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(code.len(), 48);
        // An index of 64 or more is taken modulo 64 (`psrlq` by 64 would clear the register).
        let code = sse4a_stub(
            0x10000,
            0x20000,
            Sse4a::Extrq {
                xmm: 1,
                len: 8,
                idx: 68,
            },
        )
        .unwrap();
        assert_eq!(code[4], 4);
    }

    #[test]
    fn refused_where_unaligned_or_out_of_reach() {
        let what = Sse4a::Insertq {
            dst: 0,
            src: 1,
            len: 0,
            idx: 0,
        };
        assert!(sse4a_stub(0x10008, 0x20000, what).is_none(), "unaligned");
        assert!(
            sse4a_stub(0x10000, 0x9000_0000_0000, what).is_none(),
            "out of reach"
        );
        assert!(sse4a_stub(0x10000, 0x20000, what).is_some());
    }
}
