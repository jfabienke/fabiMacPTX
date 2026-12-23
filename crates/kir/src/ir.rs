//! Data types for the KIR interchange format.

use std::fmt;
use std::str::FromStr;

use crate::{Error, error};

macro_rules! tokens {
    ($name:ident { $($item:ident => $token:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
        pub enum $name { $($item),+ }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(match self { $(Self::$item => $token),+ })
            }
        }

        impl $name {
            // Probing an optional PTX modifier or special register is common.
            // Construct a diagnostic only when a token is actually required.
            pub(crate) fn from_token(token: &str) -> Option<Self> {
                match token {
                    $($token => Some(Self::$item),)+
                    _ => None,
                }
            }
        }

        impl FromStr for $name {
            type Err = Error;

            fn from_str(token: &str) -> Result<Self, Error> {
                Self::from_token(token)
                    .ok_or_else(|| error(format!("invalid {} {token}", stringify!($name))))
            }
        }
    };
}

tokens!(Scalar {
    Pred => "pred", I8 => "i8", I16 => "i16", I32 => "i32", I64 => "i64",
    F16 => "f16", F32 => "f32", F64 => "f64", Bf16 => "bf16",
});

impl Scalar {
    /// Returns the number of bits in a scalar.
    pub fn bits(self) -> u32 {
        match self {
            Self::Pred => 1,
            Self::I8 => 8,
            Self::I16 | Self::F16 | Self::Bf16 => 16,
            Self::I32 | Self::F32 => 32,
            Self::I64 | Self::F64 => 64,
        }
    }

    /// Returns whether the scalar is an IEEE or bfloat format.
    pub fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32 | Self::F64)
    }

    /// Returns whether the scalar is an integer.
    pub fn is_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }
}

tokens!(Space {
    Generic => "generic", Global => "global", Shared => "shared", Local => "local",
    Const => "const", Param => "param",
});

/// The type of an SSA value. A fragment describes opaque per-lane register storage.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Type {
    Scalar(Scalar),
    Vector(u8, Scalar),
    Ptr(Space),
    Fragment(u8, Scalar),
}

impl From<Scalar> for Type {
    fn from(value: Scalar) -> Self {
        Self::Scalar(value)
    }
}

impl Type {
    pub const PRED: Self = Self::Scalar(Scalar::Pred);
    pub const I32: Self = Self::Scalar(Scalar::I32);
    pub const I64: Self = Self::Scalar(Scalar::I64);

    pub(crate) fn bits(self) -> u32 {
        match self {
            Self::Scalar(element) => element.bits(),
            Self::Vector(width, element) | Self::Fragment(width, element) => {
                u32::from(width) * element.bits()
            }
            Self::Ptr(_) => 64,
        }
    }

    pub(crate) fn scalar(self) -> Option<Scalar> {
        match self {
            Self::Scalar(element) => Some(element),
            _ => None,
        }
    }
}

tokens!(Rounding { Rne => "rne", Rz => "rz", Rm => "rm", Rp => "rp", Rna => "rna" });

/// Floating-point controls carried explicitly by arithmetic and conversion operations.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Float {
    pub round: Rounding,
    pub ftz: bool,
    pub sat: bool,
}

impl Default for Float {
    fn default() -> Self {
        Self {
            round: Rounding::Rne,
            ftz: false,
            sat: false,
        }
    }
}

tokens!(Alu {
    Add => "add", Sub => "sub", Mul => "mul", MulHi => "mulhi", Mad => "mad", Fma => "fma",
    Min => "min", Max => "max", MinNan => "min_nan", MaxNan => "max_nan",
    Div => "div", Rem => "rem", Neg => "neg", Abs => "abs",
    And => "and", Or => "or", Xor => "xor", Not => "not", Shl => "shl", Shr => "shr",
    Prmt => "prmt", Dp4a => "dp4a", Ex2 => "ex2", Rsqrt => "rsqrt", Sqrt => "sqrt",
    Popc => "popc", Clz => "clz", Brev => "brev", CopySign => "copysign",
    Bfi => "bfi", Bfind => "bfind", BfindShift => "bfind_shift",
    BmskClamp => "bmsk_clamp", BmskWrap => "bmsk_wrap",
    Lg2 => "lg2", Sin => "sin", Cos => "cos", Tanh => "tanh",
});

impl Alu {
    pub(crate) fn arity(self) -> usize {
        match self {
            Self::Not
            | Self::Neg
            | Self::Abs
            | Self::Bfind
            | Self::BfindShift
            | Self::Lg2
            | Self::Sin
            | Self::Cos
            | Self::Tanh
            | Self::Ex2
            | Self::Rsqrt
            | Self::Sqrt
            | Self::Popc
            | Self::Clz
            | Self::Brev => 1,
            Self::Bfi => 4,
            Self::Prmt | Self::Dp4a | Self::Mad | Self::Fma => 3,
            _ => 2,
        }
    }
}

tokens!(Cmp {
    Eq => "eq", Ne => "ne", Lt => "lt", Le => "le", Gt => "gt", Ge => "ge",
    Equ => "equ", Neu => "neu", Ltu => "ltu", Leu => "leu", Gtu => "gtu", Geu => "geu",
    Num => "num", Nan => "nan",
});

impl Cmp {
    /// Compare two proven i32 bit patterns. Floating predicates yield no fact.
    /// Callers own operand provenance and decide whether to fold the result.
    #[must_use]
    #[inline]
    pub const fn eval_i32(self, signed: bool, a: u32, b: u32) -> Option<bool> {
        // Bias signed values so unsigned order matches two's-complement order.
        let bias = if signed { 1 << 31 } else { 0 };
        let (a, b) = (a ^ bias, b ^ bias);
        Some(match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
            _ => return None,
        })
    }
}

tokens!(Special {
    TidX => "tid.x", TidY => "tid.y", TidZ => "tid.z",
    NtidX => "ntid.x", NtidY => "ntid.y", NtidZ => "ntid.z",
    CtaidX => "ctaid.x", CtaidY => "ctaid.y", CtaidZ => "ctaid.z",
    NctaidX => "nctaid.x", NctaidY => "nctaid.y", NctaidZ => "nctaid.z",
    LaneId => "laneid", WarpId => "warpid", NWarpId => "nwarpid", WarpSize => "warpsize",
    LaneMaskEq => "lanemask_eq", LaneMaskLe => "lanemask_le", LaneMaskLt => "lanemask_lt",
    LaneMaskGe => "lanemask_ge", LaneMaskGt => "lanemask_gt",
    Clock => "clock", Clock64 => "clock64", ClockHi => "clock_hi",
    GlobalTimer => "globaltimer", GlobalTimerLo => "globaltimer_lo",
    GlobalTimerHi => "globaltimer_hi",
    SmId => "smid", NSmId => "nsmid", GridId => "gridid",
    ReservedSharedBegin => "reserved_smem_offset_begin",
    ReservedSharedEnd => "reserved_smem_offset_end",
    ReservedSharedCap => "reserved_smem_offset_cap",
    ReservedShared0 => "reserved_smem_offset_0", ReservedShared1 => "reserved_smem_offset_1",
});

impl Special {
    pub(crate) fn ty(self) -> Type {
        match self {
            Self::Clock64 | Self::GlobalTimer | Self::GridId => Type::I64,
            _ => Type::I32,
        }
    }
}

tokens!(MatrixOp {
    LoadA => "load.a", LoadB => "load.b", LoadC => "load.c", StoreD => "store.d", Mma => "mma",
    Mma16816 => "mma.m16n8k16",
});
tokens!(Matrix {
    F16 => "f16", Bf16 => "bf16", Tf32 => "tf32", U8 => "u8", F64 => "f64",
});

impl Matrix {
    pub fn side(self) -> usize {
        if self == Self::F64 { 8 } else { 16 }
    }
    pub fn depth(self) -> usize {
        match self {
            Self::F64 => 4,
            Self::Tf32 => 8,
            _ => 16,
        }
    }
    pub fn groups(self) -> usize {
        32 / self.side()
    }
    pub fn columns(self) -> usize {
        self.side() / self.groups()
    }
    pub fn element(self) -> Scalar {
        match self {
            Self::F16 => Scalar::F16,
            Self::Bf16 => Scalar::Bf16,
            Self::U8 => Scalar::I8,
            Self::F64 => Scalar::F64,
            Self::Tf32 => Scalar::F32,
        }
    }
    pub fn accumulator(self) -> Scalar {
        match self {
            Self::F64 => Scalar::F64,
            Self::U8 => Scalar::I32,
            _ => Scalar::F32,
        }
    }
    pub fn input(self) -> Type {
        match self {
            Self::F64 => Type::Fragment(1, Scalar::F64),
            Self::U8 => Type::Fragment(2, Scalar::I32),
            Self::F16 => Type::Fragment(8, Scalar::I32),
            _ => Type::Fragment(4, Scalar::I32),
        }
    }
    pub fn output(self) -> Type {
        Type::Fragment(self.columns() as u8, self.accumulator())
    }
}

tokens!(Shuffle { Idx => "idx", Up => "up", Down => "down", DownZero => "down_zero", Bfly => "bfly" });
tokens!(Vote { All => "all", Any => "any", Uni => "uni", Ballot => "ballot" });
tokens!(Sample {
    Cube=>"tex.cube.v4.f32.f32", Level2=>"tex.level.2d.v4.f32.f32",
    Fetch1F => "tex.1d.v4.f32.s32", Fetch1U => "tex.1d.v4.u32.s32",
    Float1 => "tex.1d.v4.f32.f32", Float2 => "tex.2d.v4.f32.f32",
    Uint2 => "tex.2d.v4.u32.f32", Float3 => "tex.3d.v4.f32.f32", Layered2 => "tex.a2d.v4.f32.f32",
});

impl Sample {
    pub fn dimensions(self) -> usize {
        match self {
            Self::Fetch1F | Self::Fetch1U | Self::Float1 => 1,
            Self::Float2 | Self::Uint2 | Self::Level2 => 2,
            Self::Float3 | Self::Layered2 | Self::Cube => 3,
        }
    }

    pub fn filtered_axes(self) -> usize {
        if matches!(self, Self::Layered2 | Self::Cube) {
            2
        } else {
            self.dimensions()
        }
    }

    pub fn integer_coordinates(self) -> bool {
        matches!(self, Self::Fetch1F | Self::Fetch1U)
    }
    pub fn integer_channels(self) -> bool {
        matches!(self, Self::Fetch1U | Self::Uint2)
    }
}

tokens!(Barrier { Sync => "sync", Arrive => "arrive", Popc => "popc", And => "and", Or => "or" });
tokens!(Atomic {
    Add => "add", Min => "min", Max => "max", Inc => "inc", Dec => "dec", And => "and",
    Or => "or", Xor => "xor", Exch => "exch", Cas => "cas",
});
tokens!(Scope { Cta => "cta", Cluster => "cluster", Gpu => "gpu", Sys => "sys" });
tokens!(Ordering {
    Relaxed => "relaxed", Acquire => "acquire", Release => "release", AcqRel => "acq_rel",
    Sc => "sc", Volatile => "volatile",
});
tokens!(CopySource { Full => "full", Size => "size", Ignore => "ignore" });
tokens!(Uniformity { Unknown => "unknown", Uniform => "uniform", Varying => "varying" });

/// Scope and ordering attached to a memory instruction.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Memory {
    pub scope: Scope,
    pub order: Ordering,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            scope: Scope::Gpu,
            order: Ordering::Relaxed,
        }
    }
}

/// Operation-specific attributes. Operand and result signatures are checked by the verifier.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Op {
    Const(u64),
    Undef,
    Special(Special),
    EnvReg(u8),
    NanoSleep,
    Trap,
    Alu {
        kind: Alu,
        signed: bool,
        signed_rhs: bool,
        float: Float,
    },
    Cmp {
        kind: Cmp,
        signed: bool,
        ftz: bool,
    },
    Convert {
        from_signed: bool,
        to_signed: bool,
        integral: bool,
        float: Float,
    },
    Tf32(Rounding),
    UnpackE4m3,
    PackE4m3,
    UnpackE5m2,
    PackE5m2,
    Bitcast,
    Pack,
    Extract(u8),
    Select,
    Address,
    AddrBits,
    SpaceCast,
    IsSpace(Space),
    Load(Memory),
    Store(Memory),
    Fence(Memory),
    AsyncCopy {
        bytes: u8,
        source: CopySource,
    },
    AsyncCommit,
    AsyncWait(Option<u8>),
    Atomic {
        kind: Atomic,
        signed: bool,
        memory: Memory,
    },
    Barrier {
        kind: Barrier,
        counted: bool,
        aligned: bool,
    },
    WarpBarrier,
    Matrix(MatrixOp, Matrix),
    MovMatrix,
    Shuffle(Shuffle),
    Vote(Vote),
    ActiveMask,
    Match {
        all: bool,
    },
    Redux {
        kind: Alu,
        signed: bool,
    },
    /// Checked byte address for a buffer-backed surface. Operand order
    /// is handle, byte x, row y, layer z. The immediate is access size.
    SurfaceAddress(u8),
    Sample(Sample),
    OpaqueTexture(String),
    Opaque {
        opcode: String,
        space: Option<Space>,
    },
}

/// Identifies an SSA definition within a kernel.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ValueId(pub u32);

/// Identifies a block by its index within a kernel.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BlockId(pub usize);

/// An SSA definition and its type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Def {
    pub id: ValueId,
    pub ty: Type,
    pub uniformity: Uniformity,
}

impl Def {
    /// Creates a definition whose uniformity is unknown.
    pub fn new(id: u32, ty: impl Into<Type>) -> Self {
        Self {
            id: ValueId(id),
            ty: ty.into(),
            uniformity: Uniformity::Unknown,
        }
    }
}

/// A typed SSA instruction with zero or more results.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Inst {
    pub results: Vec<Def>,
    pub op: Op,
    pub args: Vec<ValueId>,
}

/// A control-flow edge supplying the target's block arguments.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Edge {
    pub target: BlockId,
    pub args: Vec<ValueId>,
}

/// The mandatory final instruction of a block.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Terminator {
    Return,
    Unreachable,
    Branch(Edge),
    Cond { pred: ValueId, yes: Edge, no: Edge },
}

impl Terminator {
    pub(crate) fn edges(&self) -> impl Iterator<Item = &Edge> {
        let edges = match self {
            Self::Return | Self::Unreachable => [None, None],
            Self::Branch(edge) => [Some(edge), None],
            Self::Cond { yes, no, .. } => [Some(yes), Some(no)],
        };
        edges.into_iter().flatten()
    }
}

/// A basic block with SSA arguments, instructions, and a terminator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Block {
    pub args: Vec<Def>,
    pub insts: Vec<Inst>,
    pub term: Terminator,
}

/// A named parameter and its byte offset in parameter memory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Param {
    pub name: String,
    pub offset: u64,
    pub ty: Type,
    pub size: usize,
}

/// The statically allocated byte counts for a kernel.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Layout {
    pub shared: usize,
    pub local: usize,
    pub param: usize,
}

/// A referenced module-scope allocation and the bytes supplied by its initializer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StaticData {
    pub name: String,
    pub space: Space,
    pub offset: u64,
    pub size: usize,
    pub alignment: usize,
    pub initial: Vec<u8>,
}

/// A kernel with a CFG whose first block is the entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<Param>,
    pub layout: Layout,
    pub data: Vec<StaticData>,
    pub blocks: Vec<Block>,
}

/// The standalone G13 ABI reserves the top KiB of CTA storage for the
/// cooperative-groups runtime only when a kernel reads offset 1.
pub const RESERVED_SHARED_1: usize = 31 * 1024;
/// Private reduction word immediately below any cooperative-group scratch.
pub const BARRIER_WORD: usize = RESERVED_SHARED_1 - 4;
impl Kernel {
    pub fn uses_barrier_word(&self) -> bool {
        self.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i.op,
                Op::Barrier {
                    kind: Barrier::Or | Barrier::And | Barrier::Popc,
                    ..
                }
            )
        })
    }
    pub fn uses_reserved_shared(&self) -> bool {
        self.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, Op::Special(Special::ReservedShared1)))
    }
    pub fn shared_allocation(&self, dynamic: usize) -> Option<usize> {
        let bytes = self.layout.shared.checked_add(dynamic)?;
        if self.uses_barrier_word()
            && self.layout.shared > BARRIER_WORD
            && !self.uses_reserved_shared()
        {
            Some(bytes.max(32768))
        } else if self.uses_barrier_word() {
            (bytes <= BARRIER_WORD).then_some(32768)
        } else if self.uses_reserved_shared() {
            (bytes <= RESERVED_SHARED_1).then_some(32768)
        } else {
            Some(bytes)
        }
    }
}

/// A collection of uniquely named kernels.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Module {
    pub kernels: Vec<Kernel>,
}

impl Module {
    /// Finds a kernel by its entry name.
    pub fn kernel(&self, name: &str) -> Option<&Kernel> {
        self.kernels.iter().find(|kernel| kernel.name == name)
    }
}
