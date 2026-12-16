"""Small deterministic controls for the three-dimensional quasirandom sample."""
from statistics import NormalDist
import struct

MODULE = "5_Domain_Specific_quasirandomGenerator_quasirandomGenerator_kernel"
GENERATOR = "_Z26quasirandomGeneratorKernelPfjj"
INVERSE = "_Z16inverseCNDKernelPfPjj"


def directions():
    """Niederreiter base-two direction numbers for x, x+1 and x²+x+1."""
    table = []
    for poly in (2, 3, 7):
        degree = poly.bit_length()-1
        columns = [0]*31
        power = 1
        for row in range(0, 31, degree):
            # Extend the generating polynomial by carryless multiplication.
            product = 0
            for bit in range(degree+1):
                if poly >> bit & 1:
                    product ^= power << bit
            power = product
            taps = [j for j in range(row+degree) if power >> j & 1]
            seq = [0]*row + [1]*degree
            while len(seq) < 31+degree-1:
                base = len(seq)-row-degree
                seq.append(sum(seq[base+j] for j in taps) & 1)
            for j in range(min(degree, 31-row)):
                for col in range(31):
                    columns[col] |= seq[col+j] << (30-row-j)
        table.extend(columns)
    return table


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def generate_case(seed=0x7fffffd1):
    table = directions()
    values = []
    for dim in range(3):
        for x in range(32):
            num = 0
            for bit in range(31):
                if (x+seed) >> bit & 1:
                    num ^= table[31*dim+bit]
            values.append(f32((num+1)/(1 << 31)))
    return dict(block=[32, 3, 1], grid=[1, 1, 1],
                params=[{"buf": "z"}, {"u32": seed}, {"u32": 32}],
                constants={"c_Table": {"u32": table}}, bufs={"z": {"zeros": 384}},
                check={"buf": "z", "f32": values, "max_ulp": 0})


def central_quantile(word):
    # Evaluate the central rational approximation with one rounding per
    # multiply-add. Validate the result against the normal distribution.
    x = f32(f32((f32(min(word, 0xffffffff-word))+0.5)/2**32)-0.5)
    if x <= -0.42:
        raise ValueError("outside central quantile interval")
    square = f32(x*x)

    def horner(coeffs):
        acc = 0.
        for coeff in coeffs:
            acc = f32(acc*square + struct.unpack("<f", struct.pack("<I", coeff))[0])
        return acc

    top = horner((0xc1cb874b, 0x42259096, 0xc194eb85, 0x40206c99))
    bottom = horner((0x40485f81, 0xc1a87f78, 0x41b8aabd, 0xc1079380, 0x3f800000))
    result = f32(f32(x*top)/bottom)
    if word >= 2**31:
        result = -result
    if abs(result-NormalDist().inv_cdf((word+0.5)/2**32)) > 2e-6:
        raise ValueError("central quantile outside reference tolerance")
    return result


def inverse_case():
    half = [0x20000000 + 0x06000000*i for i in range(16)]
    data = half+[0xffffffff-x for x in reversed(half)]
    # PTX tests the input pointer against null. Even offline the first
    # dynamic buffer needs a nonzero offset to select the supplied words.
    return dict(block=[32, 1, 1], grid=[1, 1, 1], buffer_guards=True,
                params=[{"buf": "z"}, {"buf": "x"}, {"u32": 32}],
                bufs={"z": {"zeros": 128}, "x": {"u32": data}},
                check={"buf": "z", "f32": list(map(central_quantile, data)), "max_ulp": 0})
