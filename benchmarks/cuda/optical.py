"""HSOpticalFlow reference cases for strided sampling, derivatives and one Jacobi step."""
import math

DOWN = "_Z15DownscaleKerneliiiPfy"
UP = "_Z13UpscaleKerneliiifPfy"
WARP = "_Z13WarpingKerneliiiPKfS0_Pfy"
DERIVATIVES = "_Z24ComputeDerivativesKerneliiiPfS_S_yy"
JACOBI = "_Z15JacobiIterationILi32ELi6EEvPKfS1_S1_S1_S1_iiifPfS2_"


def image(width, height):
    values = [((3*x*x+5*y+x*y) % 31-15)/16 for y in range(height) for x in range(width)]
    tex = {"texture": {"shape": [width, height], "coordinates": "normalized", "filter": "linear",
                       "rgba_f32": [c for v in values for c in (v, 3, 5, 1)]}}

    def sample(x, y):
        # Pixel centers have integer coordinates in this reference.
        x = min(width-1, max(0, x))
        y = min(height-1, max(0, y))
        return sum(values[j*width+i]*(1-abs(x-i))*(1-abs(y-j))
                   for j in {math.floor(y), math.ceil(y)} for i in {math.floor(x), math.ceil(x)})

    return tex, sample


def resample(run):
    width, height, pitch = dims = [8, 4, 10]
    pixels = [(x, y) for y in range(height) for x in range(pitch)]
    for name, source in ((DOWN, (16, 8)), (UP, (4, 2)), (WARP, (8, 4))):
        tex, sample = image(*source)
        bufs = {"x": tex, "z": {"f32": [91.25]*len(pixels)}}
        if name == DOWN:
            args = ["z", "x"]

            def apply(x, y):
                # The four cross samples each interpolate two texels.
                return sum(sample(2*x+i, 2*y+j) for i in (0, 1) for j in (0, 1))/4
        elif name == UP:
            args = [{"f32": 2}, "z", "x"]

            def apply(x, y):
                return 2*sample(x/2-0.25, y/2-0.25)
        else:
            args = ["u", "v", "z", "x"]
            u = [((x+3*y) % 9-4)/4 for x, y in pixels]
            v = [((2*x+y) % 7-3)/4 for x, y in pixels]
            bufs.update(u={"f32": u}, v={"f32": v})

            def apply(x, y):
                i = y*pitch+x
                return sample(x+u[i], y+v[i])
        expected = [apply(x, y) if x < width else 91.25 for x, y in pixels]
        run(name, [*dims, *args], bufs, expected, fmt="f32", block=[8, 4, 1], grid=[1, 1, 1])


def derivatives(run):
    width, height = 8, 4
    pixels = [(x, y) for y in range(height) for x in range(width)]

    # Multiples of three keep the stencil division by twelve exact.
    def frame(t):
        values = [3*((x*x+2*y+t*(x*y+1)) % 19-9)/64 for x, y in pixels]
        tex = {"texture": {"shape": [width, height], "coordinates": "normalized", "filter": "linear",
                           "rgba_f32": [c for v in values for c in (v, 3, 5, 1)]}}

        def point(x, y):
            return values[min(height-1, max(y, 0))*width+min(width-1, max(x, 0))]

        return tex, point

    a, first = frame(0)
    b, second = frame(1)

    def gradient(x, y, dx, dy):
        return sum(weight*f(x+i*dx, y+i*dy) for f in (first, second)
                   for i, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)))/24

    gx = [gradient(x, y, 1, 0) for x, y in pixels]
    gy = [gradient(x, y, 0, 1) for x, y in pixels]
    dt = [second(x, y)-first(x, y) for x, y in pixels]
    run(DERIVATIVES, [width, height, width, "z", "gy", "dt", "x", "y"],
        {"x": a, "y": b, "gy": {"f32_fill": [91.25, 32]}, "dt": {"f32_fill": [91.25, 32]}},
        gx, block=[8, 4, 1], grid=[1, 1, 1], fmt="f32",
        check_buffers={"gy": {"f32": gy}, "dt": {"f32": dt}})


def jacobi(run):
    width, height = 32, 6
    pixels = [(x, y) for y in range(height) for x in range(width)]
    u = [((3*x+y) % 17-8)/8 for x, y in pixels]
    v = [((x+5*y) % 13-6)/8 for x, y in pixels]
    dx = [1 if (x+y) % 2 else -1 for x, y in pixels]
    dy = [2 if x % 3 else -2 for x, y in pixels]
    dt = [((x*y+4) % 23-11)/8 for x, y in pixels]

    def average(field, i, x, y):
        return (field[i-(x > 0)]+field[i+(x < width-1)]
                +field[i-width*(y > 0)]+field[i+width*(y < height-1)])/4

    # The two signed gradients and alpha=3 keep the denominator at eight.
    out_u, out_v = [], []
    for i, (x, y) in enumerate(pixels):
        a, b = average(u, i, x, y), average(v, i, x, y)
        step = (a*dx[i]+b*dy[i]+dt[i])/(dx[i]**2+dy[i]**2+3)
        out_u.append(a-dx[i]*step)
        out_v.append(b-dy[i]*step)
    buffers = {key: {"f32": data} for key, data in zip(("u", "v", "dx", "dy", "dt"),
                                                       (u, v, dx, dy, dt), strict=True)}
    buffers["w"] = {"f32_fill": [91.25, 192]}
    run(JACOBI, ["u", "v", "dx", "dy", "dt", width, height, width, {"f32": 3}, "z", "w"],
        buffers, out_u, block=[32, 6, 1], grid=[1, 1, 1], fmt="f32", check_buffers={"w": {"f32": out_v}})
