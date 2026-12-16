"""Independent 2D interpolation reference for the bicubicTexture renderers."""
import math

LINEAR = "_Z8d_renderP6uchar4jjfffffy"
SPLINE = "_Z15d_renderBicubicP6uchar4jjfffffy"
FAST = "_Z19d_renderFastBicubicP6uchar4jjfffffy"
CATROM = "_Z14d_renderCatRomP6uchar4jjfffffy"


def taps(x, mode):
    base = math.floor(x)
    t = x-base
    if mode == LINEAR:
        return [(base, 1-t), (base+1, t)]
    if mode == CATROM:
        weights = (-t*(1-t)**2/2, 1-2.5*t*t+1.5*t**3,
                   t*(1+4*t-3*t*t)/2, -t*t*(1-t)/2)
    else:
        # The fast path uses four bilinear samples. Evaluate its full 4×4
        # B-spline kernel directly, just as for the sixteen point samples.
        weights = ((1-t)**3/6, (4-6*t*t+3*t**3)/6,
                   (1+3*t+3*t*t-3*t**3)/6, t**3/6)
    return list(enumerate(weights, base-1))


def fixtures(run):
    width, height = 8, 4
    pixels = [(x, y) for y in range(height) for x in range(width)]
    values = [(5+(x*x+7*x*y+5*y) % 21)/32 for x, y in pixels]
    rgba = [c for v in values for c in (v, 0, 1-v, 1)]
    tx, ty, scale, cx, cy = 0.125, 0.375, 1.25, 3.5, 1.5
    params = [{"f32": v} for v in (tx, ty, scale, cx, cy)]

    def point(x, y):
        return values[min(height-1, max(0, y))*width+min(width-1, max(0, x))]

    for mode in (LINEAR, SPLINE, FAST, CATROM):
        sampler = "linear" if mode in (LINEAR, FAST) else "point"
        image = {"texture": {"shape": [width, height], "filter": sampler, "rgba_f32": rgba}}
        packed = []
        for x, y in pixels:
            u = (x-cx)*scale+cx+tx-0.5
            v = (y-cy)*scale+cy+ty-0.5
            gray = sum(wx*wy*point(i, j) for i, wx in taps(u, mode) for j, wy in taps(v, mode))
            packed.append(int(255*gray)*0x010101)
        run(mode, ["z", width, height, *params, "x"], {"x": image}, packed,
            block=[8, 4, 1], grid=[1, 1, 1])
