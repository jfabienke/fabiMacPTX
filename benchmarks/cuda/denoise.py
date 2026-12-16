"""Independent RGB filters for imageDenoising and bilateralFilter."""
import math

BILATERAL = "_Z18d_bilateral_filterPjiifiy"
# Three per-column divisions repeated across three rows, an unused
# four-column path, two row repeats, then four RGBA divisions.
BILATERAL_LOOPS = [72]*3+[0]*5+[2]+[24]*4
GAUSSIAN = [0.5, 1, 0.5]+[0]*61
KNN = "_Z3KNNPjiiffy"
KNN_DIAG = "_Z7KNNdiagPjiiffy"
NLM = "_Z3NLMPjiiffy"
NLM_DIAG = "_Z7NLMdiagPjjjffy"
TILE = "_Z4NLM2Pjiiffy"
TILE_DIAG = "_Z8NLM2diagPjiiffy"


def bilateral(run):
    colors = [((i*3 % 13+1)/16, (i*7 % 11+2)/16, (i*11 % 9+3)/16, (i % 7+1)/8)
              for i in range(32)]
    tex = {"texture": {"shape": [8, 4], "rgba_f32": [v for rgba in colors for v in rgba]}}
    output = []
    for i, center in enumerate(colors):
        acc = [0]*4
        total = 0
        for y in (-1, 0, 1):
            for x in (-1, 0, 1):
                p = colors[min(3, max(0, i//8+y))*8+min(7, max(0, i%8+x))]
                # Alpha contributes to the result but not the RGB distance.
                distance = sum((a-b)**2 for a, b in zip(center[:3], p[:3], strict=True))
                weight = 0.5**(abs(x)+abs(y))*math.exp(-2*distance)
                total += weight
                for j, v in enumerate(p):
                    acc[j] += weight*v
        output.append(sum(int(255*v/total) << (8*j) for j, v in enumerate(acc)))
    run(BILATERAL, ["z", 8, 4, {"f32": 0.5}, 1, "x"], {"x": tex}, output,
        block=[8, 4, 1], grid=[1, 1, 1], constants={"cGaussian": {"f32": GAUSSIAN.copy()}})


def fixtures(run, *, full=False):
    pixels = [((2*x+y) % 3/32+0.125+(0.5 if x >= 5 else 0), (y+2)/16, (x+y) % 5/16)
              for y in range(8) for x in range(8)]
    image = {"texture": {"shape": [8, 8], "rgba_f32": [v for p in pixels for v in (*p, 1)]}}

    def point(x, y):
        return pixels[min(7, max(0, y))*8+min(7, max(0, x))]

    def distance(x, y, i, j, patch):
        return sum((a-b)**2 for v in patch for u in patch
                   for a, b in zip(point(x+u, y+v), point(x+u+i, y+v+j), strict=True))

    for name in ((NLM, NLM_DIAG) if full else (KNN, KNN_DIAG, TILE, TILE_DIAG)):
        nearest = name in (KNN, KNN_DIAG)
        tiled = name in (TILE, TILE_DIAG)
        patch = range(1) if nearest else range(-3, 5 if name == TILE_DIAG else 4)
        offsets = range(-3, 5 if tiled else 4)
        noise, blend = (20 if nearest else 0.75), 0.25
        threshold, fraction = (0.02, 0.79) if nearest else (0.1, 0.1)

        def weights(x, y):
            return [(i, j, math.exp(-noise*distance(x, y, i, j, patch)-(i*i+j*j)/49))
                    for j in offsets for i in offsets]

        output = []
        shared = weights(3, 3) if tiled else None
        for y in range(8):
            for x in range(8):
                window = shared or weights(x, y)
                match = sum(w > threshold for _, _, w in window)/49 > fraction
                if "diag" in name:
                    output.append(255 if match else 0xff0000)
                    continue
                total = sum(w for _, _, w in window)
                t = blend if match else 1-blend
                mean = [sum(w*point(x+i, y+j)[c] for i, j, w in window)/total for c in range(3)]
                output.append(sum(int((m+(point(x, y)[c]-m)*t)*255) << (8*c) for c, m in enumerate(mean)))
        run(name, ["z", 8, 8, {"f32": noise}, {"f32": blend}, "x"], {"x": image}, output,
            block=[8, 8, 1], grid=[1, 1, 1])


# Each point-sampled texel reads three descriptor words and four components.
# Entries give sample count per lane, exponentials per lane, and loop repeats.
LIMITS = {
    KNN: (50, 49, [6, 24]),
    KNN_DIAG: (50, 49, [6]),
    TILE: (163, 1, [3, 7, 24]),
    TILE_DIAG: (128, 1, [7]),
    # 49 displacements × 49 sample pairs, plus one source per weight
    # and the original pixel for the blended variant.
    NLM: (4852, 49, [147, 42, 6, 24]),
    NLM_DIAG: (4802, 49, [147, 42, 6]),
}
