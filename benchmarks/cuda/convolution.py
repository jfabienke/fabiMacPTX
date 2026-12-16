"""Seventeen-tap convolution with independent border and coefficient checks."""
TEXTURE = "2_Concepts_and_Techniques_convolutionTexture_convolutionTexture"
SEPARABLE = "2_Concepts_and_Techniques_convolutionSeparable_convolutionSeparable"
ROWS = "_Z21convolutionRowsKernel"
COLS = "_Z24convolutionColumnsKernel"
WEIGHTS = [((i*i+3*i+4) % 19-9)/16 for i in range(17)]
ASYMMETRIC = [(i-7)/16 for i in range(17)]


def fixtures(run, *, asymmetric=False):
    weights = ASYMMETRIC if asymmetric else WEIGHTS
    for tiled in (False, True):
        for rows in (True, False):
            name = (ROWS if rows else COLS)+("PfS_iii" if tiled else "Pfiiy")
            if tiled:
                # Two CTAs along the filtered axis exercise both halo loads.
                width, height = (256, 4) if rows else (16, 128)
                block = [16, 4 if rows else 8, 1]
                grid = [2, 1, 1] if rows else [1, 2, 1]
            else:
                width, height = 20, 20
                block, grid = [8, 4, 1], [3, 5, 1]
            pixels = [(x, y) for y in range(height) for x in range(width)]
            data = [((19*x+11*y+x*y) % 43-21)/16 for x, y in pixels]
            if tiled:
                params = ["z", "x", width, height, width]
                source = {"f32": data}
            else:
                params = ["z", width, height, "x"]
                source = {"texture": {"shape": [width, height],
                                      "rgba_f32": [c for v in data for c in (v, 3, 5, 1)]}}

            def point(x, y):
                if tiled and not (0 <= x < width and 0 <= y < height):
                    return 0
                return data[min(height-1, max(y, 0))*width+min(width-1, max(x, 0))]

            expected = [sum(w*point(x+8-i if rows else x, y if rows else y+8-i)
                            for i, w in enumerate(weights)) for x, y in pixels]
            run(name, params, {"x": source}, expected, fmt="f32", block=block, grid=grid,
                constants={"c_Kernel": {"f32": weights}})


class Pass:
    """Check all coefficient reads and tile ownership against the logical convolution."""

    def __init__(self, kernel, case, shared_bytes):
        self.rows = kernel in (ROWS+"Pfiiy", ROWS+"PfS_iii")
        self.tiled = kernel in (ROWS+"PfS_iii", COLS+"PfS_iii")
        if not self.tiled and kernel not in (ROWS+"Pfiiy", COLS+"Pfiiy"):
            raise ValueError("unexpected convolution kernel")
        if self.tiled:
            width, height, block, grid, shared = ((256, 4, [16, 4, 1], [2, 1, 1], 2560) if self.rows else
                                                 (16, 128, [16, 8, 1], [1, 2, 1], 5184))
        else:
            width, height, block, grid, shared = 20, 20, [8, 4, 1], [3, 5, 1], 0
        if (case["constants"] not in ({"c_Kernel": {"f32": WEIGHTS}}, {"c_Kernel": {"f32": ASYMMETRIC}})
                or shared_bytes != shared
                or case["grid"] != grid or case["block"] != block or case.get("dynamic_shared")):
            raise ValueError("invalid convolution launch")
        self.words = {}
        self.stores = {}
        self.inputs = {}
        self.pixels = width*height
        for by in range(grid[1]):
            for bx in range(grid[0]):
                for lane in range(block[0]*block[1]):
                    x, y = lane % block[0], lane//block[0]
                    x += bx*block[0]*(8 if self.tiled and self.rows else 1)
                    y += by*block[1]*(8 if self.tiled and not self.rows else 1)
                    if x >= width or y >= height:
                        continue
                    key = (bx, by, 0), lane
                    self.words[key] = set(range(0, 68, 4))
                    base = y*width+x
                    stride = block[0] if self.rows else block[1]*width
                    self.stores[key] = {base+i*stride for i in range(8 if self.tiled else 1)}
                    if self.tiled:
                        self.inputs[key] = self.stores[key].copy()
                        self.inputs[key].add(base-stride if bx+by else base+8*stride)

    def access(self, group, lane, offset, *, constant=False, load=False):
        expected = self.words if constant else self.inputs if load else self.stores
        key = group, lane
        if key not in expected or offset not in expected[key]:
            raise ValueError("unexpected convolution lane or address")
        expected[key].remove(offset)

    def finish(self, counts):
        if (any(self.words.values()) or any(self.stores.values()) or any(self.inputs.values())
                or counts["barriers"] != (2 if self.tiled else 0)
                or counts["store"] != self.pixels
                or counts["load"] != (self.pixels*9//8 if self.tiled else self.pixels*17*7)):
            raise ValueError("incomplete convolution pass")
