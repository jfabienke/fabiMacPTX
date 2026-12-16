"""Numerical and access regressions for the five HSOpticalFlow stages."""
import unittest

import hardware
import optical


class OpticalFlowTests(unittest.TestCase):
    def test_strided_sampling_preserves_row_padding_and_clamps_edges(self):
        for group in ("h39a", "h39b"):
            for _, name, _, case, access in hardware.fixtures(hardware.HERE, group):
                result = case["check"]["f32"]
                for i, output in enumerate(result):
                    padding = i % 10 >= 8
                    self.assertEqual(padding, output == 91.25)
                    self.assertEqual(access.write_masks["z"][4*i:4*i+4], "0000" if padding else "1111")
                source = case["bufs"]["x"]["texture"]["rgba_f32"][::4]
                if name == optical.DOWN:
                    self.assertEqual(result[0], sum(source[:2]+source[16:18])/4)
                elif name == optical.UP:
                    self.assertEqual(result[0], 2*source[0])
                    self.assertEqual(result[37], 2*source[-1])
                else:
                    self.assertEqual(result[0], source[0])
                    self.assertEqual(result[1], (3*source[0]+source[1])/4)

    def test_temporal_and_spatial_derivatives(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h40a")
        a, b = [case["bufs"][key]["texture"]["rgba_f32"][::4] for key in ("x", "y")]
        outputs = case["check_buffers"]
        self.assertEqual(outputs["dt"]["f32"], [y-x for x, y in zip(a, b, strict=True)])

        def mean(x, y):
            i = min(7, max(0, x))+8*min(3, max(0, y))
            return (a[i]+b[i])/2

        for x in range(8):
            for y in range(4):
                for i, j, out in ((0, 1, outputs["gy"]), (1, 0, case["check"])):
                    near = mean(x+i, y+j)-mean(x-i, y-j)
                    far = mean(x+2*i, y+2*j)-mean(x-2*i, y-2*j)
                    self.assertEqual(out["f32"][8*y+x], (8*near-far)/12)

    def test_jacobi_outputs_satisfy_both_flow_equations(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h40b")
        dx, dy, dt, u, v = [case["bufs"][key]["f32"] for key in ("dx", "dy", "dt", "u", "v")]
        a, b = case["check"]["f32"], case["check_buffers"]["w"]["f32"]
        for i in range(192):
            residual = dx[i]*a[i]+dy[i]*b[i]+dt[i]
            neighbors = [j for j in range(192) if abs(i % 32-j % 32)+abs(i//32-j//32) == 1]
            for field, gradient, new in ((u, dx, a), (v, dy, b)):
                mean = (sum(field[j] for j in neighbors)+(4-len(neighbors))*field[i])/4
                self.assertEqual(3*(mean-new[i]), gradient[i]*residual)
