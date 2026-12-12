import unittest

from native_kir import Map


class TestMap(unittest.TestCase):
    def test_saxpy(self):
        for target in ("cpu", "g13-sim"):
            with Map(target) as k:
                k.compile(k.fma(k.alpha, k.x, k.y))
                self.assertEqual(k.run([1, 2, 3], [1, 1, 1], 2), [3, 5, 7])
                self.assertEqual(k.run([3], [4], -2), [-2])
                with self.assertRaises(ValueError):
                    k.run([1], [])

    def test_arithmetic(self):
        with Map() as k:
            k.compile(k.add(k.mul(k.x, k.y), k.alpha))
            self.assertEqual(k.run([2], [3], 4), [10])


if __name__ == "__main__":
    unittest.main()
