"""Test bounded control paths without a device or external progress."""
import unittest

import control_cases as control
import hardware


class ControlTests(unittest.TestCase):
    def fixture(self, group):
        (_, name, _, case, _), = hardware.fixtures(hardware.HERE, group)
        return name, case

    def test_ready_cannot_wait_for_an_external_writer(self):
        name, case = self.fixture("h62c")
        path = control.Control(name, case)
        path.event("fence")
        for lane in range(32):
            path.event((lane, "z", 0, 4, False))
        self.assertRaises(ValueError, path.finish)
        path.event("fence")
        path.finish()
        case["bufs"]["z"]["u32"][0] = 0
        self.assertRaises(ValueError, control.Control, name, case)

    def test_timeout_checks_ticks_flag_and_final_poll(self):
        name, case = self.fixture("h62e")
        self.assertEqual(case["check"]["u32"], [2+8*11, 0])
        self.assertEqual(case["check_buffers"]["w"]["u32"], [1])
        self.assertLess(min(case["bufs"]), "w")
        path = control.Control(name, case)

        def poll():
            path.event("fence")
            path.event((0, "x", 0, 4, False))
            path.event("fence")

        for _ in range(8):
            poll()
        path.event((0, "z", 0, 4, True))
        path.event((0, "z", 4, 4, True))
        poll()
        path.event((0, "w", 0, 1, True))
        path.finish()
        self.assertRaises(ValueError, path.event, "fence")

    def test_unreachable_assertion_and_no_writes(self):
        name, case = self.fixture("h62d")
        path = control.Control(name, case)
        path.finish()
        self.assertRaises(ValueError, path.event, (0, "z", 0, 4, True))
        case["params"][0]["u32"] -= 1
        self.assertRaises(ValueError, control.Control, name, case)
