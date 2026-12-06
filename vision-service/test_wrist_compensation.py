"""Regression: fixed endpoint headings must stay fixed through changing arm tilt."""

import math
import unittest

from grasp_orientation import compensated_roll, heading_error_degrees


def axes(pan, tilt):
    p, t = math.radians(pan), math.radians(tilt)
    return ([math.cos(p)*math.cos(t), math.sin(p)*math.cos(t)],
            [-math.sin(p), math.cos(p)])


def heading(u, v, roll):
    return [u[i]*math.cos(roll) + v[i]*math.sin(roll) for i in (0, 1)]


class WristCompensationTests(unittest.TestCase):
    def test_compensates_for_pan_and_flex_during_the_whole_motion(self):
        desired = math.radians(26.8)
        direction = [math.cos(desired), math.sin(desired)]
        lower, upper = math.radians(-157), math.radians(163)
        u, v = axes(-3.3, 54.5)
        first = compensated_roll(u, v, direction, 0, lower, upper)
        u, v = axes(-18.2, -9.8)
        last = compensated_roll(u, v, direction, first, lower, upper)
        previous, naive_errors = first, []
        for i in range(41):
            t = i/40
            u, v = axes(-3.3 + t*(-18.2+3.3), 54.5 + t*(-9.8-54.5))
            roll = compensated_roll(u, v, direction, previous, lower, upper)
            self.assertLess(heading_error_degrees(heading(u, v, roll), direction), 1e-6)
            naive_errors.append(heading_error_degrees(heading(u, v, first+t*(last-first)), direction))
            previous = roll
        self.assertGreater(max(naive_errors), 1)

    def test_respects_limits_and_handles_opposed_jaw_directions(self):
        roll = compensated_roll([1, 0], [0, 1], [1, 0], math.radians(150),
                                math.radians(-10), math.radians(190))
        self.assertAlmostEqual(math.degrees(roll), 180)
        with self.assertRaisesRegex(ValueError, 'wrist-roll limits'):
            compensated_roll([1, 0], [0, 1], [0, 1], 0, math.radians(-10), math.radians(10))

    def test_vertical_jaw_projection_is_not_accepted_as_aligned(self):
        with self.assertRaises(ValueError):
            compensated_roll([0, 0], [0, 1], [1, 0], 0, -math.pi, math.pi)


if __name__ == '__main__':
    unittest.main()
