import unittest

from block_planning import accessible, plan_blocks, read_blocks


def layout(items):
    return {"blocks": [dict(color=c, posX=x, posY=y, posZ=z) for c, x, y, z in items]}


class PlanningTests(unittest.TestCase):
    def test_four_block_rearrangement(self):
        initial = layout([("red", 3, 0, 2), ("green", 2, 0, 2),
                          ("blue", 2, 0, 1), ("pink", 1, 0, 2)])
        target = layout([("red", 1, 0, 1), ("green", 1, 1, 2),
                         ("blue", 2, 0, 2), ("pink", 1, 0, 2)])
        moves = plan_blocks(initial, target)
        self.assertEqual(len(moves), 5)
        state = set(read_blocks(initial))
        frontier = -1
        for move in moves:
            source = tuple(move["from"][k] for k in ("posX", "posY", "posZ"))
            destination = tuple(move["to"][k] for k in ("posX", "posY", "posZ"))
            occupied = {b[1:] for b in state}
            self.assertTrue(accessible(source, occupied))
            state.remove((move["color"], *source))
            remaining = {b[1:] for b in state}
            self.assertNotIn(destination, remaining)
            self.assertTrue(accessible(destination, remaining))
            if destination[1]:
                self.assertIn((destination[0], destination[1] - 1, destination[2]), remaining)
            if move["placement"] == "final":
                self.assertGreaterEqual(destination[1], frontier)
                frontier = destination[1]
            state.add((move["color"], *destination))
        self.assertEqual(state, set(read_blocks(target)))

    def test_neighbors_on_one_axis_allowed_both_axes_blocked(self):
        position = (2, 0, 1)
        self.assertTrue(accessible(position, {(1, 0, 1), (3, 0, 1)}))
        self.assertFalse(accessible(position, {(1, 0, 1), (2, 0, 2)}))
        self.assertFalse(accessible(position, {(2, 1, 1)}))

    def test_unsupported_targets_rejected(self):
        with self.assertRaisesRegex(ValueError, "support"):
            plan_blocks(layout([("red", 0, 0, 0)]), layout([("red", 1, 1, 1)]))

    def test_identical_color_blocks_are_interchangeable(self):
        initial = layout([("red", 0, 0, 0), ("red", 5, 0, 2)])
        self.assertEqual(plan_blocks(initial, initial), [])

    def test_deadlock_is_reported(self):
        # Every cube in a 2x2 square has neighbors along both axes.
        initial = layout([("red", 0, 0, 0), ("green", 1, 0, 0),
                          ("blue", 0, 0, 1), ("pink", 1, 0, 1)])
        target = layout([("green", 0, 0, 0), ("red", 1, 0, 0),
                         ("blue", 0, 0, 1), ("pink", 1, 0, 1)])
        with self.assertRaisesRegex(ValueError, "No legal sequence"):
            plan_blocks(initial, target)


if __name__ == "__main__":
    unittest.main()
