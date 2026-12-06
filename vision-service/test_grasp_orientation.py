"""Neighbor selection and offset compensation checks; no hardware access."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from grasp_orientation import board_directions, opening_axis, orient_grasp
from trace_perimeter import JOINTS


class HeadingModel:
    """Base rotation plus wrist rotation both contribute to world jaw heading."""
    def forward_kinematics(self, q):
        angle = np.deg2rad(q[3] + q[4])
        c, s = np.cos(angle), np.sin(angle)
        pose = np.eye(4)
        pose[:3, :3] = [[c, s, 0], [s, -c, 0], [0, 0, -1]]
        pose[:3, 3] = np.asarray(q[:3]) / 100
        return pose


def heading_poses():
    return {key: {"grasp": dict(zip((f"{n}.pos" for n in JOINTS), values), **{"gripper.pos": 12}),
                  "lift_mm": 60, "gripper_open": 35}
            for key, values in {"0,0": [10, 0, 1, 0, 20], "0,1": [10, 4, 1, 50, -5],
                                "1,0": [14, 0, 1, -30, 35]}.items()}


class OrientationTests(unittest.TestCase):
    def test_board_directions_remain_perpendicular_despite_teaching_skew(self):
        poses = heading_poses()
        poses["1,0"]["grasp"]["shoulder_lift.pos"] = 1  # Skew the taught row vector.
        directions = board_directions(poses, {"rows": 3, "columns": 6}, HeadingModel())
        self.assertAlmostEqual(np.dot(directions["rows"], directions["columns"]), 0)
        np.testing.assert_allclose(directions["columns"], [0, 1], atol=1e-8)

    def test_world_alignment_is_recomputed_at_each_destination(self):
        model, poses = HeadingModel(), heading_poses()
        board = {"rows": 3, "columns": 6}
        limits = (np.full(5, -180.), np.full(5, 180.))
        headings = []
        for key in ("0,0", "0,1", "1,0"):
            selected = orient_grasp(poses[key], tuple(map(int, key.split(','))),
                                    "columns", poses, board, model, limits)
            q = [selected["grasp"][f"{n}.pos"] for n in JOINTS]
            actual = model.forward_kinematics(q)
            headings.append(actual[:2, 0])
            self.assertGreater(abs(actual[1, 0]), .999)
            np.testing.assert_allclose(actual[:3, 3],
                                       model.forward_kinematics([poses[key]["grasp"][f"{n}.pos"]
                                                                for n in JOINTS])[:3, 3], atol=.003)
        for heading in headings[1:]:
            self.assertGreater(abs(np.dot(headings[0], heading)), .999)

    def test_destination_is_grid_aligned_even_without_neighbor_axis(self):
        from moveit_pick import adjusted_placement_pose

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace.json"
            workspace.write_text(json.dumps({"board": {"rows": 3, "columns": 6}}))
            args = SimpleNamespace(workspace=workspace, drop=[0, 1], drop_layer=0,
                                   lift_mm=60, drop_opening_axis=None, drop_row_offset=None,
                                   drop_column_offset=None, drop_raise_mm=None, drop_row_raise_mm=None)
            with patch("moveit_pick.orient_grasp", wraps=orient_grasp) as align, \
                    patch("pick_block.plan_pick", return_value=(np.zeros(5), None, None, None, None)):
                adjusted_placement_pose(args, heading_poses(), HeadingModel(),
                                        (np.full(5, -180.), np.full(5, 180.)))
            self.assertEqual(align.call_args.args[2], "columns")

    def test_neighbors_in_either_sign_block_that_whole_axis(self):
        self.assertEqual(opening_axis((1, 2), {(1, 1, 0)}), "rows")
        self.assertEqual(opening_axis((1, 2), {(1, 3, 0)}), "rows")
        self.assertEqual(opening_axis((1, 2), {(0, 2, 0), (2, 2, 0)}), "columns")

    def test_both_axes_fail_and_diagonal_does_not_block(self):
        with self.assertRaisesRegex(ValueError, "both axes"):
            opening_axis((1, 2), {(1, 3, 0), (0, 2, 0)})
        self.assertIsNone(opening_axis((1, 2), {(0, 3, 0)}))

    def test_higher_stack_blocks_but_lower_layer_does_not(self):
        self.assertEqual(opening_axis((1, 2), {(1, 3, 2)}, layer=1), "rows")
        self.assertIsNone(opening_axis((1, 2), {(1, 3, 0)}, layer=1))

    def test_source_is_vacated_before_destination_is_checked(self):
        source = (1, 2, 0)
        occupied = {source, (0, 3, 0)}
        self.assertEqual(opening_axis((1, 3), occupied - {source}), "columns")

    def test_turning_preserves_tool_center_with_wrist_offset(self):
        class OffsetModel:
            def forward_kinematics(self, q):
                angle = np.deg2rad(q[-1])
                c, s = np.cos(angle), np.sin(angle)
                pose = np.eye(4)
                pose[:3, :3] = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])
                pose[:3, 3] = np.asarray(q[:3]) / 100 + pose[:3, :3] @ np.array([0.008, 0, 0])
                return pose

        def taught(q):
            return {"grasp": dict(zip((f"{name}.pos" for name in JOINTS), q), **{"gripper.pos": 12}),
                    "gripper_open": 35, "lift_mm": 60}

        model = OffsetModel()
        poses = {"0,0": taught([0, 0, 0, 0, 0]), "1,0": taught([0, 4, 0, 0, 0])}
        original = copy.deepcopy(poses)
        result = orient_grasp(poses["0,0"], (0, 0), "rows", poses,
                              {"rows": 3, "columns": 6}, model,
                              (np.full(5, -180.), np.full(5, 180.)))
        before = model.forward_kinematics([0, 0, 0, 0, 0])
        after = model.forward_kinematics([result["grasp"][f"{n}.pos"] for n in JOINTS])
        np.testing.assert_allclose(after[:3, 3], before[:3, 3], atol=0.003)
        self.assertGreater(abs(after[1, 0]), 0.99)
        self.assertEqual(poses, original)
        self.assertEqual(result["grasp"]["gripper.pos"], 12)


if __name__ == "__main__":
    unittest.main()
