"""Check correction direction, shared placement behavior, and raw-pose preservation."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cell_corrections import corrected_pose, load_corrections
from test_grasp_orientation import HeadingModel, heading_poses
from trace_perimeter import JOINTS, joint_vector


class CorrectionTests(unittest.TestCase):
    def test_forward_right_are_board_mm_and_height_is_preserved(self):
        poses = heading_poses()
        raw = copy.deepcopy(poses)
        model = HeadingModel()
        corrections = {'0,0': {'forward_mm': 7, 'right_mm': 4}}
        corrected = corrected_pose((0, 0), poses['0,0'], poses, {'rows': 3, 'columns': 6}, model,
                                   (np.full(5, -180.), np.full(5, 180.)), corrections)
        before = model.forward_kinematics(joint_vector(poses['0,0']['grasp']))
        after = model.forward_kinematics(joint_vector(corrected['grasp']))
        np.testing.assert_allclose((after[:3, 3] - before[:3, 3]) * 1000, [7, -4, 0], atol=.5)
        self.assertEqual(poses, raw)
        self.assertEqual(corrected['grasp']['gripper.pos'], raw['0,0']['grasp']['gripper.pos'])

    def test_invalid_corrections_fail_instead_of_silently_moving(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(load_corrections(directory), {})
            path = Path(directory) / 'cell_corrections.json'
            for value in (float('nan'), True, '7'):
                path.write_text(json.dumps({'cells': {'0,0': {'right_mm': value}}}))
                with self.assertRaises(ValueError):
                    load_corrections(directory)

    def test_repeated_placement_plans_apply_once_to_raw_pose(self):
        from moveit_pick import adjusted_placement_pose

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / 'workspace.json'
            board = {'rows': 3, 'columns': 6}
            workspace.write_text(json.dumps({'board': board}))
            (Path(directory) / 'cell_corrections.json').write_text(json.dumps({
                'cells': {'0,0': {'forward_mm': 7, 'right_mm': 4}}}))
            args = SimpleNamespace(workspace=workspace, drop=[0, 0], drop_layer=0, lift_mm=60,
                                   drop_opening_axis=None, drop_row_offset=None, drop_column_offset=None,
                                   drop_raise_mm=None, drop_row_raise_mm=None)
            poses, model = heading_poses(), HeadingModel()
            raw = copy.deepcopy(poses)
            limits = (np.full(5, -180.), np.full(5, 180.))
            with patch('pick_block.plan_pick', return_value=(np.zeros(5), None, None, None, None)):
                first, _ = adjusted_placement_pose(args, poses, model, limits)
                second, _ = adjusted_placement_pose(args, poses, model, limits)
            original = model.forward_kinematics(joint_vector(raw['0,0']['grasp']))
            result = model.forward_kinematics(joint_vector(first['grasp']))
            np.testing.assert_allclose((result[:3, 3] - original[:3, 3]) * 1000, [7, -4, 0], atol=.5)
            np.testing.assert_allclose(joint_vector(first['grasp']), joint_vector(second['grasp']))
            self.assertEqual(poses, raw)


if __name__ == '__main__':
    unittest.main()
