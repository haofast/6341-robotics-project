"""Physical-reference orientation tests with a simulated arm, without USB access."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from calibrate_board_orientation import save_reference
from grasp_orientation import calibrated_board, jaw_directions, board_directions, orient_grasp
from test_grasp_orientation import HeadingModel, heading_poses
from trace_perimeter import joint_vector


class BoardOrientationCalibrationTests(unittest.TestCase):
    def test_measured_board_direction_overrides_model_estimate_only_for_orientation(self):
        poses, model = heading_poses(), HeadingModel()
        board = {'rows': 3, 'columns': 6}
        original = copy.deepcopy(poses)
        # This simulated physical alignment is 45 degrees in model coordinates,
        # whereas cell positions alone estimate a 90-degree column direction.
        measured = poses['0,1']['grasp']
        with tempfile.TemporaryDirectory() as directory:
            setup = Path(directory)
            save_reference(setup, {'board': board}, measured, 'columns', model, poses, 'test')
            calibrated = calibrated_board(board, setup)
            directions = jaw_directions(poses, calibrated, model)
            np.testing.assert_allclose(directions['columns'], [2**-.5, 2**-.5], atol=1e-6)
            self.assertAlmostEqual(np.dot(directions['rows'], directions['columns']), 0)
            np.testing.assert_allclose(board_directions(poses, calibrated, model)['columns'], [0, 1], atol=1e-6)
            for key in poses:
                adjusted = orient_grasp(poses[key], tuple(map(int, key.split(','))), 'columns',
                                        poses, calibrated, model, (np.full(5, -180.), np.full(5, 180.)))
                heading = model.forward_kinematics(joint_vector(adjusted['grasp']))[:2, 0]
                self.assertGreater(abs(np.dot(heading, directions['columns'])), .999)
            self.assertEqual(poses, original)

    def test_stale_or_corrupt_reference_is_rejected(self):
        poses, model = heading_poses(), HeadingModel()
        board = {'rows': 3, 'columns': 6}
        with tempfile.TemporaryDirectory() as directory:
            setup = Path(directory)
            save_reference(setup, {'board': board}, poses['0,1']['grasp'], 'columns', model, poses, 'test')
            with self.assertRaisesRegex(ValueError, 'Board setup changed'):
                calibrated_board({'rows': 3, 'columns': 8}, setup)
            path = setup / 'gripper_orientation.json'
            data = json.loads(path.read_text())
            data['column_direction_base'] = [0, 0]
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'Invalid measured jaw direction'):
                calibrated_board(board, setup)

    def test_rows_reference_also_produces_perpendicular_board_axes(self):
        poses, model = heading_poses(), HeadingModel()
        board = {'rows': 3, 'columns': 6}
        with tempfile.TemporaryDirectory() as directory:
            setup = Path(directory)
            save_reference(setup, {'board': board}, poses['0,1']['grasp'], 'rows', model, poses, 'test')
            directions = jaw_directions(poses, calibrated_board(board, setup), model)
            self.assertGreater(abs(np.dot(directions['rows'], [2**-.5, 2**-.5])), .999)
            self.assertAlmostEqual(np.dot(directions['rows'], directions['columns']), 0)


if __name__ == '__main__':
    unittest.main()
