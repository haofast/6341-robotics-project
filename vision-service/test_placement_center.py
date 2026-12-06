"""Rotation should preserve the placement center, including a lateral tool offset."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from grasp_orientation import orient_grasp, placement_center_offset
from test_grasp_orientation import HeadingModel, heading_poses
from trace_perimeter import joint_vector


class PlacementCenterTests(unittest.TestCase):
    def test_verified_cell_can_disable_estimate_without_changing_other_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'placement_calibration.json'
            path.write_text(json.dumps({'gripper_center_offset_mm': [10, -5, 0],
                                       'gripper_center_offsets_mm': {'2,2': [0, 0, 0]}}))
            np.testing.assert_array_equal(placement_center_offset(directory, (2,2)), np.zeros(3))
            np.testing.assert_allclose(placement_center_offset(directory, (1,1)), [.01, -.005, 0])
            np.testing.assert_allclose(placement_center_offset(directory), [.01, -.005, 0])

    def test_xy_calibration_does_not_change_release_height_for_tilted_tool(self):
        class TiltedModel(HeadingModel):
            def forward_kinematics(self, q):
                def rz(degrees):
                    a = np.deg2rad(degrees)
                    return np.array([[np.cos(a), -np.sin(a), 0],
                                     [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                a = np.deg2rad(20)
                ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
                pose = super().forward_kinematics(q)
                pose[:3, :3] = rz(q[3]) @ ry @ rz(q[4]) @ np.diag([1, -1, -1])
                return pose

        model, poses = TiltedModel(), heading_poses()
        poses['0,0']['grasp']['wrist_roll.pos'] = 0
        offset = np.array([.01, .005, 0])
        original = model.forward_kinematics(joint_vector(poses['0,0']['grasp']))
        adjusted = orient_grasp(poses['0,0'], (0, 0), 'columns', poses,
                                {'rows': 3, 'columns': 6}, model,
                                (np.full(5, -180.), np.full(5, 180.)), center_offset_m=offset)
        target = model.forward_kinematics(joint_vector(adjusted['grasp']))
        self.assertAlmostEqual(target[2, 3], original[2, 3], places=5)
        np.testing.assert_allclose((target[:3, 3] + target[:3, :3] @ offset)[:2],
                                   (original[:3, 3] + original[:3, :3] @ offset)[:2], atol=.0005)

    def test_quarter_turn_preserves_center_instead_of_only_tool_origin(self):
        model, poses = HeadingModel(), heading_poses()
        poses['0,0']['grasp']['wrist_roll.pos'] = 0
        offset = np.array([.010, .005, 0.])
        original = model.forward_kinematics(joint_vector(poses['0,0']['grasp']))
        adjusted = orient_grasp(poses['0,0'], (0, 0), 'columns', poses,
                                {'rows': 3, 'columns': 6}, model,
                                (np.full(5, -180.), np.full(5, 180.)), center_offset_m=offset)
        target = model.forward_kinematics(joint_vector(adjusted['grasp']))
        np.testing.assert_allclose(target[:3, 3] + target[:3, :3] @ offset,
                                   original[:3, 3] + original[:3, :3] @ offset, atol=.0005)
        self.assertGreater(np.linalg.norm(target[:2, 3] - original[:2, 3]), .01)

    def test_unchanged_orientation_keeps_the_original_position(self):
        model, poses = HeadingModel(), heading_poses()
        poses['0,0']['grasp']['wrist_roll.pos'] = 0
        adjusted = orient_grasp(poses['0,0'], (0, 0), 'rows', poses,
                                {'rows': 3, 'columns': 6}, model,
                                (np.full(5, -180.), np.full(5, 180.)), center_offset_m=[.01, .005, 0])
        np.testing.assert_allclose(joint_vector(adjusted['grasp']), joint_vector(poses['0,0']['grasp']), atol=.0001)

    def test_configuration_has_explicit_tool_frame_units_and_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            np.testing.assert_array_equal(placement_center_offset(directory), np.zeros(3))
            path = Path(directory) / 'placement_calibration.json'
            path.write_text(json.dumps({'gripper_center_offset_mm': [10, -5, 0]}))
            np.testing.assert_allclose(placement_center_offset(directory), [.01, -.005, 0])
            for value in ([1, 2], [1, float('nan'), 0], [True, 0, 0]):
                path.write_text(json.dumps({'gripper_center_offset_mm': value}))
                with self.assertRaises(ValueError):
                    placement_center_offset(directory)


if __name__ == '__main__':
    unittest.main()
