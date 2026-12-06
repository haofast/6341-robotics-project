"""Offline stage ordering and measured-heading checks; never touches hardware."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from grasp_orientation import heading_error_degrees
from run_moveit_empty import load_plan, verify_heading
from trace_perimeter import JOINTS


class PreTurnTests(unittest.TestCase):
    def test_turns_precede_both_translations_and_old_plans_still_load(self):
        labels = ['Clearance', 'OrientPickup', 'Standoff', 'Descent', 'Lift',
                  'OrientPlace', 'Transfer', 'Place', 'Retreat']
        def stage(label):
            return {'stage': label, 'joint_names': list(JOINTS),
                    'points': [{'seconds': 0, 'rad': [0.]*5}, {'seconds': .2, 'rad': [0.]*5}]}
        data = {'pre_rotate': True, 'neighbor_aware': True, 'destination': '0,1',
                'stages': [stage(label) for label in labels]}
        self.assertEqual([s[0] for s in load_plan(data)], labels)
        with_clearance = {**data, 'stages': data['stages'][:5] + [stage('ClearancePlace')] + data['stages'][5:]}
        self.assertEqual([s[0] for s in load_plan(with_clearance)], labels[:5] + ['ClearancePlace'] + labels[5:])
        auto = {**data, 'automatic_start': True, 'stages': [stage('AutoStart')] + data['stages']}
        self.assertEqual([s[0] for s in load_plan(auto)], ['AutoStart'] + labels)
        data['stages'][1], data['stages'][2] = data['stages'][2], data['stages'][1]
        with self.assertRaises(ValueError):
            list(load_plan(data))
        old = {'stages': [stage(label) for label in ('Standoff', 'Descent', 'Lift')]}
        self.assertEqual(len(list(load_plan(old))), 3)

    def test_quarter_turn_is_90_degrees_in_board_space(self):
        self.assertAlmostEqual(heading_error_degrees([0, 1], [1, 0]), 90)
        self.assertAlmostEqual(heading_error_degrees([-1, 0], [1, 0]), 0)
        angle = np.deg2rad(1)
        self.assertAlmostEqual(heading_error_degrees([np.cos(angle), np.sin(angle)], [1, 0]), 1)

    def robot(self):
        robot = Mock()
        robot.get_observation.return_value = {f'{name}.pos': 0 for name in JOINTS}
        return robot

    def pose(self, degrees):
        angle = np.deg2rad(degrees)
        matrix = np.eye(4)
        matrix[:2, 0] = [np.cos(angle), np.sin(angle)]
        return matrix

    def test_encoder_heading_is_checked_and_held_until_settled(self):
        robot = self.robot()
        model = SimpleNamespace(forward_kinematics=Mock(side_effect=[self.pose(6), self.pose(1)]))
        action = {'wrist_roll.pos': 0}
        with patch('run_moveit_empty.time.monotonic', side_effect=[0, .1]), \
                patch('run_moveit_empty.time.sleep'):
            verify_heading(robot, model, [1, 0], action, 'OrientPickup')
        robot.send_action.assert_called_once_with(action)

    def test_incorrect_heading_stops_before_next_move(self):
        robot = self.robot()
        model = SimpleNamespace(forward_kinematics=Mock(return_value=self.pose(6)))
        with patch('run_moveit_empty.time.monotonic', side_effect=[0, 3]):
            with self.assertRaisesRegex(RuntimeError, 'next movement was not started'):
                verify_heading(robot, model, [1, 0], {}, 'Before Descent')
        robot.send_action.assert_not_called()


if __name__ == '__main__':
    unittest.main()
