"""Offline checks for calibration-point visits. Never connects to hardware."""

from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import check_taught_cells as check


class TaughtCellTests(unittest.TestCase):
    def test_quarter_turn_adds_a_second_raised_visit_to_the_same_cell(self):
        grasp = {f'{n}.pos': 0. for n in check.JOINTS}
        original = {'grasp': grasp, 'gripper_open': 20.}
        turned = {'grasp': dict(grasp, **{'wrist_roll.pos': 90.}), 'gripper_open': 20.}
        model = SimpleNamespace(forward_kinematics=lambda q: np.eye(4))

        def pickup(pose, *unused):
            q = check.joint_vector(pose['grasp'])
            hover = q.copy()
            hover[0] += 10
            return hover, 20., 5., [(0, None, q)], [(0, None, hover)]

        with patch.object(check, 'corrected_pose', return_value=original), \
                patch.object(check, 'jaw_directions', return_value={'columns': [1, 0], 'rows': [0, 1]}), \
                patch.object(check, 'orient_grasp', return_value=turned) as orient, \
                patch.object(check, 'plan_pick', side_effect=pickup), \
                patch.object(check, 'plan_origin_move', side_effect=lambda a,b,*x,**kw: [(0,None,b)]):
            plans = check.prepare_cells({'board': {'rows': 1, 'columns': 1}}, {'0,0': original},
                                        model, None, check_turn=True, center_offset=[.01,0,0])
        self.assertEqual([p['cell'] for p in plans], [(0,0), (0,0)])
        self.assertEqual(orient.call_args.args[2], 'rows')
        self.assertEqual(orient.call_args.kwargs['center_offset_m'], [.01,0,0])
        self.assertEqual(plans[0]['grasp'][-1], 0.)
        self.assertEqual(plans[1]['grasp'][-1], 90.)
        np.testing.assert_allclose(plans[0]['up'][-1], plans[0]['hover'])
        np.testing.assert_allclose(plans[1]['down'][0], plans[1]['hover'])

    def test_smooth_path_preserves_endpoints_and_speed_cap(self):
        knots = np.array([[0, 0, 0, 0, 0], [10, -5, 2, 0, 1], [15, -8, 0, 0, 3]])
        samples = np.array(list(check.smooth_samples(knots, 15)))
        np.testing.assert_allclose(samples[0], knots[0])
        np.testing.assert_allclose(samples[-1], knots[-1])
        self.assertLessEqual(np.max(abs(np.diff(samples, axis=0))) / check.PERIOD, 15.001)
        stationary = list(check.smooth_samples(np.zeros((3, 5)), 15))
        self.assertEqual(len(stationary), 1)

    def test_missing_taught_cell_fails_before_planning(self):
        with self.assertRaisesRegex(ValueError, 'no taught grasp'):
            check.prepare_cells({'board': {'rows': 3, 'columns': 6}}, {}, None, None)

    def test_all_cells_are_visited_with_open_gripper_and_final_torque_release(self):
        class Robot:
            is_connected = False
            is_calibrated = True
            q = np.zeros(5)
            actions = []

            def connect(self, **kwargs):
                self.is_connected = True

            def get_observation(self):
                return {f'{n}.pos': float(v) for n, v in zip(check.JOINTS, self.q)}

            def send_action(self, action):
                self.actions.append(action.copy())
                self.q = np.array([action[f'{n}.pos'] for n in check.JOINTS])

            def disconnect(self):
                self.is_connected = False

        class Preview:
            def __init__(self, *args):
                self.pauses = []

            def pause(self, prompt, cell):
                self.pauses.append(cell)

            def poll(self):
                pass

            def close(self):
                pass

        from pathlib import Path
        plans = []
        for column in range(2):
            hover, grasp = np.full(5, column * 2.), np.full(5, column * 2. + 1.)
            plans.append({'cell': (0, column), 'hover': hover, 'grasp': grasp, 'open': 20.,
                          'down': np.array([hover, grasp]), 'up': np.array([grasp, hover])})
        robot = Robot()
        preview = Preview()
        args = SimpleNamespace(setup=Path('/tmp'), no_camera=True, port='fake', robot_id='fake', speed=15.)
        with patch.object(check, 'follower', return_value=robot), \
                patch.object(check, 'Preview', return_value=preview), \
                patch.object(check, 'plan_origin_move', side_effect=lambda a, b, *args, **kw: [(0, None, b)]), \
                patch.object(check.time, 'sleep'), \
                patch.object(check.sys, 'stdin', SimpleNamespace(isatty=lambda: True)), \
                patch('builtins.input', return_value=''), \
                patch.object(check, 'release_torque') as release, \
                redirect_stdout(io.StringIO()):
            check.execute(plans, args, None, None)
        self.assertEqual(preview.pauses, [(0, 0), (0, 0), (0, 0), (0, 1), (0, 1)])
        for plan in plans:
            self.assertTrue(any(np.allclose([a[f'{n}.pos'] for n in check.JOINTS], plan['grasp'])
                                for a in robot.actions))
        self.assertTrue(all(a['gripper.pos'] == 20 for a in robot.actions))
        np.testing.assert_allclose(robot.q, plans[-1]['hover'])
        release.assert_called_once_with(robot)
        self.assertFalse(robot.is_connected)


if __name__ == '__main__':
    unittest.main()
