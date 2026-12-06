"""Regressions for level travel and the accepted-error handoff between stages."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cartesian_approach import level_route
from test_grasp_orientation import HeadingModel, heading_poses
from trace_perimeter import JOINTS, joint_vector
import run_moveit_empty as replay


class LevelApproachTests(unittest.TestCase):
    def test_transit_refinement_follows_existing_joint_branch(self):
        from moveit_pick import refine_transit_knots

        # A sparse, reachable five-joint route must not become a straight
        # interpolation between only its endpoints (which loses its bend).
        knots = np.deg2rad([[0, 0, 0, 0, 0], [2, -1, 1, 0, 3], [3, 1, 2, 0, 2]])
        refined = np.asarray(refine_transit_knots(knots))
        np.testing.assert_allclose(refined[0], knots[0])
        np.testing.assert_allclose(refined[-1], knots[-1])
        self.assertTrue(any(np.allclose(point, knots[1]) for point in refined))
        self.assertLessEqual(np.max(abs(np.diff(refined, axis=0))), np.deg2rad(.25)+1e-12)
        for point in refined:
            self.assertTrue(any(np.all(point >= np.minimum(a, b)-1e-12) and
                                np.all(point <= np.maximum(a, b)+1e-12)
                                for a, b in zip(knots, knots[1:])))

    def test_transit_refinement_rejects_invalid_sampling_steps(self):
        from moveit_pick import refine_transit_knots

        for step in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                refine_transit_knots([[0]*5, [1]*5], step)

    def test_failed_direct_route_automatically_plans_raised_staging(self):
        from moveit_pick import prepare

        model = HeadingModel()
        observed = {f'{n}.pos': float(q) for n, q in zip(JOINTS, [10, 4, 10, 0, -45])}
        def pickup(pose, *unused):
            grasp = joint_vector(pose['grasp'])
            hover = grasp.copy()
            hover[2] += pose['lift_mm']/10
            return hover, 35, 12, [(1, model.forward_kinematics(grasp)[:3, 3], grasp)], \
                [(2, model.forward_kinematics(hover)[:3, 3], hover)]

        def line(edge, label, start, end, seed, *unused, **kwargs):
            q = seed.copy()
            q[:3] = np.asarray(end)*100
            return [(edge, end, q)]

        calls = 0
        def route(start, target, *unused):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ValueError('Direct route rejected')
            return np.array([start, target])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'workspace.json').write_text(json.dumps({'board': {'rows': 3, 'columns': 6}}))
            (root/'pickup_poses.json').write_text(json.dumps(heading_poses()))
            (root/'corners.json').write_text(json.dumps({'origin': dict(zip(
                (f'{n}.pos' for n in JOINTS), [10, -4, 1, 0, 0]))}))
            args = SimpleNamespace(workspace=root/'workspace.json', pickup_poses=root/'pickup_poses.json',
                                   corner_poses=root/'corners.json', row=0, column=1, pick_layer=0,
                                   pick_from_placement=False, pick_opening_axis='columns', drop=None,
                                   drop_layer=0, lift_mm=40, current_start=True, port='fake', robot_id='fake')
            output = root/'targets.json'
            with patch('lerobot.model.kinematics.RobotKinematics', return_value=model), \
                    patch('trace_perimeter.read_pose', return_value=observed), \
                    patch('trace_perimeter.joint_limits', return_value=(np.full(5, -180.), np.full(5, 180.))), \
                    patch('trace_perimeter.plan_line', side_effect=line), \
                    patch('pick_block.plan_pick', side_effect=pickup), \
                    patch('cartesian_approach.level_route', side_effect=route), \
                    redirect_stdout(io.StringIO()):
                prepare(args, '0,1', output)
            data = json.loads(output.read_text())
            self.assertTrue(data['automatic_start'])
            np.testing.assert_allclose(np.rad2deg(data['targets_rad']['origin']), joint_vector(observed))
            self.assertIn('auto_start', data['targets_rad'])
            self.assertEqual(calls, 2)
            self.assertTrue(output.with_name('targets-start.json').exists())

    def test_route_holds_height_while_repositioning_over_the_grid(self):
        start, target = np.array([10, 0, 6, 0, 90.]), np.array([12, 4, 6, 0, 90.])
        model = HeadingModel()
        route = level_route(start, target, [0, 1], model, (np.full(5, -180.), np.full(5, 180.)))
        np.testing.assert_allclose(route[0], start)
        np.testing.assert_allclose(route[-1], target)
        points = np.array([model.forward_kinematics(q)[:3, 3] for q in route])
        np.testing.assert_allclose(points[:, 2], .06, atol=.001)
        line = points[-1, :2]-points[0, :2]
        delta = points[:, :2]-points[0, :2]
        self.assertLess(np.max(abs(delta[:, 0]*line[1]-delta[:, 1]*line[0])), 1e-6)

    def test_diagonal_lowering_is_not_accepted_as_level_travel(self):
        with self.assertRaisesRegex(ValueError, 'travel height'):
            level_route(np.array([10, 0, 6, 0, 90.]), np.array([12, 4, 3, 0, 90.]),
                        [0, 1], HeadingModel(), (np.full(5, -180.), np.full(5, 180.)))

    def test_accepted_2_04_degree_endpoint_can_start_the_next_stage(self):
        class Robot:
            is_connected = False
            is_calibrated = True
            sends = 0

            def connect(self, **kwargs):
                self.is_connected = True

            def disconnect(self):
                self.is_connected = False

            def get_observation(self):
                values = {f'{name}.pos': 0. for name in replay.JOINTS}
                if self.sends:
                    values['elbow_flex.pos'] = 2.04
                return values

            def send_action(self, action):
                self.sends += 1

        robot = Robot()
        stages = [(label, np.array([0, .04]), np.zeros((2, 5))) for label in ('OrientPickup', 'Standoff')]
        with patch.object(replay, 'follower', return_value=robot), \
                patch.object(replay.time, 'sleep'), \
                patch.object(replay, 'hold_after_failure') as hold, \
                redirect_stdout(io.StringIO()):
            replay.execute(stages, 'fake', 'fake', batch=True)
        self.assertEqual(robot.sends, 4)
        hold.assert_not_called()
        self.assertFalse(robot.is_connected)


if __name__ == '__main__':
    unittest.main()
