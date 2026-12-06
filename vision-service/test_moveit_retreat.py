"""The post-release retreat must preserve XY and full orientation."""
import copy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import numpy as np
from moveit_retreat import validate_vertical
import run_moveit_empty as replay


def pose(x=0., y=0., z=.02):
    return NS(position=NS(x=x,y=y,z=z), orientation=NS(x=0.,y=0.,z=0.,w=1.))


class RetreatTests(unittest.TestCase):
    def test_small_height_and_sideways_errors_do_not_deadlock_progress(self):
        # Reproduces the false timeout: the old spherical limit rejects the
        # combined error, despite acceptable lateral and joint tracking.
        self.assertGreater(np.hypot(.0011,.0012),.0015)
        self.assertTrue(replay.retreat_can_advance(np.full(5,.25),.0011,.0012))
        self.assertTrue(replay.retreat_can_advance(np.full(5,.25),.0011,-.0025))
        self.assertFalse(replay.retreat_can_advance(np.full(5,.25),.0016,0.))
        self.assertFalse(replay.retreat_can_advance(np.full(5,.25),.0011,.0031))
        self.assertFalse(replay.retreat_can_advance(np.full(5,.6),.0011,0.))

    def test_feedback_retreat_compensates_following_error_and_keeps_jaws_open(self):
        def fk(q):
            result=np.eye(4);result[:3,3]=[q[1]*.004,0,q[0]*.001]
            return result
        class Robot:
            q=np.zeros(5)
            actions=[]
            def get_observation(self):
                return {f'{name}.pos':float(v) for name,v in zip(replay.JOINTS,self.q)}
            def send_action(self,action):
                self.actions.append(action)
                self.q=np.array([action[f'{name}.pos'] for name in replay.JOINTS])
                self.q[1]-=.6*min(1,self.q[0]/5)
        robot=Robot();clock=[0.]
        route=np.zeros((41,5));route[:,0]=np.arange(41)
        with patch.object(replay,'joint_limits',return_value=(np.full(5,-180.),np.full(5,180.))), \
                patch.object(replay.time,'monotonic',side_effect=lambda:clock[0]), \
                patch.object(replay.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)):
            replay.track_vertical_retreat(robot,np.arange(41)*.5,route,NS(forward_kinematics=fk),20.6)
        self.assertLess(abs(robot.q[1]*.004),.0015)
        self.assertLess(abs(robot.q[0]-40),.5)
        self.assertGreater(robot.actions[-1]['shoulder_lift.pos'],.2)
        self.assertTrue(all(a['gripper.pos']==20.6 for a in robot.actions))
        self.assertLessEqual(max(abs(a['shoulder_lift.pos']) for a in robot.actions),3.)

    def test_feedback_retreat_rejects_large_sideways_drift_before_commanding(self):
        robot=Mock();robot.get_observation.return_value={f'{name}.pos':0. for name in replay.JOINTS}
        def fk(q):
            result=np.eye(4);result[0,3]=.004 if isinstance(q,np.ndarray) and q[0]==1 else 0.
            return result
        robot.get_observation.return_value['shoulder_pan.pos']=1.
        with patch.object(replay,'joint_limits',return_value=(np.full(5,-180.),np.full(5,180.))), \
                self.assertRaisesRegex(RuntimeError,'drifted'):
            replay.track_vertical_retreat(robot,np.array([0.,1.]),np.zeros((2,5)),NS(forward_kinematics=fk),20.)
        robot.send_action.assert_not_called()

    def test_slow_initial_clearance_keeps_geometry_and_speed_limits(self):
        def fk(q):
            result = np.eye(4)
            result[2,3] = q[0]/1000
            return result
        route = np.zeros((61,5)); route[:,0] = np.arange(61)
        times = np.arange(61)*.2
        adjusted = replay.retreat_timing(times,route,NS(forward_kinematics=fk))
        speeds = abs(np.diff(route[:,0]))/np.diff(adjusted)
        self.assertLessEqual(max(speeds[:30]),2.+1e-9)
        self.assertLessEqual(max(speeds[30:]),5.+1e-9)
        self.assertAlmostEqual(speeds[-1],5.)

    def test_release_waits_for_actual_opening(self):
        from itertools import count
        clock = count(step=.05)
        readings = iter([10.,15.,20.6])
        latest = [10.]
        def observed():
            latest[0] = next(readings,latest[0])
            return dict({f'{name}.pos':0. for name in replay.JOINTS}, **{'gripper.pos':latest[0]})
        robot=Mock(); robot.get_observation.side_effect=observed
        with patch.object(replay.time,'monotonic',side_effect=lambda:next(clock)), \
                patch.object(replay.time,'sleep'):
            replay.wait_for_release(robot,{'gripper.pos':20.6},20.6)
        self.assertGreater(robot.get_observation.call_count,3)

    def test_failed_jaw_opening_does_not_start_lift(self):
        from itertools import count
        clock=count(step=.1)
        robot=Mock();robot.get_observation.return_value=dict(
            {f'{name}.pos':0. for name in replay.JOINTS}, **{'gripper.pos':12.})
        with patch.object(replay.time,'monotonic',side_effect=lambda:next(clock)), \
                patch.object(replay.time,'sleep'), self.assertRaisesRegex(RuntimeError,'no retreat started'):
            replay.wait_for_release(robot,{'gripper.pos':20.6},20.6)

    def test_vertical_rise(self):
        validate_vertical([pose(z=.02),pose(z=.05),pose(z=.08)],pose(),.06)

    def test_rejects_sideways_or_downward_motion(self):
        with self.assertRaisesRegex(RuntimeError,'vertical line'):
            validate_vertical([pose(x=.002,z=.08)],pose(),.06)
        with self.assertRaisesRegex(RuntimeError,'downward'):
            validate_vertical([pose(z=.018),pose(z=.08)],pose(),.06)

    def test_rejects_wrist_tilt_and_incomplete_lift(self):
        import math
        tilted=pose(z=.08)
        tilted.orientation=NS(x=math.sin(math.radians(1)),y=0.,z=0.,w=math.cos(math.radians(1)))
        with self.assertRaisesRegex(RuntimeError,'orientation'):
            validate_vertical([tilted],pose(),.06)
        with self.assertRaisesRegex(RuntimeError,'clearance'):
            validate_vertical([pose(z=.04)],pose(),.06)


if __name__=='__main__':
    unittest.main()
