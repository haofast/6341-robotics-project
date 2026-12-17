import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def plan(start_file, pose_file, output, robot_id):
    import rclpy
    from moveit_msgs.msg import RobotState, Constraints, JointConstraint, MoveItErrorCodes
    from moveit_msgs.srv import GetMotionPlan, GetPositionFK
    from trace_perimeter import JOINTS
    from moveit_pick import URDF
    from park_arm import load_parking_pose

    data = load_parking_pose(pose_file, robot_id)
    start = json.loads(start_file.read_text())["origin"]
    names = list(JOINTS)

    q = [math.radians(float(start[f"{n}.pos"])) for n in names]
    target = [math.radians(float(data["joints"][f"{n}.pos"])) for n in names]
    root = ET.parse(URDF).getroot()
    bounds = {j.attrib["name"]: j.find("limit").attrib for j in root.findall("joint") if j.attrib["name"] in names}

    for values in (q, target):
        if any(
            not math.isfinite(v) or not float(bounds[n]["lower"]) <= v <= float(bounds[n]["upper"])
            for n, v in zip(names, values)
        ):
            raise ValueError("Parking position exceeds motor limits")

    rclpy.init()
    node = rclpy.create_node("so101_supported_parking_plan")

    try:

        def client(kind, name):
            c = node.create_client(kind, name)

            if not c.wait_for_service(timeout_sec=5):
                raise RuntimeError(f'{name} unavailable; start MoveIt')

            return c

        def call(c, req):
            future = c.call_async(req)
            rclpy.spin_until_future_complete(node, future, timeout_sec=30)

            if not future.done() or future.result() is None:
                raise RuntimeError(f'{c.srv_name} timed out')

            ans = future.result()
            code = ans.motion_plan_response.error_code if hasattr(ans, "motion_plan_response") else ans.error_code

            if code.val != MoveItErrorCodes.SUCCESS:
                raise RuntimeError(f'Parking plan failed: code {code.val}')

            return ans

        def state(values):
            s = RobotState()
            s.joint_state.name = names + ["gripper"]
            s.joint_state.position = list(values) + [math.radians(45.0)]
            s.is_diff = True
            return s

        request = GetMotionPlan.Request()
        spec = request.motion_plan_request
        spec.group_name = "manipulator"
        spec.pipeline_id = "ompl"
        spec.planner_id = "RRTConnect"
        spec.start_state = state(q)
        spec.allowed_planning_time = 5.0
        spec.num_planning_attempts = 5

        spec.max_velocity_scaling_factor = 1.0
        spec.max_acceleration_scaling_factor = 0.3
        goal = Constraints()

        for name, value in zip(names, target):
            c = JointConstraint()
            c.joint_name = name
            c.position = value
            c.tolerance_above = c.tolerance_below = math.radians(0.05)
            c.weight = 1.0
            goal.joint_constraints.append(c)

        spec.goal_constraints = [goal]
        response = call(client(GetMotionPlan, "/plan_kinematic_path"), request).motion_plan_response
        route = response.trajectory.joint_trajectory

        if not route.points or set(route.joint_names) != set(names):
            raise RuntimeError("Invalid parking path")

        order = [route.joint_names.index(n) for n in names]
        points = [[p.positions[i] for i in order] for p in route.points]

        if max(abs(a - b) for a, b in zip(points[-1], target)) > math.radians(0.1):
            raise RuntimeError("Parking path misses the saved position")

        fk = client(GetPositionFK, "/compute_fk")

        def height(values):
            req = GetPositionFK.Request()
            req.header.frame_id = "base_link"
            req.fk_link_names = ["gripper_frame_link"]
            req.robot_state = state(values)
            return call(fk, req).pose_stamped[0].pose.position.z

        floor = min(height(q), height(target)) - 0.004

        if any(height(point) < floor for point in points):
            raise RuntimeError("Parking path goes too low; choose another rest")

        exported = [
            {"seconds": p.time_from_start.sec + p.time_from_start.nanosec / 1e9, "rad": v}
            for p, v in zip(route.points, points)
        ]

        if len(exported) == 1:
            exported = [{"seconds": 0.0, "rad": q}, {"seconds": 0.2, "rad": points[0]}]

        result = {
            "joint_names": names,
            "points": exported,
            "robot_id": robot_id,
            "supported_when_torque_off": True,
            "target_joints": data["joints"],
        }
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(f'Parking plan ready: {len(exported)} points', flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--pose", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--robot-id", required=True)
    a = p.parse_args()

    try:
        plan(a.start, a.pose, a.output, a.robot_id)
    except Exception as error:
        p.exit(1, f"Parking failed: {' '.join(str(error).split()[:8]).rstrip('.')}\n")
