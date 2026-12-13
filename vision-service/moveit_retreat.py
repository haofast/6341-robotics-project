"""Plan a collision-checked vertical retreat from the measured released pose.

Internal ROS-side helper for run_moveit_empty.py; never sends motor commands.
"""

import copy
import json
import math
import sys


def validate_vertical(poses, origin, rise):
    # Verify the returned path actually rises from release without a sideways or rotational correction.
    previous = origin.position.z

    for pose in poses:
        if math.hypot(pose.position.x - origin.position.x, pose.position.y - origin.position.y) > 0.001:
            raise RuntimeError("Retreat leaves its vertical line by more than 1 mm.")

        a, b = pose.orientation, origin.orientation
        dot = abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w)

        if 2 * math.acos(min(1.0, dot)) > math.radians(0.5):
            raise RuntimeError("Retreat changes the release orientation by more than 0.5 degrees.")

        if pose.position.z < previous - 0.0005:
            raise RuntimeError("Retreat moves downward instead of lifting away from the cube.")

        previous = pose.position.z

    if not poses or abs(poses[-1].position.z - origin.position.z - rise) > 0.001:
        raise RuntimeError("Retreat does not reach its requested clearance height.")


def plan(data):
    import rclpy
    from moveit_msgs.msg import RobotState, MoveItErrorCodes
    from moveit_msgs.srv import GetCartesianPath, GetPositionFK

    # Start retreat at the measured release pose so the first movement does not pull toward a nominal endpoint.
    names, start, rise = data["joint_names"], data["start_rad"], float(data["rise_m"])

    if len(start) != 5 or not all(math.isfinite(v) for v in start) or not 0.005 <= rise <= 0.3:
        raise ValueError("Invalid measured retreat start or clearance height.")

    rclpy.init()
    node = rclpy.create_node("so101_measured_retreat")

    try:

        def client(kind, name):
            # Require the ROS services before constructing a measured-pose retreat.
            value = node.create_client(kind, name)

            if not value.wait_for_service(timeout_sec=5):
                raise RuntimeError(f"{name} unavailable for measured retreat. Keep the MoveIt launch running.")

            return value

        def call(connection, request):
            # Accept only completed, successful ROS replies before using their pose or trajectory data.
            future = connection.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=20)

            if not future.done() or future.result() is None:
                raise RuntimeError(f"{connection.srv_name} timed out during retreat planning.")

            result = future.result()

            if result.error_code.val != MoveItErrorCodes.SUCCESS:
                raise RuntimeError(f"Retreat planning failed (MoveIt error {result.error_code.val}).")

            return result

        def state(values):
            # Include open jaws in the robot model used for retreat collision checks.
            result = RobotState()
            result.joint_state.name = names + ["gripper"]

            # Same open-jaw model used for collision checks in the main planner.
            result.joint_state.position = list(values) + [math.radians(45)]
            result.is_diff = True
            return result

        fk = client(GetPositionFK, "/compute_fk")

        def pose(values):
            # Evaluate clearance with the same MoveIt model that generated the retreat.
            request = GetPositionFK.Request()
            request.header.frame_id = "base_link"
            request.fk_link_names = ["gripper_frame_link"]
            request.robot_state = state(values)
            return call(fk, request).pose_stamped[0].pose

        origin = pose(start)

        # Keep release XY and orientation fixed while requesting only upward clearance.
        target = copy.deepcopy(origin)
        target.position.z += rise
        request = GetCartesianPath.Request()
        request.header.frame_id = "base_link"
        request.group_name = "manipulator"
        request.link_name = "gripper_frame_link"
        request.start_state = state(start)
        request.waypoints = [target]
        request.max_step = 0.001
        request.avoid_collisions = True

        if hasattr(request, "revolute_jump_threshold"):
            request.revolute_jump_threshold = math.radians(5)
        else:
            request.jump_threshold = 5.0

        for setting in ("max_velocity_scaling_factor", "max_acceleration_scaling_factor"):
            if hasattr(request, setting):
                setattr(request, setting, 0.1)

        reply = call(client(GetCartesianPath, "/compute_cartesian_path"), request)

        if not 0.999 <= reply.fraction <= 1:
            raise RuntimeError(
                f"Measured vertical retreat reached only {reply.fraction:.1%}; no partial retreat sent."
            )

        trajectory = reply.solution.joint_trajectory

        # Normalize the returned joint order before checking and exporting the retreat.
        order = [trajectory.joint_names.index(name) for name in names]
        points = [[point.positions[i] for i in order] for point in trajectory.points]
        validate_vertical([pose(point) for point in points], origin, rise)
        return {
            "points": [
                {"seconds": point.time_from_start.sec + point.time_from_start.nanosec / 1e9, "rad": positions}
                for point, positions in zip(trajectory.points, points)
            ]
        }
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        print(json.dumps(plan(json.load(sys.stdin))))
    except Exception as error:
        sys.exit(f"Vertical retreat planning failed: {error}")
