"""Plan level approach waypoints before vertical pickup/placement descents."""

import math
import numpy as np
from scipy.optimize import least_squares

from grasp_orientation import heading_error_degrees


def signed_tilt(transform):
    # Measure tilt relative to the base-to-tool direction so the five-axis arm can vary pitch continuously.
    radial = transform[:2, 3]
    length = np.linalg.norm(radial)

    if length < 0.02:
        raise ValueError("Tool is too close to the base for a level board approach.")

    return math.atan2(float(np.dot(transform[:2, 2], radial / length)), -transform[2, 2])


def turn_route(start, target, model, limits):
    """Turn at raised staging with continuous IK, holding the tool center nearby."""

    # Build the raised turn from reachable intermediate poses rather than sweeping through joint space.
    start, target = np.asarray(start), np.asarray(target)
    first, last = model.forward_kinematics(start), model.forward_kinematics(target)

    if np.linalg.norm(last[:2, 3] - first[:2, 3]) > 0.015 or last[2, 3] < first[2, 3] - 0.004:
        raise ValueError("Raised turn endpoint leaves its staging area.")

    # Take the short angular route while interpolating tool position and tilt through the turn.
    yaw0 = math.atan2(first[1, 0], first[0, 0])
    yaw1 = math.atan2(last[1, 0], last[0, 0])
    delta = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
    tilt0, tilt1 = signed_tilt(first), signed_tilt(last)
    lower, upper = limits
    count = max(2, math.ceil(abs(math.degrees(delta))), math.ceil(np.max(abs(target - start))))
    route = [start.copy()]

    for i in range(1, count):
        fraction = i / count
        point = first[:3, 3] + fraction * (last[:3, 3] - first[:3, 3])
        yaw = yaw0 + fraction * delta
        tilt = tilt0 + fraction * (tilt1 - tilt0)

        def errors(q):
            # Scale position, jaw heading, and tilt residuals to express their different tolerances to the solver.
            actual = model.forward_kinematics(q)
            heading = math.atan2(actual[1, 0], actual[0, 0]) - yaw
            heading = math.atan2(math.sin(heading), math.cos(heading))
            return np.r_[
                (actual[:3, 3] - point) / 0.0005,
                heading / math.radians(0.25),
                (signed_tilt(actual) - tilt) / math.radians(1),
            ]

        # Seed each solve with the previous configuration to discourage branch jumps.
        solution = least_squares(
            errors, np.clip(route[-1], lower + 1e-7, upper - 1e-7), bounds=(lower, upper), max_nfev=160, diff_step=1e-4
        )
        actual = model.forward_kinematics(solution.x)

        if (
            not np.isfinite(solution.x).all()
            or np.linalg.norm(actual[:3, 3] - point) > 0.001
            or np.linalg.norm(actual[:2, 3] - first[:2, 3]) > 0.015
            or actual[2, 3] < first[2, 3] - 0.004
            or np.max(abs(solution.x - route[-1])) > 3
            or np.linalg.norm(errors(solution.x)[3:]) > 2
        ):
            raise ValueError("Cannot turn smoothly within the raised staging area.")

        route.append(solution.x.copy())

    if np.max(abs(target - route[-1])) > 3:
        raise ValueError("Raised turn cannot join its target smoothly.")

    route.append(target.copy())
    return np.asarray(route)


def level_route(start, target, direction, model, limits):
    """Keep XYZ on a level line and board heading fixed while flex compensates."""

    # Solve successive points from the preceding IK result to stay on a continuous joint branch.
    start, target = np.asarray(start), np.asarray(target)
    first, last = model.forward_kinematics(start), model.forward_kinematics(target)

    if abs(first[2, 3] - last[2, 3]) > 0.002:
        raise ValueError("Set the travel height before translating over the grid.")

    lower, upper = limits

    # Sample densely enough for both travel distance and the size of the joint change.
    count = max(
        2, math.ceil(np.linalg.norm(last[:3, 3] - first[:3, 3]) / 0.002), math.ceil(np.max(abs(target - start)) / 2)
    )
    beginning_tilt, ending_tilt = signed_tilt(first), signed_tilt(last)
    route = [start.copy()]
    seed = start.copy()

    for i in range(1, count):
        fraction = i / count
        point = first[:3, 3] + fraction * (last[:3, 3] - first[:3, 3])
        tilt = beginning_tilt + fraction * (ending_tilt - beginning_tilt)

        def errors(q):
            # Scale position, jaw heading, and tilt residuals to express their different tolerances to the solver.
            actual = model.forward_kinematics(q)
            heading = actual[:2, 0]
            angle = math.atan2(
                direction[0] * heading[1] - direction[1] * heading[0], float(np.dot(direction, heading))
            )
            angle = (angle + math.pi / 2) % math.pi - math.pi / 2
            return np.r_[
                (actual[:3, 3] - point) / 0.0005,
                angle / math.radians(0.25),
                (signed_tilt(actual) - tilt) / math.radians(1),
            ]

        # Preserve the board heading at each intermediate position, not only at the endpoints.
        result = least_squares(
            errors, np.clip(seed, lower + 1e-7, upper - 1e-7), bounds=(lower, upper), max_nfev=160, diff_step=1e-4
        )
        actual = model.forward_kinematics(result.x)

        if (
            not np.isfinite(result.x).all()
            or np.linalg.norm(actual[:3, 3] - point) > 0.001
            or heading_error_degrees(actual[:2, 0], direction) > 0.5
            or np.max(abs(result.x - seed)) > 3
        ):
            raise ValueError(
                "Cannot plan a smooth level approach within the arm's limits. "
                "Try a different starting pose or travel clearance."
            )

        route.append(result.x.copy())
        seed = result.x

    if np.max(abs(target - seed)) > 3:
        raise ValueError("Level approach cannot join the calibrated hover smoothly.")

    route.append(target.copy())
    return np.asarray(route)
