"""Plan level approach waypoints before vertical pickup/placement descents."""

import math
import numpy as np
from scipy.optimize import least_squares

from grasp_orientation import heading_error_degrees


def signed_tilt(transform):
    radial = transform[:2, 3]
    length = np.linalg.norm(radial)
    if length < .02:
        raise ValueError("Tool is too close to the base for a level board approach.")
    return math.atan2(float(np.dot(transform[:2, 2], radial / length)), -transform[2, 2])


def level_route(start, target, direction, model, limits):
    """Keep XYZ on a level line and board heading fixed while flex compensates."""
    start, target = np.asarray(start), np.asarray(target)
    first, last = model.forward_kinematics(start), model.forward_kinematics(target)
    if abs(first[2, 3] - last[2, 3]) > .002:
        raise ValueError("Set the travel height before translating over the grid.")
    lower, upper = limits
    count = max(2, math.ceil(np.linalg.norm(last[:3, 3]-first[:3, 3])/.002),
                math.ceil(np.max(abs(target-start))/2))
    beginning_tilt, ending_tilt = signed_tilt(first), signed_tilt(last)
    route = [start.copy()]
    seed = start.copy()
    for i in range(1, count):
        fraction = i/count
        point = first[:3, 3] + fraction*(last[:3, 3]-first[:3, 3])
        tilt = beginning_tilt + fraction*(ending_tilt-beginning_tilt)

        def errors(q):
            actual = model.forward_kinematics(q)
            heading = actual[:2, 0]
            angle = math.atan2(direction[0]*heading[1]-direction[1]*heading[0],
                               float(np.dot(direction, heading)))
            angle = (angle+math.pi/2) % math.pi-math.pi/2
            return np.r_[(actual[:3, 3]-point)/.0005, angle/math.radians(.25),
                         (signed_tilt(actual)-tilt)/math.radians(1)]

        result = least_squares(errors, np.clip(seed, lower+1e-7, upper-1e-7),
                               bounds=(lower, upper), max_nfev=160, diff_step=1e-4)
        actual = model.forward_kinematics(result.x)
        if (not np.isfinite(result.x).all() or np.linalg.norm(actual[:3, 3]-point) > .001 or
                heading_error_degrees(actual[:2, 0], direction) > .5 or
                np.max(abs(result.x-seed)) > 3):
            raise ValueError("Cannot plan a smooth level approach within the arm's limits. "
                             "Try a different starting pose or travel clearance.")
        route.append(result.x.copy())
        seed = result.x
    if np.max(abs(target-seed)) > 3:
        raise ValueError("Level approach cannot join the calibrated hover smoothly.")
    route.append(target.copy())
    return np.asarray(route)
