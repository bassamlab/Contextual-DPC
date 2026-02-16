import numpy as np

def render_waypoints(planner, e):
    """
    Renders the waypoints into a closed line on the environment display.

    This function takes a planner object with waypoints and an environment
    object and renders the waypoints as a closed line on the environment
    display.

    Args:
        planner: The planner object that contains the waypoints to be
            rendered. Expects the planner to have a 'waypoints' attribute
            structured as a sequence of coordinates.
        e: The environment object used to render the waypoints. Expects
            the environment to have a method 'render_closed_lines' for
            rendering.
    """
    points = np.array(planner.waypoints)
    e.render_closed_lines(points, color=(128, 0, 0), size=1)


def render_local_plan(planner, e):
    """
    Renders a local plan based on the reference path from the planner.

    This function utilizes the reference path from the given planner. If the
    planner's reference path is not None, it selects the first two points,
    transposes them, and uses them to render lines in the environment `e` with
    specific color and size.

    Args:
        planner: The planner object that contains the reference path to be rendered.
        e: The rendering environment used to render the lines.
    """
    if planner.ref_path is not None:
        points = planner.ref_path[:2].T
        e.render_lines(points, color=(0, 128, 0), size=2)


def render_mpc_sol(planner, e):
    """
    Renders the MPC (Model Predictive Control) solution on the visual representation
    by using the planner's trajectory points.

    Args:
        planner: An object that contains MPC solution data, where `planner.mpc_x`
            and `planner.mpc_y` define the x and y coordinates of the trajectory.
        e: An environment or rendering object that provides the `render_lines`
            method to draw lines on the rendering surface.

    """
    if planner.predicted_x is not None and planner.predicted_y is not None:
        e.render_lines(np.array([planner.predicted_x, planner.predicted_y]).T, color=(128, 128, 0), size=2)
