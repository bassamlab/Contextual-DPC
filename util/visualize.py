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


def plot_dpc(ax, initial_outputs, predicted_outputs, reference_outputs=None,
                        output_matrix_past=None, output_matrix_future=None,
                        num_outputs=4, title=None):
    """
    Plot DPC prediction on a given axes.

    All output arrays are expected as flat vectors stacked in Fortran order,
    i.e. [x0, y0, v0, yaw0, x1, y1, ...] with num_outputs per timestep.
    Matrices have shape (num_outputs * horizon, num_trajectories).
    """
    def to_xy(flat):
        flat = np.asarray(flat).reshape(-1)
        x = flat[0::num_outputs]
        y = flat[1::num_outputs]
        return x, y

    # Dataset trajectories (background)
    if output_matrix_past is not None:
        mat = np.asarray(output_matrix_past)
        for k in range(mat.shape[1]):
            ax.plot(mat[0::num_outputs, k], mat[1::num_outputs, k], color="gray", alpha=0.15)

    if output_matrix_future is not None:
        mat = np.asarray(output_matrix_future)
        for k in range(mat.shape[1]):
            ax.plot(mat[0::num_outputs, k], mat[1::num_outputs, k], color="skyblue", alpha=0.15)

    # Main trajectories
    ix, iy = to_xy(initial_outputs)
    ax.plot(ix, iy, "g.-", label="initial outputs")

    px, py = to_xy(predicted_outputs)
    ax.plot(px, py, "r.-", label="predicted")

    if reference_outputs is not None:
        rx, ry = to_xy(reference_outputs)
        ax.plot(rx, ry, "b.-", label="reference")

    ax.legend()
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    if title:
        ax.set_title(title)


def plot_selection(ax, output_matrix_past, output_matrix_future,
                       selected_indices, initial_outputs=None,
                       reference_outputs=None, num_outputs=4, title=None):
    """
    Plot dataset trajectories with selected ones highlighted.

    Matrices have shape (num_outputs * horizon, num_trajectories).
    """
    n_traj = output_matrix_past.shape[1]
    selected = set(selected_indices)

    for k in range(n_traj):
        past_x = output_matrix_past[0::num_outputs, k]
        past_y = output_matrix_past[1::num_outputs, k]
        fut_x = output_matrix_future[0::num_outputs, k]
        fut_y = output_matrix_future[1::num_outputs, k]
        if k in selected:
            ax.plot(past_x, past_y, color="orange", alpha=0.2)
            ax.plot(fut_x, fut_y, color="orange", alpha=0.2)
            ax.plot(past_x[0], past_y[0], "o", color="orange", alpha=0.3, markersize=3)
            ax.plot(fut_x[-1], fut_y[-1], "s", color="orange", alpha=0.3, markersize=3)
        else:
            ax.plot(past_x, past_y, color="gray", alpha=0.05)
            ax.plot(fut_x, fut_y, color="gray", alpha=0.05)
            ax.plot(past_x[0], past_y[0], "o", color="gray", alpha=0.08, markersize=3)
            ax.plot(fut_x[-1], fut_y[-1], "s", color="gray", alpha=0.08, markersize=3)

    # Legend proxies
    ax.plot([], [], color="gray", alpha=0.3, label="unselected")
    ax.plot([], [], color="orange", alpha=0.6, label=f"selected ({len(selected)})")
    ax.plot([], [], "ok", markersize=3, alpha=0.5, label="past start")
    ax.plot([], [], "sk", markersize=3, alpha=0.5, label="future end")

    if initial_outputs is not None:
        flat = np.asarray(initial_outputs).reshape(-1)
        ax.plot(flat[0::num_outputs], flat[1::num_outputs], "g.-", label="initial outputs")

    if reference_outputs is not None:
        flat = np.asarray(reference_outputs).reshape(-1)
        ax.plot(flat[0::num_outputs], flat[1::num_outputs], "b.-", label="reference")

    ax.legend()
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    if title:
        ax.set_title(title)