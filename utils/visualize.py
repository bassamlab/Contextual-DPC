from matplotlib.collections import LineCollection
import pygame
import numpy as np
import matplotlib.pyplot as plt


def plot_plan(planner, initial_outputs=None, reference_outputs=None, predicted_outputs=None, g=None,
              output_matrix=None):
    """
    Plots the planned trajectory, training trajectory, and other related data using matplotlib.

    This function generates a visual representation of the provided or planner-derived
    trajectory data. The plot includes various trajectories such as initial outputs, reference
    trajectories, and predicted outputs, along with visualized training data and additional
    information like directional arrows for orientation.

    Args:
        planner: An object that contains default plotting data. It provides trajectory and
            plotting-related attributes that can be used when respective arguments
            are not explicitly provided.
        initial_outputs: Optional; A NumPy array representing the initial output trajectory.
            Defaults to 'planner.initial_outputs_plot' if not provided.
        reference_outputs: Optional; A NumPy array representing the reference trajectory.
            Defaults to 'planner.reference_trajectory_plot' if not provided.
        predicted_outputs: Optional; A NumPy array representing the predicted output trajectory.
            Defaults to 'planner.predicted_outputs_plot' if not provided.
        g: Optional; A NumPy array representing the weighting or importance values for the
            training trajectories. Defaults to 'planner.g_plot' if not provided.
        output_matrix: Optional; A NumPy array where each column represents a trajectory used
            for training. Defaults to 'planner.output_matrix_plot' if not provided.

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: A tuple containing the matplotlib
            figure and axes objects for the generated plot.

    """
    # Assign default values from planner instance variables if arguments are not provided
    # Reuse existing figure and axes if provided, otherwise create new ones
    fig, ax = plt.subplots(figsize=(10, 6))

    # Finalize plot with reduced redraw overhead
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.set_aspect('equal')  # More efficient than axis("equal")

    # Set fixed axis limits as requested
    ax.set_xlim([-3, 4])
    ax.set_ylim([-2, 2])

    plt.tight_layout()  # Improve spacing

    initial_outputs = initial_outputs if initial_outputs is not None else planner.initial_outputs_plot
    reference_outputs = reference_outputs if reference_outputs is not None else planner.reference_trajectory_plot
    predicted_outputs = predicted_outputs if predicted_outputs is not None else planner.predicted_outputs_plot
    g = g if g is not None else planner.g_plot
    output_matrix = output_matrix if output_matrix is not None else planner.output_matrix_plot

    # Check if any input is None - fixed to avoid numpy truth value error
    if (initial_outputs is None or reference_outputs is None or
            predicted_outputs is None or g is None or output_matrix is None):
        return fig, ax  # Return None values to avoid errors

    # Precompute and normalize g values more efficiently
    g_plot = np.abs(g)
    max_g = np.max(g_plot) if g_plot.size > 0 else 0
    if max_g > 0:
        g_plot = g_plot / max_g

    arrow_scale = 0.2  # Adjust arrow size

    # Use LineCollection for batch plotting - only create if we have valid data
    if output_matrix.shape[1] > 0:
        # Pre-allocate arrays for better performance
        lines = []
        colors = []

        # Only process columns where g_plot > 0.0 to reduce unnecessary work
        valid_indices = np.where(g_plot > 0.0)[0]

        for idx in valid_indices:
            x_coords = output_matrix[0::4, idx]
            y_coords = -output_matrix[1::4, idx]
            segment = np.column_stack((x_coords, y_coords))
            lines.append(segment)
            colors.append((0.5, 0.5, 0.5, g_plot[idx]))  # Use g as alpha transparency

        # Add all training trajectories at once
        if lines:
            line_collection = LineCollection(lines, colors=colors, linewidths=0.8)
            ax.add_collection(line_collection)

    # Batch plotting for key trajectories
    ax.plot(initial_outputs[0, :], -initial_outputs[1, :], label="Initial Outputs", color="tab:green",
            linewidth=1.5)

    # Only plot predicted outputs if they exist
    has_predictions = predicted_outputs is not None and np.size(predicted_outputs) > 0
    if has_predictions:
        ax.plot(predicted_outputs[:, 0], -predicted_outputs[:, 1], label="Predicted Outputs", color="tab:purple",
                linewidth=1.5)

    ax.plot(reference_outputs[0, :], -reference_outputs[1, :], label="Reference", color="black", linestyle="dashed",
            linewidth=1.5)

    # Vectorized quiver calls using NumPy operations
    def plot_quiver(x, y, angles, color):
        """Efficiently plot arrows in batch."""
        ax.quiver(
            x, y,
            np.cos(angles) * arrow_scale,
            np.sin(angles) * arrow_scale,
            angles='xy', scale_units='xy', scale=1, color=color
        )

    # Apply quiver plots only when data is available
    plot_quiver(initial_outputs[0, :], -initial_outputs[1, :], -initial_outputs[3, :], 'tab:green')
    plot_quiver(reference_outputs[0, :], -reference_outputs[1, :], -reference_outputs[3, :], 'black')

    if has_predictions:
        plot_quiver(predicted_outputs[:, 0], -predicted_outputs[:, 1], -predicted_outputs[:, 3], 'tab:purple')

    ax.legend(loc="upper left")
    fig.canvas.draw_idle()  # More efficient than full redraw

    return fig, ax  # Return figure and axes for potential further use


def render_plan_in_pygame(planner, screen, initial_outputs, reference_outputs, predicted_outputs, g, output_matrix):
    """
    Renders a plan visualization in Pygame, including trajectories, arrows for orientation,
    and highlighting specific output data. This function operates within a Pygame rendering
    environment and is designed to help visualize the difference and relationships between
    planned outputs, references, predictions, and training data.

    Args:
        planner: The planning object containing configuration details for rendering.
                 It is assumed to have a `config` attribute with attributes such as
                 `PLOT_WINDOW_SIZE` (tuple of ints indicating the width and height of the display window).
        screen: The Pygame screen object where the rendering should be drawn.
        initial_outputs: A numpy array containing the initial planned outputs, where
                         columns represent trajectories and rows correspond to coordinates
                         and orientations.
        reference_outputs: A numpy array containing the reference trajectory.
                           The array structure matches that of the initial outputs.
        predicted_outputs: A numpy array containing the predicted trajectory outputs,
                           where rows correspond to position and orientation data.
        g: A numpy array representing transparency scaling factors for the training trajectories.
        output_matrix: A numpy array containing training trajectory points to be visualized.
                       The structure is expected to allow indexing into x, y, or other dimensions
                       for rendering points.

    """
    screen.fill((255, 255, 255))  # White screen

    if (initial_outputs is None or reference_outputs is None or
            predicted_outputs is None or g is None or output_matrix is None):
        pygame.display.update()
        return  # Exit the function early

    # Define colors
    GRAY = (200, 200, 200)
    GREEN = (0, 255, 0)
    PURPLE = (128, 0, 128)
    BLACK = (0, 0, 0)

    SCALE_FACTOR = 50  # Adjust scaling factor for visualization

    def world_to_screen(x, y):
        """ Convert world coordinates to Pygame screen coordinates. """
        return int(x * SCALE_FACTOR + planner.config.PLOT_WINDOW_SIZE[0] // 2), int(
            planner.config.PLOT_WINDOW_SIZE[1] // 2 - y * SCALE_FACTOR)

    def draw_arrow(screen, x, y, angle, color, scale=10):
        """ Draws an arrow at (x, y) pointing in the direction of angle. """
        tip_x = x + scale * np.cos(angle)
        tip_y = y - scale * np.sin(angle)
        pygame.draw.line(screen, color, (x, y), (tip_x, tip_y), 2)
        pygame.draw.polygon(screen, color, [(tip_x, tip_y),
                                            (tip_x - 5, tip_y - 5),
                                            (tip_x - 5, tip_y + 5)])

    # Normalize g for transparency scaling
    g_plot = np.abs(g)
    g_plot = g_plot / np.max(g_plot) if np.max(g_plot) > 0 else g_plot

    # Draw training trajectories
    for idx in range(output_matrix.shape[1]):
        if g_plot[idx] > 0.0:
            points = [world_to_screen(output_matrix[0::4, idx][i], output_matrix[1::4, idx][i])
                      for i in range(len(output_matrix[0::4, idx]))]
            pygame.draw.lines(screen, GRAY, False, points, 1)

    # Draw initial outputs
    initial_points = [world_to_screen(initial_outputs[0, i], initial_outputs[1, i])
                      for i in range(initial_outputs.shape[1])]
    pygame.draw.lines(screen, GREEN, False, initial_points, 2)

    # Draw reference trajectory
    reference_points = [world_to_screen(reference_outputs[0, i], reference_outputs[1, i])
                        for i in range(reference_outputs.shape[1])]
    pygame.draw.lines(screen, BLACK, False, reference_points, 2)

    # Draw predicted trajectory
    if predicted_outputs.any():
        predicted_points = [world_to_screen(predicted_outputs[i, 0], predicted_outputs[i, 1])
                            for i in range(predicted_outputs.shape[0])]
        pygame.draw.lines(screen, PURPLE, False, predicted_points, 2)

    # Draw heading arrows
    arrow_scale = 5
    for i in range(initial_outputs.shape[1]):
        x, y = world_to_screen(initial_outputs[0, i], initial_outputs[1, i])
        draw_arrow(screen, x, y, initial_outputs[3, i], GREEN, arrow_scale)

    for i in range(reference_outputs.shape[1]):
        x, y = world_to_screen(reference_outputs[0, i], reference_outputs[1, i])
        draw_arrow(screen, x, y, reference_outputs[3, i], BLACK, arrow_scale)

    if predicted_outputs.any():
        for i in range(predicted_outputs.shape[0]):
            x, y = world_to_screen(predicted_outputs[i, 0], predicted_outputs[i, 1])
            draw_arrow(screen, x, y, predicted_outputs[i, 3], PURPLE, arrow_scale)

    pygame.display.update()  # Refresh Pygame window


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
    points = np.array(planner.waypoints).T[:, :2]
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
        e.render_lines(np.array([planner.predicted_x, planner.predicted_y]).T, color=(0, 0, 128), size=2)
