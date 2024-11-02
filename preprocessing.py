import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import copy

def read_data(filename):

    # Initialize variables to store parameter value and data matrix
    sample_time = None
    data_matrix = []

    # Open the CSV file
    with open(filename, 'r') as csvfile:
        csvreader = csv.reader(csvfile, delimiter=' ')
        
        # Read the first row to get the parameter value
        #sample_time = next(csvreader)[0]
        
        # Iterate over the remaining rows and append them to the data matrix
        for row in csvreader:
            data_matrix.append(row)

        data_matrix = np.array(data_matrix)

    return data_matrix

def z_score_noramlization(data_matrix):
    data_matrix = data_matrix.astype('float')
    number_of_rows = data_matrix.shape[0]
    number_of_columns = data_matrix.shape[1]

    mean = np.mean(data_matrix, axis=0)
    standard_deviation = np.std(data_matrix, axis=0)

    for column_index in range(number_of_columns):
        for row_index in range(number_of_rows):
            data_matrix[row_index,column_index] = (data_matrix[row_index,column_index] - mean[column_index]) / standard_deviation[column_index]

    print(np.mean(data_matrix, axis=0))
    print(np.std(data_matrix, axis=0))
    
    return data_matrix, mean, standard_deviation
    

def make_input_output_matrices(data_matrix, estimation_horizon, prediction_horizon):
    # parameters
    number_of_inputs = 2
    number_of_outputs = 4

    # split data into inputs and outputs
    input_matrix = data_matrix[:,:number_of_inputs]
    output_matrix = data_matrix[:,number_of_inputs:]

    subtrajectory_length = estimation_horizon + prediction_horizon

    input_hankel_matrix = make_hankel_matrix(input_matrix, subtrajectory_length)
    output_hankel_matrix = make_hankel_matrix(output_matrix, subtrajectory_length)

    return input_hankel_matrix, output_hankel_matrix

def make_hankel_matrix(trajectory, subtrajectory_length):
    # Define parameters
    trajectory_length = trajectory.shape[0]  # Length of long trajectory
    number_of_values_per_timestep = trajectory.shape[1] # number of values per timestep, e.g. number of inputs and outputs
    number_of_subtrajectories = trajectory_length - subtrajectory_length + 1

    # Create an empty matrix to hold subtrajectories
    hankel_matrix = np.zeros((subtrajectory_length*number_of_values_per_timestep, number_of_subtrajectories))

    for i in range(number_of_subtrajectories):
        hankel_matrix[:, i] = trajectory[i:i+subtrajectory_length, :].flatten('C')

    return hankel_matrix

def normalize_positions(output_matrix):
    number_of_trajectories = output_matrix.shape[1]

    for i in range(number_of_trajectories):
        trajectory = output_matrix[:,i]
        #print("before")
        #print(trajectory)
        reference_x_position = copy.copy(trajectory[16])
        reference_y_position = copy.copy(trajectory[17])

        for j in range(int(len(trajectory)/4)):
            trajectory[j*4] = trajectory[j*4] - reference_x_position
            trajectory[j*4+1] = trajectory[j*4+1] - reference_y_position
        #print("after")
        #print(trajectory)
    
    return output_matrix


def normalize_heading_angle(output_matrix):
    number_of_trajectories = output_matrix.shape[1]
    #fig, ax = plt.subplots()

    for i in range(number_of_trajectories):
        trajectory = output_matrix[:,i]
        #print("before")
        #print(output_matrix[:,i])
        #ax.plot(trajectory[0::4], trajectory[1::4],label="before")
        #plt.arrow(trajectory[16], trajectory[17], np.cos(trajectory[19])/10, np.sin(trajectory[19])/10)
        #print("before")
        #print(trajectory)
        #reference_heading_angle = copy.copy(trajectory[19])
        reference_heading_angle = copy.copy(trajectory[19])
        reference_x_position = copy.copy(trajectory[16])
        reference_y_position = copy.copy(trajectory[17])

        for j in range(int(len(trajectory)/4)):
            x_position = copy.copy(trajectory[j*4])
            y_position = copy.copy(trajectory[j*4+1])
            # rotate around origin by heading angle
            trajectory[j*4] = (x_position-reference_x_position)*np.cos(-reference_heading_angle) - (y_position-reference_y_position)*np.sin(-reference_heading_angle) + reference_x_position
            trajectory[j*4+1] = (y_position-reference_y_position)*np.cos(-reference_heading_angle) + (x_position-reference_x_position)*np.sin(-reference_heading_angle) + reference_y_position
            # normalize heading angle
            new_heading = (trajectory[j*4+3]-reference_heading_angle)
            if new_heading > np.pi:
                trajectory[j*4+3] = -2*np.pi + new_heading
                #trajectory[j*4+3] = -(new_heading%np.pi)
            elif new_heading < -np.pi:
                trajectory[j*4+3] = 2*np.pi + new_heading
            else:
                trajectory[j*4+3] = new_heading
        #print("after")
        #print(output_matrix[:,i])
        #ax.plot(trajectory[0::4], trajectory[1::4], label="after")
        #plt.arrow(trajectory[16], trajectory[17], np.cos(trajectory[19])/10, np.sin(trajectory[19])/10)
        #print("after")
        #print(trajectory)
        #plt.legend(loc="upper left")
        #plt.show(block=False)
        #plt.pause(0.2)

        #plt.cla()
    
    return output_matrix

# filter our every trajectory contraining undesired speed
def filter_speed(input_hankel_matrix, output_hankel_matrix, desired_speed):
    delete_indices = []

    # iterate through all subtrajectories
    for i, subtrajectory in enumerate(output_hankel_matrix.T):
        # check if subtrajectory contains speed not equal to desired speed
        if any(subtrajectory[j] != desired_speed for j in range(2, len(subtrajectory), 4)):
            # flag undesired trajectories
            delete_indices.append(i)

    # delte undesired trajectories
    input_hankel_matrix_filtered = np.delete(input_hankel_matrix, delete_indices, 1)
    output_hankel_matrix_filtered = np.delete(output_hankel_matrix, delete_indices, 1)

    return input_hankel_matrix_filtered, output_hankel_matrix_filtered

def plot_hankel_matrix(hankel_matrix):
    number_of_trajectories = hankel_matrix.shape[1]
    fig, ax = plt.subplots()

    for i in range(number_of_trajectories):
        trajectory = hankel_matrix[:,i]
        x_positions = trajectory[0::4]
        y_positions = trajectory[1::4]
        
        ax.plot(x_positions, y_positions)
        
    plt.show()

def plot_normalization(output_matrix, augmented_output_matrix):
    number_of_trajectories = output_matrix.shape[1]
    fig, ax = plt.subplots()

    for i in range(number_of_trajectories):
        trajectory = output_matrix[:,i]
        x_positions = trajectory[0::4]
        y_positions = trajectory[1::4]
        augmented_trajectory = np.array(augmented_output_matrix[:,i])
        augmented_x_positions = augmented_trajectory[0::4]
        augmented_y_positions = augmented_trajectory[1::4]
        
        plt.subplot(1,2,1)
        plt.plot(x_positions, y_positions)
        plt.xlim(x_positions[4]-1,x_positions[4]+1)
        plt.ylim(y_positions[4]-1,y_positions[4]+1)
        #plt.arrow(trajectory[16], trajectory[17], np.cos(trajectory[19]), np.sin(trajectory[19]))
        plt.subplot(1,2,2)
        plt.plot(augmented_x_positions, augmented_y_positions)
        plt.xlim(-1,1)
        plt.ylim(-1,1)
        #plt.arrow(augmented_trajectory[16], augmented_trajectory[17], np.cos(augmented_trajectory[19]), np.sin(augmented_trajectory[19]))

        plt.show(block=False)
        plt.tight_layout()

        plt.pause(0.5)
        plt.subplot(1,2,1)
        plt.cla()
        plt.subplot(1,2,2)
        plt.cla()
        print(i)
        
        
    

def main(args=None):
    # parameters
    filename = "temp1.csv"
    estimation_horizon = 5
    prediction_horizon = 5
    desired_speed = 1.0

    data_matrix = read_data('data/' + filename)
    input_matrix, output_matrix = make_input_output_matrices(data_matrix, estimation_horizon, prediction_horizon)
    plot_hankel_matrix(output_matrix)
    output_matrix = normalize_positions(output_matrix)
    plot_hankel_matrix(output_matrix)
    output_matrix = normalize_heading_angle(output_matrix)
    plot_hankel_matrix(output_matrix)
    #input_matrix, output_matrix = filter_speed(input_matrix, output_matrix, desired_speed)

    input_filename = 'input_hankel_matrix_' + filename
    output_filename = 'output_hankel_matrix_' + filename

    np.savetxt(input_filename, input_matrix)
    np.savetxt(output_filename, output_matrix)


if __name__ == '__main__':
    main()
