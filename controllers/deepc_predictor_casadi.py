import numpy as np
import matplotlib.pyplot as plt
import math
import osqp
from casadi import *
import copy

from scipy.linalg import block_diag
from scipy.sparse import csc_matrix
from scipy import sparse

class DeePCPredictor:

    def __init__(self, input_matrix, output_matrix):
        
        # parameters
        self.estimation_horizon = 5
        self.prediction_horizon = 5
        self.number_of_inputs = 2
        self.number_of_outputs = 4
        self.distance_threshold = 1.0 # meters, lookahead for computing reference point on path
        self.sample_time = 0.1
        # bounds
        self.minimum_output = [float('-inf'), float('-inf'), 0.0, float('-inf')]
        self.maximum_output = [float('inf'), float('inf'), 2.0, float('inf')]
        self.minimum_input = [-1.0, -math.pi/4]
        self.maximum_input = [2.0,  math.pi/4]
        self.minimum_input_change = [float('-inf'), float('-inf')]
        self.maximum_input_change = [float('inf'), float('inf')]
        # weights
        self.deviation_weight = np.diag([1, 1, 0, 0])
        #self.deviation_weight[-1,-1] = 10
        self.input_weight = np.diag([0.1, 1.0])
        self.predictor_weight = 1.0
        self.slack_weight = np.diag(100000*np.ones(self.number_of_outputs))


        self.obstacles = []

        self.input_matrix = input_matrix
        self.output_matrix = output_matrix
        self.number_of_trajectories = self.input_matrix.shape[1]
        print(self.number_of_trajectories)

        self.input_matrix_past = self.input_matrix[:self.estimation_horizon*self.number_of_inputs,:]
        self.input_matrix_future = self.input_matrix[self.estimation_horizon*self.number_of_inputs:]
        self.output_matrix_past = self.output_matrix[:self.estimation_horizon*self.number_of_outputs]
        self.output_matrix_future = self.output_matrix[self.estimation_horizon*self.number_of_outputs:]

        self.SPC_predictor = self.output_matrix_future @ np.linalg.pinv(np.concat((self.input_matrix_past,self.output_matrix_past, self.input_matrix_future)))


    def setPath(self, path):
        self.path = path
        self.path_index = 0

    def addObstacle(self, x_position, y_position, safety_distance):
        self.obstacles.append([x_position, y_position, safety_distance])

    def compute_reference_point(self, x_position, y_position):
        # Find closest point in the path to the current position
        
        distance = np.sqrt((self.path[self.path_index][0] - x_position)**2 + (self.path[self.path_index][1] - y_position)**2)
        if distance < self.distance_threshold:
            self.path_index = (self.path_index + 1)

        if self.path_index >= len(self.path):
            self.path_index = len(self.path)-1

        return self.path[self.path_index] # If no point found ahead in the path  


    def compute_outputs(self, initial_inputs, initial_outputs, inputs):

        x_position = initial_outputs[-4]
        y_position = initial_outputs[-3]

        most_recent_input = initial_inputs[-4:]

        origin = copy.copy(initial_outputs[-4:-2])
        angle = copy.copy(initial_outputs[-1])
        #print(f"origin ini {origin}")

        # Normalize trajectory
        #print("before")
        #print(initial_outputs)
        initial_outputs = self.preprocessing(copy.copy(initial_outputs), origin, angle)
        #print("after")
        #print(initial_outputs)

        #hessian, linear_cost_vector = self.make_cost(self.deviation_weight, self.input_weight, self.prediction_horizon, self.number_of_inputs, self.number_of_states, most_recent_input, reference)
        #equality_matrix, equality_vector = self.make_equality(self.prediction_horizon, self.number_of_inputs, self.number_of_states, initial_state, initial_input)
        #inequality_matrix, lower_bounds, upper_bounds = self.make_inequality(self.prediction_horizon, self.number_of_inputs, self.number_of_states, self.minimum_input, self.maximum_input, self.minimum_state, self.maximum_state, self.minimum_input_change, self.maximum_input_change, most_recent_input)

        #print("Hessian:")
        #print(hessian)

        #print("Linear cost vector:")
        #print(linear_cost_vector)

        #print(equality_matrix.shape)
        #Aqp = sparse.vstack((np.asmatrix(equality_matrix), inequality_matrix),format='csc')
        #lqp = np.vstack((equality_vector,lower_bounds))
        #uqp = np.vstack((equality_vector,upper_bounds))

        #Aqp = sparse.csc_matrix(inequality_matrix)
        #lqp = lower_bounds
        #uqp = upper_bounds

        # Create an OSQP object
        #prob = osqp.OSQP()

        # Setup workspace and change alpha parameter
        #prob.setup(P, q, A, l, u, alpha=1.0)
        #prob.setup(hessian,linear_cost_vector,Aqp,lqp,uqp,alpha=1.6,verbose=True)
        # Solve problem
        #res = prob.solve()

        #print("Result:")
        #print(res.x)

        # debug
        #quadratic_cost = res.x@hessian@res.x.T
        #linear_cost = res.x.T@linear_cost_vector
        #print(["quadratic cost: \n", quadratic_cost])
        #print(["linear cost: \n", linear_cost])

        optimization_problem = Opti()

        # optimization variables
        outputs = optimization_problem.variable(self.number_of_outputs, self.prediction_horizon)
        g = optimization_problem.variable(self.number_of_trajectories)
        #x = optimization_problem.variable(self.number_of_trajectories)
        #y = optimization_problem.variable(self.number_of_trajectories)
        #slack_uini = optimization_problem.variable(self.number_of_inputs, self.estimation_horizon)
        #slack_yini = optimization_problem.variable(self.number_of_outputs, self.estimation_horizon)
        #slack_u = optimization_problem.variable(self.number_of_inputs, self.prediction_horizon)
        #slack_y = optimization_problem.variable(self.number_of_outputs, self.prediction_horizon)

        # cost function
        #reference = np.tile(reference.T, self.prediction_horizon)
        #optimization_problem.minimize( (vec(states)-vec(reference)).T@Q_block@(vec(states)-vec(reference)) + vec(inputs).T@R_blockH@vec(inputs))
        #print(reference)
        objective = 0
        #optimization_problem.minimize((states[:,self.prediction_horizon-1]-terminal_reference).T @ self.deviation_weight @ (states[:,self.prediction_horizon-1]-terminal_reference) + inputs[:,self.prediction_horizon-1].T @ self.input_weight @ inputs[:,self.prediction_horizon-1])
        objective = g.T @ g
        #objective = sum1(x+y) 
        #optimization_problem.subject_to(g == x-y)
        #optimization_problem.subject_to(x >= 0)
        #optimization_problem.subject_to(y >= 0)

        optimization_problem.minimize(objective)

        # z score normalization
        
        #input_mean = self.mean[:self.number_of_inputs]
        #input_standard_deviation = self.standard_deviation[:self.number_of_inputs]
        #output_mean = self.mean[self.number_of_inputs:]
        #output_standard_deviation = self.standard_deviation[self.number_of_inputs:]
        

        augmented_initial_inputs = optimization_problem.variable(self.number_of_inputs, self.estimation_horizon)
        augmented_initial_outputs = optimization_problem.variable(self.number_of_outputs, self.estimation_horizon)
        augmented_inputs = optimization_problem.variable(self.number_of_inputs, self.prediction_horizon)
        augmented_outputs = optimization_problem.variable(self.number_of_outputs, self.prediction_horizon)
        #'''
        for i in range(self.prediction_horizon):
            for j in range(self.number_of_inputs):
                optimization_problem.subject_to(augmented_initial_inputs[j,i] == (initial_inputs[i*self.number_of_inputs+j]))# - input_mean[j]) / input_standard_deviation[j])
            for j in range(self.number_of_outputs):
                optimization_problem.subject_to(augmented_initial_outputs[j,i] == (initial_outputs[i*self.number_of_outputs+j]))# - output_mean[j]) / output_standard_deviation[j])
        for i in range(self.estimation_horizon):
            for j in range(self.number_of_inputs):
                optimization_problem.subject_to(augmented_inputs[j,i] == (inputs[i*self.number_of_inputs+j]))# - input_mean[j]) / input_standard_deviation[j])
            for j in range(self.number_of_outputs):
                optimization_problem.subject_to(augmented_outputs[j,i] == (outputs[j,i]))# - output_mean[j]) / output_standard_deviation[j])
        #'''
        '''
        optimization_problem.subject_to(vec(outputs) == self.SPC_predictor @ np.concat((vec(initial_inputs), vec(initial_outputs), vec(inputs))))
        '''
        '''
        # equality constraints - dynamics model
        optimization_problem.subject_to(self.input_matrix_past@g == vec(initial_inputs))
        optimization_problem.subject_to(self.output_matrix_past@g == vec(initial_outputs))
        optimization_problem.subject_to(self.input_matrix_future@g == vec(inputs))
        optimization_problem.subject_to(self.output_matrix_future@g == vec(outputs))
        '''
        '''
        state_change = optimization_problem.variable(4,1)
        slip_angle = np.arctan(self.center_of_mass_to_rear_axle/self.wheel_base*np.tan(initial_input[1]))
        state_change[0] = self.sample_time*(initial_state[2]*np.cos(initial_state[3] + slip_angle))
        state_change[1] = self.sample_time*(initial_state[2]*np.sin(initial_state[3] + slip_angle))
        state_change[2] = self.sample_time*initial_input[0]
        state_change[3] = self.sample_time*(initial_state[2]*np.tan(initial_input[1]*np.cos(slip_angle)/self.wheel_base))
        optimization_problem.subject_to(states[:,0] == initial_state + state_change)
        for k in range(self.prediction_horizon-1):
            slip_angle = np.arctan(self.center_of_mass_to_rear_axle/self.wheel_base*np.tan(inputs[1,k]))
            state_change[0] = self.sample_time*(states[2,k]*np.cos(states[3,k] + slip_angle))
            state_change[1] = self.sample_time*(states[2,k]*np.sin(states[3,k] + slip_angle))
            state_change[2] = self.sample_time*inputs[0,k]
            state_change[3] = self.sample_time*(states[2,k]*np.tan(inputs[1,k]*np.cos(slip_angle)/self.wheel_base))
            optimization_problem.subject_to(states[:,k+1] == states[:,k] + state_change)
        '''

        optimization_problem.solver('ipopt')
        result = optimization_problem.solve()

        outputs = result.value(outputs)
        #print("before")
        #print(outputs)
        # Denormalize trajectory
        outputs = self.postprocessing(outputs, origin, angle)
        #print("after")
        #print(outputs)
        g = result.value(g)
        print(sum(g))
        predicted_x_position = outputs[0,0]
        predicted_y_position = outputs[1,0]


        return outputs

    def preprocessing(self, initial_outputs, origin, angle):
        for j in range(int(len(initial_outputs)/4)):
            point = initial_outputs[j*4:j*4+2]
            point = self.translate_point(-origin, point)
            point = self.rotate_point([0,0], -angle, point)
            initial_outputs[j*4:j*4+2] = point
            normalized_angle = initial_outputs[j*4+3]-angle
            if normalized_angle > np.pi:
                initial_outputs[j*4+3] = -2*np.pi + normalized_angle
                #trajectory[j*4+3] = -(new_heading%np.pi)
            elif normalized_angle < -np.pi:
                initial_outputs[j*4+3] = 2*np.pi + normalized_angle
            else:
                initial_outputs[j*4+3] = normalized_angle

        return initial_outputs

    def postprocessing(self, outputs, origin, angle):
        #print(f"origin {origin}")
        for k in range(self.prediction_horizon):
            point = outputs[0:2,k]
            #print(f"point before {point}")
            point = self.rotate_point([0,0], angle, point)
            point = self.translate_point(origin, point)
            #print(f"point after {point}")
            outputs[0:2,k] = point
            denormalized_angle = outputs[3,k] + angle
            if denormalized_angle > np.pi:
                outputs[3,k] = -2*np.pi + denormalized_angle
                #trajectory[j*4+3] = -(new_heading%np.pi)
            elif denormalized_angle < -np.pi:
                outputs[3,k] = 2*np.pi + denormalized_angle
            else:
                outputs[3,k] = denormalized_angle

        return outputs 

    def translate_point(self, origin, point):
        point[0] = point[0] + origin[0] # x position
        point[1] = point[1] + origin[1] # y position
        
        return point
    
    def rotate_point(self, origin, angle, point):
        temp = copy.copy(point)
        point[0] = origin[0] + (temp[0]-origin[0])*np.cos(angle) - (temp[1]-origin[1])*np.sin(angle)
        point[1] = origin[1] + (temp[1]-origin[1])*np.cos(angle) + (temp[0]-origin[0])*np.sin(angle)

        return point



    def make_cost(self, Q,R,lamg,lamy, Tini, T, N, l, m, uLast, ref):

        #hotfix = Q[:4, :4]
        #l:inputs; m:outputs; 
        R_block = np.kron(np.eye(N), R)
        K = np.diag(np.ones(N*l))   # penalize u
        #K = np.diag(np.ones(N*l)) + np.diag(-1 * np.ones((N-1)*l), -l)  # penalize du
        R_blockH = K.T * R_block * K
        Q_block = np.kron(np.eye(N), Q) #should be Q
        G_block = np.kron(np.eye(T),lamg)
        S_block = np.kron(np.eye(Tini),lamy)

        H = block_diag(R_blockH, Q_block, G_block, S_block)
        H = csc_matrix(H)

        
        #part1 = np.zeros((l*N,1))
        uLast = uLast.reshape([2,1])
        ref = np.tile(ref.T, N)
        part1 = np.dot(-K.T, np.dot(R_block, np.zeros((l*N, 1))))  # penalize u
        #part1 = np.dot(-K.T, np.dot(R_block, np.concatenate([uLast, np.zeros((l*(N-1), 1))])))  # penalize du
        part2 = np.dot(-Q_block, ref.T)
        part3 = np.zeros((T,1))
        part4 = np.zeros((m*Tini,1))
        q = np.concatenate([part1,part2,part3,part4])
        return H, q

    def make_equality(self, N,Tini,l, m, Up, Uf, Yp,Yf, uini,yini):
        uini = np.asmatrix(uini).T
        yini = np.asmatrix(yini).T

        N1 = np.zeros((l*Tini,l*N))
        N2 = np.zeros((l*Tini, m*N))
        N3 = np.zeros((l*Tini, m*Tini))
        N4 = np.zeros((m*Tini, l*N))
        N5 = np.zeros((m*Tini, m*N))
        N6 = np.zeros((l*N, m*N))
        N7 = np.zeros((l*N, m*Tini))
        N8 = np.zeros((m*N, l*N))
        N9 = np.zeros((m*N, m*Tini))
        Io_y = np.eye(m*Tini)
        Iu = np.eye(l*N)
        Iy = np.eye(m*N)

        row1 = np.hstack([N1, N2, Up, N3])
        row2 = np.hstack([N4, N5, Yp, -Io_y])
        row3 = np.hstack([-Iu, N6, Uf, N7])
        row4 = np.hstack([N8, -Iy, Yf, N9])

        Aeq = np.vstack([row1,row2,row3,row4])
        zero1 =np.zeros((l*N,1))
        zero2 =np.zeros((m*N,1))
        beq = np.vstack([uini, yini, zero1, zero2])
        return Aeq, beq

    def make_inequality(self, Tini, N, T, l, m, umin, umax, ymin, ymax, dumin, dumax, uLast):
        umin = np.asmatrix(umin)
        umax = np.asmatrix(umax)
        ymin = np.asmatrix(ymin)
        ymax = np.asmatrix(ymax)
        dumin = np.asmatrix(dumin)
        dumax = np.asmatrix(dumax)
        uLast = np.asmatrix(uLast)

        Iu = np.eye(l*N)
        Iy = np.eye(m*N)
        I4 = np.eye(l)

        K = tridiag(I4, -I4, np.zeros((l, l)), N)    
        N6 = np.zeros((l*N,m*N))
        N7 = np.zeros((l*N,m*Tini))
        N8 = np.zeros((m*N,l*N))
        N9 = np.zeros((m*N,m*Tini))
        N10 = np.zeros((l*N,T))
        N11 = np.zeros((m*N,T))

        Ain = np.block([
        [K, N6, N10, N7],  # constraints on du
        [Iu, N6, N10, N7],  # constraints on u 
        [N8, Iy, N11, N9],  # constraints on y
        ])

        lbA = np.concatenate([
            dumin + uLast,
            np.tile(dumin, N-1),
            np.tile(umin, N),
            np.tile(ymin, N),
        ], 1)
        lbA = lbA.reshape(-1,1)
        ubA = np.concatenate([
            dumax + uLast,
            np.tile(dumax, N-1),
            np.tile(umax, N),
            np.tile(ymax, N),
        ], 1)
        ubA = ubA.reshape(-1,1)

        return Ain, lbA, ubA
    
def tridiag(c, u, d, N): 
    # c, u, d are center, upper and lower blocks, repeat N times
    cc = block_diag(*([c]*N)) 
    shift = c.shape[1]
    uu = block_diag(*([u]*N)) 
    uu = np.hstack((np.zeros((uu.shape[0], shift)), uu[:,:-shift]))
    dd = block_diag(*([d]*N)) 
    dd = np.hstack((dd[:,shift:],np.zeros((uu.shape[0], shift))))
    return cc+uu+dd