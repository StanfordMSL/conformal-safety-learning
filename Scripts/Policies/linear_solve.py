import cvxpy as cvx
import numpy as np
import scipy.sparse as sparse
import scipy.linalg as linalg
import time

class LinearOLsolve():
    """Does one open-loop trajectory optimization with affine dynamics and linearized avoidance constraints."""

    def __init__(self, horizon, n, p, n_x=0, n_u=0, n_x_eq=0, slack_penalty=np.inf, retry=False, **solver_args):
        # T where plan for x0, x1, ..., xT and u0, u1, ..., uT-1
        self.horizon = horizon

        # State and control dimensions (per time)
        self.n = n
        self.p = p

        # Total number of state and input inequality constraints across entire horizon i.e., summed over time
        # If these numbers change, a new LinearOLsolve object should be instantiated
        self.n_x = n_x
        self.n_u = n_u
        # Total number of state equality constraints (beyond dynamic constraints)
        self.n_x_eq = n_x_eq

        # Coefficient to add to cost multiplying slack variable
        self.slack_penalty = slack_penalty

        self.retry = retry

        self.solver_args = solver_args

        # Initialize optimization variables
        self.x = cvx.Variable(self.horizon * self.n)
        self.u = cvx.Variable((self.horizon-1) * self.p)
        
        # Slack variable associated with linearized ellipsoid constraints
        # Previously had cvx.Variable(1) but found this was causing optimization numerical issues
        self.slack = cvx.Variable(max(self.n_x,1))
        self.eq_slack = cvx.Variable(max(self.n_x_eq,1))

        self.start_state = cvx.Parameter(self.n)
        self.goal_state_block = cvx.Parameter(self.horizon * self.n)
        # Allow for a nonzero target control action
        self.goal_u_block = cvx.Parameter((self.horizon-1) * self.p)

        self.dyn_constr = []
        self.state_constr = []
        self.state_constr_eq = []
        self.input_constr = []

        self.A_block = cvx.Parameter((self.n * (self.horizon-1), self.n * (self.horizon-1)))
        self.B_block = cvx.Parameter((self.n * (self.horizon-1), self.p * (self.horizon-1)))
        self.C_block = cvx.Parameter(self.n * (self.horizon-1))

        if self.n_x:
            self.F_x_block = cvx.Parameter((self.n_x, self.n * self.horizon))
            self.g_x_block = cvx.Parameter(self.n_x)
        if self.n_u:
            self.F_u_block = cvx.Parameter((self.n_u, self.p * (self.horizon-1)))
            self.g_u_block = cvx.Parameter(self.n_u)
        if self.n_x_eq:
            self.H_x_block = cvx.Parameter((self.n_x_eq, self.n * self.horizon))
            self.h_x_block = cvx.Parameter(self.n_x_eq)

        self.CQ_block = cvx.Parameter((self.n * self.horizon, self.n * self.horizon), PSD=True)
        self.CR_block = cvx.Parameter((self.p * (self.horizon-1), self.p * (self.horizon-1)), PSD=True)
        # Penalize sum_{t=1}^{T-1} ||u_t - u_{t-1}||_S^2
        self.S_block = cvx.Parameter((self.p * (self.horizon - 2), self.p * (self.horizon-2)), PSD=True)

        self.regQ_block = cvx.Parameter((self.n * self.horizon, self.n * self.horizon), PSD=True)
        self.regR_block = cvx.Parameter((self.p * (self.horizon-1), self.p * (self.horizon-1)), PSD=True)

        self.x_reg_block = cvx.Parameter(self.horizon * self.n)
        self.u_reg_block = cvx.Parameter((self.horizon-1) * self.p)

    def build_cost_matrices(self, CQ_list, CR_list, S_list=None, regQ=None, regR=None):
        """Build and store necessary cost matrices known a priori for repeated use."""
        self.CQ_block.value = linalg.block_diag(*CQ_list)
        self.CR_block.value = linalg.block_diag(*CR_list)

        if len(S_list):
            self.S_block.value = linalg.block_diag(*S_list)

        if regQ is not None:
            self.regQ_block.value = linalg.block_diag(*([regQ] * self.horizon))

        if regR is not None:
            self.regR_block.value = linalg.block_diag(*([regR] * (self.horizon-1)))

    def build_dynamics_constraints(self, A_list, B_list, C_list):
        """Enforce constraint that x(t+1) = Ad x(t) + Bd u(t) + Cd"""
        self.A_block.value = sparse.block_diag(A_list) # A_list features A0, A1, A2, ..., AT-1
        self.B_block.value = sparse.block_diag(B_list) # B_list features B0, B1, B2, ..., BT-1
        self.C_block.value = np.hstack(C_list) # C_list features C0, C1, C2, ..., CT-1

    def build_state_inequality_constraints(self, F_x_list, g_x_list):
        if self.slack_penalty == np.inf:
            F_block = sparse.block_diag(F_x_list)
            g_block = np.hstack(g_x_list)
        else:
            # Normalize each row to make slack more interprettable as modifying distance to halfspace
            norms = []
            for F_x in F_x_list:
                row_norms = np.linalg.norm(F_x, axis=1)
                # To avoid divide by 0
                row_norms[row_norms == 0] = 1
                norms.append(row_norms)
            F_block = sparse.block_diag([F_x / norms[i][:,np.newaxis] for i, F_x in enumerate(F_x_list)])
            g_block = np.hstack([g_x / norms[i] for i, g_x in enumerate(g_x_list)])

        self.F_x_block.value = F_block
        self.g_x_block.value = g_block

    def build_input_constraints(self, F_u_list, g_u_list):
        self.F_u_block.value = sparse.block_diag(F_u_list)
        self.g_u_block.value = np.hstack(g_u_list)

    def build_state_equality_constraints(self, H_x_list, h_x_list):
        if self.slack_penalty == np.inf:
            H_block = sparse.block_diag(H_x_list)
            h_block = np.hstack(h_x_list)
        else:
            # Normalize each row to make slack more interprettable as modifying distance to halfspace
            norms = np.concatenate([np.linalg.norm(H_x, axis=1) if H_x.shape[0] else [0] for H_x in H_x_list])
            norms[norms == 0] = 1 # To avoid divide by 0
            norms = norms[:,np.newaxis]
            H_block = sparse.block_diag([H_x / norms[i][:,np.newaxis] if H_x.shape[0] else H_x for i, H_x in enumerate(H_x_list)])
            h_block = np.hstack([h_x / norms[i] for i, h_x in enumerate(h_x_list)])

        self.H_x_block.value = H_block
        self.h_x_block.value = h_block

    def build_constraints(self):
        """Build and store constraints known a priori for possible repeated use."""
        self.dyn_constr = [self.x[self.n:] == self.A_block @ self.x[:-self.n] + self.B_block @ self.u + self.C_block]
        if self.n_u > 0:
            self.input_constr = [self.F_u_block @ self.u <= self.g_u_block]
        if self.n_x > 0:
            if self.slack_penalty == np.inf:
                self.state_constr = [self.F_x_block @ self.x <= self.g_x_block]
            else:
                self.state_constr = [self.F_x_block @ self.x <= self.g_x_block + self.slack]
        if self.n_x_eq > 0:
            if self.slack_penalty == np.inf:
                self.state_constr_eq = [self.H_x_block @ self.x == self.h_x_block]
            else:
                self.state_constr_eq = [cvx.abs(self.H_x_block @ self.x - self.h_x_block) <= self.eq_slack]

        self.constraints = self.dyn_constr + self.input_constr + self.state_constr + self.state_constr_eq
        
        # Add starting state constraint
        self.constraints += [self.x[:self.n] == self.start_state]

    def build_cost(self):
        """Define the cost function for possible repeated use."""
        self.x_cost = cvx.quad_form(self.x-self.goal_state_block, self.CQ_block)
        self.u_cost = cvx.quad_form(self.u-self.goal_u_block, self.CR_block)

        if self.slack_penalty < np.inf:
            self.slack_cost = self.slack_penalty * cvx.sum(cvx.abs(self.slack)) + self.slack_penalty * cvx.sum(cvx.abs(self.eq_slack)) # **2
        else:
            self.slack_cost = 0

        if self.S_block.value is not None:
            self.smooth_cost = cvx.quad_form(self.u[self.p:] - self.u[:-self.p], self.S_block)
        else:
            self.smooth_cost = 0
        
        self.reg_cost = 0
        if self.regQ_block.value is not None:
            self.reg_cost += cvx.quad_form(self.x - self.x_reg_block, self.regQ_block)
        if self.regR_block.value is not None:
            self.reg_cost += cvx.quad_form(self.u - self.u_reg_block, self.regR_block)

        self.cost = self.x_cost + self.u_cost + self.slack_cost + self.reg_cost + self.smooth_cost

    def build_problem(self):
        """Build the constraints and cost then form the cvxpy optimization problem."""
        self.build_constraints()
        self.build_cost()
        self.problem = cvx.Problem(cvx.Minimize(self.cost), self.constraints)

    def solve(self, x0, xf, uf=None, x_lin=None, u_lin=None):
        """Given current x0 and goal state xf solve for optimal trajectory."""

        # xf can either be a single-state or a 
        # concatenated array of multiple states for tracking
        if len(xf) == len(x0):
            xf_block = np.concatenate([xf]*self.horizon)  
        else:
            xf_block = xf.copy()

        self.start_state.value = x0
        self.goal_state_block.value = xf_block

        if uf is None:
            uf = np.zeros(self.p)
        if len(uf) == self.p:
            uf_block = np.concatenate([uf]*(self.horizon-1))
        else:
            uf_block = uf.copy()

        self.goal_u_block.value = uf_block

        if x_lin is not None:
            self.x_reg_block.value = x_lin.flatten()

        if u_lin is not None:
            self.u_reg_block.value = u_lin.flatten()

        solver_failed = False
        try:
            # t0 = time.time()
            # NOTE: Can try using CLARABEL here, it is slower but
            # results in better solutions empirically
            self.problem.solve(solver='CLARABEL', **self.solver_args)
            # print('x_cost', self.x_cost.value)
            # print('u_cost', self.u_cost.value)
            # print('smooth_cost', self.smooth_cost.value)
            # print('slack_cost', self.slack_cost.value)
            # print('reg_cost', self.reg_cost.value)
            # tf = time.time()
            # print('Just solve time', tf - t0)
        except cvx.SolverError:
            solver_failed = True

        if not solver_failed:
            # Unpack the solution
            status = self.problem.status
        else:
            status = 'solver_error'
        
        # if status != 'optimal':
        #     print('status', status)

        if self.retry:
            try:
                timeout = self.solver_args['time_limit']
            except KeyError:
                timeout = np.inf

            if self.slack_penalty < np.inf:
                slack_start = self.slack_penalty
                runtime = time.time()
                while status in ['infeasible', 'infeasible_inaccurate', 'solver_error'] and runtime < timeout:
                    # Try again with smaller slack value
                    self.slack_penalty = 0.01 * self.slack_penalty

                    print('Reduced slack penalty', self.slack_penalty)

                    self.build_problem()
                    
                    solver_failed = False        
                    try:
                        # NOTE: Can try using CLARABEL here, it is slower but
                        # results in better solutions empirically
                        self.problem.solve(solver='OSQP', **self.solver_args)
                    except cvx.SolverError:
                        solver_failed = True

                    if not solver_failed:
                        # Unpack the solution
                        status = self.problem.status
                    else:
                        status = 'solver_error'

                # Reset the slack value
                self.slack_penalty = slack_start

        x_flat = self.x.value

        if x_flat is not None:
            x_traj = x_flat.reshape((self.horizon, self.n))
        else:
            x_traj = None
        
        u_flat = self.u.value
        
        if u_flat is not None:
            u_traj = u_flat.reshape((self.horizon-1, self.p))
        else:
            u_traj = None
        
        slack_val = self.slack.value

        return x_traj, u_traj, slack_val