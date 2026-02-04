import numpy as np
from scipy.stats import truncnorm, binom
import time
from abc import ABC, abstractmethod 

from Policies.policy import Policy

class CEMCost():
    @abstractmethod
    def __init__(self):
        # Handle any additional params that need to be set
        pass

    @abstractmethod
    def reset(xf):
        # Reset to allow cost to be goal-dependent
        pass
    
    @abstractmethod
    def compute_cost(states, actions):
        # Should be able to take in num_samples x horizon x n, num_samples x horizon-1 x p states, actions
        pass

class CEM(Policy):
    def __init__(self, horizon, n, p, system, max_gen, num_samples, num_elite, init_sigmas, 
                 u0=None, reset_prob=0, sat_limit_lb=None, sat_limit_ub=None, verbose=False):
        self.horizon = horizon # Includes x0
        self.n = n
        self.p = p
        # Note: we'll assume system can take in multiple states, actions at once i.e., in batch
        self.system = system
        # Starting guess for optimization if no warm-start provided
        # If None, default to 0
        self.u0 = u0 if u0 is not None else np.zeros(self.p)
        # How frequently a sample should be drawn using u0 to allow for resetting
        self.reset_prob = reset_prob
        self.verbose = verbose

        self.sat_limit_lb = sat_limit_lb
        self.sat_limit_ub = sat_limit_ub
        if self.sat_limit_lb is None:
            self.sat_limit_lb = -np.inf * np.ones(self.p)
        if self.sat_limit_ub is None:
            self.sat_limit_ub = np.inf * np.ones(self.p)

        # Maximum number of generations to perform
        self.max_gen = max_gen
		# Number of action sequences to draw in each generation
        self.num_samples = num_samples
		# Number of elite samples to keep in each generation
        self.num_elite = num_elite
        # Initial std to use when generating actions
        self.init_sigmas = init_sigmas

        # Action distribution
        self.mus = None
        self.sigmas = None

        # Associated info
        self.elite_seqs = None
        self.elite_costs = None
        self.avg_stats = None

    def set_cost_function(self, cem_cost):
        self.cem_cost = cem_cost

    def reset(self, xf=None):
        self.mus = None
        self.sigmas = None
        self.elite_seqs = None
        self.elite_costs = None
        self.avg_stats = None
        if xf is not None:
            self.xf = xf.copy()
            self.cem_cost.reset(xf)

    def fit(self, rollouts):
        pass

    def generate_plans(self, mus, sigmas, reset_mus):
        """
        mus, sigmas, reset_mus: (T, p)
        returns: (num_samples, T, p)
        """
        mus       = np.asarray(mus, dtype=np.float64)
        sigmas    = np.asarray(sigmas, dtype=np.float64)
        reset_mus = np.asarray(reset_mus, dtype=np.float64)
        T, p = mus.shape

        num_reset    = int(binom.rvs(self.num_samples, self.reset_prob))
        num_nonreset = self.num_samples - num_reset

        def draw_batch(loc_tp, scale_tp, num_draws):
            if num_draws == 0:
                return np.empty((0, T, p), dtype=np.float64)

            # Expand to (num_draws, T, p)
            loc   = np.broadcast_to(loc_tp,   (num_draws, T, p))
            scale = np.broadcast_to(scale_tp, (num_draws, T, p))
            scale = np.maximum(scale, 1e-12)  # avoid zero/neg

            low  = np.broadcast_to(self.sat_limit_lb, (num_draws, T, p))
            high = np.broadcast_to(self.sat_limit_ub, (num_draws, T, p))

            # Standardize bounds for truncnorm
            a = (low  - loc) / scale
            b = (high - loc) / scale

            # Let truncnorm infer output shape from params (size=None)
            rs = getattr(self, "rng", None)  # optional: self.rng = np.random.default_rng(...)
            samples = truncnorm.rvs(a, b, loc=loc, scale=scale, size=None, random_state=rs)
            return samples

        # Non-reset: around current mus
        nonreset = draw_batch(mus, sigmas, num_nonreset)
        # Reset: around reset_mus (reuse sigmas; change if you have reset sigmas)
        reset = draw_batch(reset_mus, sigmas, num_reset)

        action_samples = np.concatenate([reset, nonreset], axis=0)  # (num_samples, T, p)

        return action_samples

    def propogate_plans(self, x, plans):
        # plans shape num_samples x horizon-1 x p

        # Each entry in states shape num_samples x n
        states = [np.repeat(x[np.newaxis,:], repeats=plans.shape[0], axis=0)]

        for i in range(plans.shape[1]):
            states.append(self.system.dynamics_step(states[-1], plans[:,i]))
        # num_samples x horizon+1 x n
        states = np.array(states).transpose((1,0,2))

        return states

    def compute_plan_costs(self, x, plans):
        # plans is shape num_samples x horizon-1 x p
        
        # Apply the system dynamics to convert into trajectories
        states = self.propogate_plans(x, plans)
        costs = self.cem_cost.compute_cost(states, plans)
        return costs

    def one_generation(self, x, mus, sigmas, reset_mus):
        """Perform one generation of CEM."""
        # 1. Draw num_samples new action sequences
        plans = self.generate_plans(mus, sigmas, reset_mus)

        # 2. Assess each of the action sequences for feasibility and cost
        costs = self.compute_plan_costs(x, plans)

        # 3. Identify the elite samples
        # Assumes lower cost is better
        ordered = np.argsort(costs)

        # 4. Return the elite sequences and their corresponding statistics
        elite_inds = ordered[:self.num_elite]
        elite_seqs = plans[elite_inds,:,:]
        elite_costs = costs[elite_inds]

        return elite_seqs, elite_costs

    def get_moments(self, x, init_plan=None):
        t0 = time.time()

        # 0. Initialize mus, sigmas
        reset_mus = np.repeat(self.u0[np.newaxis,:], repeats=self.horizon-1, axis=0)
        if init_plan is not None:
            # init_plan shape horizon x n
            mus = init_plan.copy()
        else:
            if self.mus is not None:
                # Shift solution from last time
                mus = np.concatenate([self.mus[1:,:], self.mus[-1:,:]])
            else:
                mus = reset_mus
        sigmas = self.init_sigmas

        # Track the average elite cost over time
        avg_stats = []

        # Potentially add an early stopping tolerance criterion
        for gen in range(self.max_gen):
            elite_seqs, elite_costs = self.one_generation(x, mus, sigmas, reset_mus)
            avg_stats.append(np.mean(elite_costs))
            # Update the sampling distribution based on elite samples
            mus = np.mean(elite_seqs, axis=0)
            sigmas = np.std(elite_seqs, axis=0)
            if self.verbose > 1:
                print("Finished gen " + str(gen) + " avg_stats[gen] = " + str(avg_stats[gen])) 

        # Record/store the final outputs
        self.mus = mus
        self.sigmas = sigmas
        self.elite_seqs = elite_seqs
        self.elite_costs = elite_costs
        self.avg_stats = avg_stats

        tf = time.time()

        if self.verbose > 0:
            print(f'Solve time = {tf - t0}')

        return self.mus, self.sigmas
    
    def solve(self, x, init_plan=None):
        u_traj, sigmas = self.get_moments(x, init_plan)
        x_traj = self.propogate_plans(x, u_traj[np.newaxis,:]).squeeze()
        x_traj_hist = x_traj[None,:,:]
        u_traj_hist = u_traj[None,:,:]

        return x_traj_hist, u_traj_hist, np.max(sigmas)

    def apply_onestep(self, x, init_plan=None):
        mus = self.get_moments(x, init_plan)[0]
        return mus[0]

class QuadraticCEMCost(CEMCost):

    def __init__(self, CQ_list, CR_list):
        self.Q = np.array(CQ_list) # (T+1, n, n)
        self.R = np.array(CR_list) # (T, p, p)

    def reset(self, xf):
        self.xf = xf.copy()

    def compute_cost(self, states, actions):
        # states:  (B, T+1, n)
        # actions: (B, T, p)
        xdiff = states - self.xf[None, None, :]  # (B, T+1, n)

        # state cost: (B, T+1)
        cx = np.einsum('btn,tnk,btk->bt', xdiff, self.Q, xdiff, optimize=True)

        # action cost: (B, T)
        cu = np.einsum('btm,tmk,btk->bt', actions, self.R, actions, optimize=True)

        # total per-sample cost
        total = cx.sum(axis=1) + cu.sum(axis=1)  # (B,)

        return total

if __name__ == "__main__":
    import os
    from BasicTools.torch_drone import TorchDrone
    import pickle
    from control import dlqr

    import matplotlib.pyplot as plt
    from BasicTools.experiment_info import ExperimentGenerator
    import BasicTools.helpers as hp
    import BasicTools.plotting_helpers as vis

    #### User Settings ####
    EXP_NAME = 'pos' # 'pos', 'pos_multi', 'speed', 'cbf', 'nerf'
    SYS_NAME = 'body' # 'body', 'linear'
    EXP_DIR = os.path.join('..', 'data', EXP_NAME + '_' + SYS_NAME)
    
    # Fix the random seed
    seed = 0
    np.random.seed(seed)

    POLICY_NAME = 'cem'

    verbose = 1

    # Whether to impose control saturation limits
    CONTROL_CONSTR = True

    #### Load the experiment generator #### 
    exp_gen = pickle.load(open(os.path.join(EXP_DIR, 'exp_gen.pkl'), 'rb'))
    exp = exp_gen.sample_exp()

    # Modify the system to be the torch version of drone
    exp.system = TorchDrone(exp.system.dt, exp.system.Q, exp.system.sat_lim_lb, exp.system.sat_lim_ub)

    bounds = exp.bounds

    # Can use for a simple test setup
    # exp.xs = np.array([6.5,-1.25,0.75, 0,0,np.pi/2, 0,0,0])
    # exp.xg = np.array([-6,0,1, 0.0,0.0,np.pi/2, 0.0,0.0,0.0])

    #### Initialize the policy ####
    horizon = 20
    n = 9
    p = 4

    # Actual controller
    q_p = 1
    q_z = 1 # 1 for sim experiments, 100 for hardware
    q_v = 50 # Originally 50, can reduce to go faster
    q_e = 0.5 # 0.5 for sim experiments, 5 for hardware
    q_w = 0.5
    q_f = 0.1
    CQ = np.diag([q_p, q_p, q_z, q_e, q_e, q_e, q_v, q_v, q_v])
    CR = np.diag([q_f, q_w, q_w, q_w])

    u0 = np.array([9.81,0,0,0])
    A, B, C = exp.system.dynamics_jac(exp.xg, u0)
    K, CQf, E = dlqr(A, B, CQ, CR)

    sat_lim_ub = exp.system.sat_lim_ub
    sat_lim_lb = exp.system.sat_lim_lb

    # Impose a control saturation constraint
    if not CONTROL_CONSTR:
        sat_lim_lb = None
        sat_lim_ub = None

    xg = exp.xg
    CQ_list = [CQ] * (horizon-1) + [CQf]
    CR_list = [CR] * (horizon-1)

    cem_cost = QuadraticCEMCost(CQ_list, CR_list)
    
    max_gen = 20 # Increased to 40, not much difference
    num_samples = 100 # Increased to 1000, not much difference
    num_elite = 10 # Increase to 100 (when at num_samples = 1000), not much difference
    init_sigmas = np.array([0.1,0.1,0.1,0.1])
    reset_prob = 0.0
    solver = CEM(horizon, n, p, exp.system, max_gen, num_samples, num_elite, init_sigmas, u0, reset_prob, sat_lim_lb, sat_lim_ub, verbose=False)
    solver.set_cost_function(cem_cost)
    solver.reset(xg)

    # Can first visualize open-loop
    ax = exp.safe_set.plot(bounds=bounds)
    x_traj_hist, u_traj_hist, slack, ax = vis.vis_open_loop(exp.xs, solver, ax=ax, bounds=bounds)

    # Also, visualize the associated stats
    plt.subplots()
    plt.plot(range(1,len(solver.avg_stats)+1), solver.avg_stats)
    plt.xlabel('CEM Generation')
    plt.ylabel('Average Elite Sample Cost')
    plt.title('CEM Costs Over Generation')

    plt.show()

    num_runs = 1
    traj = hp.run_policy(exp, solver, None, seed=seed)
    rollouts = hp.Rollouts([traj])

    ax = exp.safe_set.plot(bounds=bounds)
    vis.plot_drone_rollouts(rollouts, ax, plot_speed=True, plot_orientation=True, bounds=bounds, show=False)
    view_angles=(15,60)
    ax.view_init(*view_angles)

    num_vis = min(num_runs, 5)
    for i in range(num_vis):
        state_fig, control_fig = vis.plot_drone_coordinates(rollouts.trajs[i], dt=exp.system.dt)
        state_fig.suptitle(f'Rollout {i}')
        control_fig.suptitle(f'Rollout {i}')
    plt.show()