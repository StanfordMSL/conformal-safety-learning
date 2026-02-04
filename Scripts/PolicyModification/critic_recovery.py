import numpy as np
import copy

from PolicyModification.filter_system import FilteredPolicy
from Policies.cem import CEMCost, CEM

class CriticCEMCost(CEMCost):
    def __init__(self, alerter):
        self.alerter = copy.deepcopy(alerter)

    def reset(self, xf):
        pass

    def compute_cost(self, states, actions):
        # states: (B, T+1, n)
        # actions: (B, T, p)

        # Flatten
        flat_obs = states[:,:-1,:].reshape((-1,states.shape[-1]))
        flat_actions = actions.reshape((-1,actions.shape[-1]))

        # B*T risks
        flat_risks = self.alerter.predict(flat_obs, flat_actions)

        # Reshape into (B,T)
        risks = flat_risks.reshape((actions.shape[0],actions.shape[1]))

        # Sum over each T-length action sequence -> (B,)
        traj_risks = np.sum(risks, axis=1)

        return traj_risks

class CriticFilterPolicy(FilteredPolicy):
    """Wrapper to implement SCP MPC with auxilliary recovery policy to do gradient descent on critic."""
    def __init__(self, recovery_policy: CEM):
        # Note: cost function not yet set
        self.recovery_policy = recovery_policy

    def reset(self, xf):
        self.mpc_solver.reset(xf)
        self.recovery_policy.reset(xf)

    def fit(self, policy_model, alerter, eps):
        """Modify original policy_model to account for alerter."""
        self.alerter = copy.deepcopy(alerter)
        self.eps = eps
        self.alerter.compute_cutoff(self.eps)

        # policy_model is the original mpc model
        # Reset so can copy
        policy_model.reset(policy_model.xf)
        self.mpc_solver = copy.deepcopy(policy_model)

        # Set the cost for the CEM recovery policy
        # Use the critic/alerter look-ahead risk
        cem_cost = CriticCEMCost(self.alerter)
        self.recovery_policy.set_cost_function(cem_cost)

    def solve(self, x):
        # 1. Query the original policy
        x_traj_hist, u_traj_hist, slack_val = self.mpc_solver.solve(x)
        orig_action = u_traj_hist[-1][0]

        # 2. Query the critic alerter
        to_alert = self.alerter.alert(x, orig_action)
        # 3. Use original if no alert
        if not to_alert:
            return x_traj_hist, u_traj_hist, slack_val
        # 4. Otherwise use recovery policy
        else:
            # Debug to verify that recovery is getting called:
            # print('Recovery policy activated')
            
            # a. Warm-start the recovery policy using original policy solution
            self.recovery_policy.mus = u_traj_hist[-1]
            x_traj_hist, u_traj_hist, slack_val = self.recovery_policy.solve(x)
            # b. Update the warm-start for original policy (for next solve)
            # That way, original policy not working with out-of-date states/controls
            self.mpc_solver.x_traj = x_traj_hist[-1]
            self.mpc_solver.u_traj = u_traj_hist[-1]
            return x_traj_hist, u_traj_hist, slack_val

    def get_moments(self, x):
        return self.apply_onestep(x)

    def apply_onestep(self, x):
        _, u_traj_hist, _ = self.solve(x)
        return u_traj_hist[-1][0]