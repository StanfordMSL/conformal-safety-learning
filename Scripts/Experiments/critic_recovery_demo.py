import numpy as np
import os
import pickle
import matplotlib.pyplot as plt

import BasicTools.helpers as hp
from BasicTools.experiment_info import ExperimentGenerator
from BasicTools.torch_drone import TorchDrone
from Policies.scp_mpc import SCPsolve
import BasicTools.plotting_helpers as vis
from WarningSystem.WarningBaselines.critic_baseline import CriticAlertSystem, plot_drone_risk
from PolicyModification.filter_system import FilteredPolicy
from Policies.cem import CEMCost, CEM
from PolicyModification.critic_recovery import CriticFilterPolicy, CriticCEMCost

if __name__ == '__main__':

    #### User Settings ####
    EXP_NAME = 'pos' # 'pos' for results, could also try 'pos_multi'
    SYS_NAME = 'body' # 'body' for results, could also try 'linear'
    EXP_DIR = os.path.join('..', 'data', EXP_NAME + '_' + SYS_NAME)
    
    # Fix the random seed
    seed = 0
    np.random.seed(seed)

    POLICY_NAME = 'mpc'
    FILTER_SUFFIX = 'critic_recovery'

    # Whether to load or generate training rollouts
    LOAD_DATA = True
    # Whether to load (or fit) the modified policy
    LOAD_FILTER = True
    # Whether to load (or execute from scratch) test runs of the modified policy
    LOAD_TEST = False
    # Whether to save the results
    SAVE = False

    verbose = True

    num_test_runs = 50
    epsilon = 0.1

    #### Load the experiment generator #### 
    exp_gen = pickle.load(open(os.path.join(EXP_DIR, 'exp_gen.pkl'), 'rb'))
    exp = exp_gen.sample_exp()
    bounds = exp_gen.bounds

    #### Load the original policy ####
    policy = pickle.load(open(os.path.join(EXP_DIR, POLICY_NAME + '_policy.pkl'), 'rb'))

    #### Create the critic alerter ####
    num_models = 2
    # state_dim = 9, action_dim = 4
    use_action = True
    layer_sizes = [9 + 4 * use_action, 256, 256, 1]
    batch_size = 1000
    epochs = 1000
    # Found that original 0.005 was too small to get good convergence
    # (i.e., even after loss plateaus all risk values were quite high)
    # Found that 0.05 worse than 0.1, 0.1 better than 0.2 and all similar
    target_polyak = 0.1
    optimizer_args = {'lr': 3 * 1e-4, 'betas':(0.9, 0.999), 'weight_decay': 0}
    # Increasing gamma -> less discounting so in theory Q should be more conservative
    # Potentially pro = reason about risk more proactively, con = more false alarms
    gamma = 0.95
    balance = False
    use_safe = True

    alerter = CriticAlertSystem(num_models, layer_sizes, optimizer_args, batch_size, epochs,
                                target_polyak=target_polyak, gamma=gamma, balance=balance, use_safe=use_safe, verbose=True, use_action=use_action)

    #### Create the recovery policy ####

    # Use torch drone system, same dynamics but then can parallelize
    cem_system = TorchDrone(exp.system.dt, exp.system.Q, exp.system.sat_lim_lb, exp.system.sat_lim_ub)

    max_gen = 20
    num_samples = 100
    num_elite = 10
    init_sigmas = np.array([0.1,0.1,0.1,0.1])
    reset_prob = 0.0
    recovery_policy = CEM(policy.horizon, policy.n, policy.p, cem_system, max_gen, num_samples, num_elite, init_sigmas, 
                          policy.u0, reset_prob, exp.system.sat_lim_lb, exp.system.sat_lim_ub, verbose=False)

    filter_system = CriticFilterPolicy(recovery_policy)

    #### Fit the alerter and filter ####
    if not LOAD_DATA:
        num_fit = 25
        rollouts = hp.execute_rollouts_until(num_fit, 'crash', exp_gen, policy, None, verbose, seed=seed)
    else:
        rollouts = pickle.load(open(os.path.join(EXP_DIR, 'rollouts.pkl'), 'rb'))

    beta = np.round(rollouts.count_subset('crash') / rollouts.num_runs, 3)

    if not LOAD_FILTER:
        # Fit the alerter
        train_losses = alerter.fit(rollouts)

        plt.figure()
        plt.plot(range(1,alerter.epochs+1), train_losses, label='Training')
        plt.xlabel('Epoch (After)')
        plt.ylabel('Loss')
        plt.title('Loss Curve')
        plt.legend()
        plt.grid(True)

        # Now, fit the filter using the alerter
        filter_system.fit(policy, alerter, epsilon)

        if SAVE:
            pickle.dump(filter_system, open(os.path.join(EXP_DIR, f'{POLICY_NAME}_{FILTER_SUFFIX}_policy.pkl'), 'wb'))
    else:
        filter_system = pickle.load(open(os.path.join(EXP_DIR, f'{POLICY_NAME}_{FILTER_SUFFIX}_policy.pkl'), 'rb'))
        alerter = filter_system.alerter

    #### Test Modified Policy ####

    print('Starting test rollouts')

    if not LOAD_TEST:
        # Generate new test rollouts with filtering system
        filter_rollouts = hp.execute_rollouts(num_test_runs, exp_gen, filter_system, None, verbose, seed=seed)

        if SAVE:
            pickle.dump(filter_rollouts, open(os.path.join(EXP_DIR, f'rollouts_{POLICY_NAME}_{FILTER_SUFFIX}.pkl'), 'wb'))

    else:
        filter_rollouts = pickle.load(open(os.path.join(EXP_DIR, f'rollouts_{POLICY_NAME}_{FILTER_SUFFIX}.pkl'), 'rb'))

    error_frac = np.round(filter_rollouts.count_subset('crash') / filter_rollouts.num_runs, 3)

    #### Visualization ####
    figsize = (4.5,3)

    if EXP_NAME == 'pos_multi':
        view_angles = (80,60)
    else:
        view_angles = (75,60)

    # Visualize the test rollouts
    safe_set = filter_rollouts.trajs[0].safe_set
    ax = vis.plot_drone_rollouts(filter_rollouts, ax=None, plot_speed=True, plot_orientation=False, bounds=bounds, 
                                  show=False, view_angles=view_angles, figsize=figsize, solid_error=True)   
    safe_set.plot(bounds=bounds,ax=ax)

    theory_val = np.round(epsilon * beta, decimals=3)
    print(f'Filter C({epsilon}): Error Rate = {error_frac}, Theory Bound = {theory_val}')

    #### Save figures ####

    if EXP_NAME == 'pos':
        output_dir = '../Figures/modify_sim_figs'
    elif EXP_NAME == 'pos_multi':
        output_dir = '../Figures/modify_sim_figs/multi'

    if SAVE:
        name = f'{FILTER_SUFFIX}'
        title = 'Critic Recovery'

        full_name = os.path.join(output_dir, name)
        fig = ax.get_figure()
        fig.suptitle(title)

        # fig.tight_layout()

        # Previously had bbox_inches='tight' but was clipping
        fig.savefig(full_name + '.svg')
        fig.savefig(full_name + '.png', dpi=300)

        ax = safe_set.plot(bounds=bounds)

    # For comparison, plot the train risk (helps verify critic doing well)
    ax.set_title('Train Predicted Risk')
    plot_drone_risk(rollouts, alerter, ax=ax, bounds=bounds, alpha=1, vmin=0, vmax=1, epsilon=None)

    # Can also plot the associated risk   
    ax = safe_set.plot(bounds=bounds)
    ax.set_title('Test Predicted Risk')
    plot_drone_risk(filter_rollouts, alerter, ax=ax, bounds=bounds, alpha=1, vmin=0, vmax=1, epsilon=None)

    # Expect that associated risk should rarely exceed epsilon, because use recovery policy to minimize
    # risk if original action would result in violation
    ax = safe_set.plot(bounds=bounds)
    ax.set_title(r'Test Predicted Risk Exceeds $\epsilon$')
    plot_drone_risk(filter_rollouts, alerter, ax=ax, bounds=bounds, alpha=1, vmin=0, vmax=1, epsilon=epsilon)

    plt.show()
