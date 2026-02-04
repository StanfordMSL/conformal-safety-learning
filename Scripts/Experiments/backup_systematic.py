import numpy as np
import pickle
import matplotlib.pyplot as plt
import copy
import os

import BasicTools.helpers as hp
import BasicTools.geometric_helpers as geom
import BasicTools.plotting_helpers as vis
from BasicTools.experiment_info import ExperimentGenerator
from WarningSystem.CP_alerter import CPAlertSystem
from WarningSystem.WarningBaselines.critic_baseline import CriticAlertSystem
from Policies.scp_mpc import SCPsolve, LinearOLsolve
from WarningSystem.verifying_warning import generate_warning_rollouts, estimate_warning_stats, plot_warning_error, plot_warning_omegas, plot_roc, plot_quants
from PolicyModification.filter_scp import FilteredSCPMPC
from PolicyModification.backup_scp import BackupSCP
from PolicyModification.critic_recovery import CriticFilterPolicy, CriticCEMCost

def generate_filter_data(num_test, exp_gen, policy_model, train_rollouts_list, alert_systems, filter_systems, eps_vals, verbose=True):
    num_reps = len(train_rollouts_list)

    if verbose:
        print('Collecting filtering data')

    # For each training set, for each paired (filtering systems[i], alert_systems[i]), for each epsilon, execute test rollouts
    # test_rollouts_collection[rep][i][j] stores the test_rollouts for the rep'th training set, the i'th filtering system, the j'th epsilon
    test_rollouts_collection = []

    for rep in range(num_reps):
        if verbose:
            print(f'----> On rep {rep}')
        
        train_rollouts = train_rollouts_list[rep]

        one_rep_all_filter_test_rollouts = []
        for i, filter in enumerate(filter_systems):
            filter_system = copy.deepcopy(filter)

            # Fit the associated alerter using the train set
            alerter = copy.deepcopy(alert_systems[i])
            alerter.fit(train_rollouts)

            # Vary epsilon
            one_filter_test_rollouts = []
            for j, epsilon in enumerate(eps_vals):
                
                # Form the filtered policy
                filter_system.fit(policy_model, alerter, epsilon)

                # Estimate error rate on fresh rollouts
                test_rollouts = hp.execute_rollouts(num_test, exp_gen, filter_system, None, True)

                one_filter_test_rollouts.append(test_rollouts)
            
            one_rep_all_filter_test_rollouts.append(one_filter_test_rollouts)
    
        test_rollouts_collection.append(one_rep_all_filter_test_rollouts)

    return test_rollouts_collection

def estimate_filter_error(test_rollouts_collection):
    '''Estimates filtering error rate for different epsilon across train sets.'''
    num_reps = len(test_rollouts_collection)
    num_filters = len(test_rollouts_collection[0])
    num_eps = len(test_rollouts_collection[0][0])

    fracs_arr = np.zeros((num_filters, num_reps, num_eps))
    
    # num_test specifies total number of runs to execute filtered policy    
    for rep in range(num_reps):
        for i in range(num_filters):
            for j in range(num_eps):
                test_rollouts = test_rollouts_collection[rep][i][j]
                fracs_arr[i,rep,j] = test_rollouts.count_subset('crash') / test_rollouts.num_runs

    return fracs_arr

def rejection_bound(eps_vals, avg_omegas, beta):
    """Compute the theoretical rejection bound 
    i.e, if had stochastic policy where did rejection sampling to avoid SUS region."""
    bounds = eps_vals * beta / (eps_vals * beta + avg_omegas * (1-beta))
    return bounds

def projection_bound(eps_vals, avg_omegas, beta):
    """Computes a bound based on the idea that policy proceeds as usual but projects onto
    SUS region boundary if it would originally violate."""
    bounds = beta * (1-(avg_omegas - eps_vals) * (1-beta))
    return bounds

def plot_filter_error(eps_vals, fracs_arr, beta, names, avg_omegas=None, quants=None, ax=None):
    '''Plot estimated and upper bound on conditional and total error without warning.'''
    if ax is None:
        _, ax = plt.subplots()

    # bounds = rejection_bound(eps_vals, avg_omegas, beta)
    # bounds = projection_bound(eps_vals, avg_omegas, beta)
    bounds = eps_vals * beta
    avg_fracs, quant_fracs, ax = plot_quants(eps_vals, fracs_arr, names, quants, ax)
    ax.plot(eps_vals, bounds, color='black', label=r'Heuristic: $\epsilon \beta$', linewidth=2)
    ax.set_xlabel(r'$\epsilon$') # fontsize=14
    ax.set_ylabel('Pr(unsafe)') # fontsize=14
    # ax.set_title(r'Filtered Policy Error Rate as vary $\epsilon$')
    ax.grid(True)
    
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),   # just above the axes
        ncol=3, # 6 total methods -> 2 rows
        frameon=False
    )

    return ax, avg_fracs, quant_fracs, bounds    

if __name__ == "__main__":
    #### User Settings ####
    EXP_NAME = 'pos' # 'pos' for results, can also try 'speed', 'cbf'
    SYS_NAME = 'body' # 'body', 'linear'
    EXP_DIR = os.path.join('..', 'data', EXP_NAME + '_' + SYS_NAME)
    
    POLICY_NAME = 'mpc'

    verbose = True

    # Whether to load (or generate) data for fitting the alert systems
    LOAD_FITTING_DATA = True
    # Whether to load (or generate) data from repeated fitting and running of the modified policy
    LOAD_FILTERING_DATA = True
    # Whether to save the resulting figure
    SAVE = True
    
    # Fix the random seed
    seed = 0
    np.random.seed(seed)

    # Experiment settings
    # Number of warning system fits to use
    num_reps = 20
    # Number of eps per warning system fit
    num_eps = 10
    # Number of rollouts for each fit and for each eps
    num_filter_test = 25
    # Total number of rollouts for each eps = num_filter_test * num_reps
    # Total number of rollouts = num_eps * num_filter_test * num_reps

    #### Load the experiment generator #### 
    exp_gen = pickle.load(open(os.path.join(EXP_DIR, 'exp_gen.pkl'), 'rb'))
    bounds = np.array([[-12.5,12.5],[-12.5,12.5],[0,7.5]])

    #### Load the policy ####
    policy = pickle.load(open(os.path.join(EXP_DIR, POLICY_NAME + '_policy.pkl'), 'rb'))
    # For non-simulation tests, can restore timeouts
    policy.total_timeout = np.inf

    #### Collect CP fitting data ####
    if LOAD_FITTING_DATA:
        test_rollouts = pickle.load(open(os.path.join(EXP_DIR, 'backup_exp_test_rollouts'), 'rb'))
        train_rollouts_list = pickle.load(open(os.path.join(EXP_DIR, 'backup_exp_train_rollouts_list'), 'rb'))
    else:
        num_fit = 25
        num_test = 500
        test_rollouts, train_rollouts_list, beta = generate_warning_rollouts(num_reps, num_test, num_fit, exp_gen, policy, verbose)
        pickle.dump(test_rollouts, open(os.path.join(EXP_DIR, 'backup_exp_test_rollouts'), 'wb'))
        pickle.dump(train_rollouts_list, open(os.path.join(EXP_DIR, 'backup_exp_train_rollouts_list'), 'wb'))
    beta = test_rollouts.count_subset('crash') / test_rollouts.num_runs

    train_rollouts_list = train_rollouts_list[:num_reps]
    # Copy test_rollouts over to form a list
    test_rollouts_list = [test_rollouts] * len(train_rollouts_list)

    # +1e-5 for numerical correctness
    eps_vals = np.linspace(0.1, 0.9, num_eps) + 1e-5

    #### Initialize Alert Systems ####

    # Conformal
    transformer = None
    pwr = True
    type_flag = 'lrt'
    subselect = 50
    cp_alerter = CPAlertSystem(transformer, pwr=pwr, type_flag=type_flag, subselect=subselect)

    # Recovery Critic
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

    critic_alerter = CriticAlertSystem(num_models, layer_sizes, optimizer_args, batch_size, epochs,
                                target_polyak=target_polyak, gamma=gamma, balance=balance, use_safe=use_safe, verbose=False, use_action=use_action)

    #### Initialize Filtering Systems ####

    # Backup (Ours)
    backup_scp = pickle.load(open(os.path.join(EXP_DIR, POLICY_NAME + '_backup_policy.pkl'), 'rb'))
    backup_scp.verbose = False

    # Note: previously also had ablation where do backup but drop polytope constraints. Decided against including
    # because in the given experimental setup did not make much difference. However, in other settings e.g.,
    # nerf navigation experiments adding polytope constraints can yield significant improvement.

    # Naively Constrained (verified/tuned strengths to be repesentative by looking at resulting p-values)    
    Fx = np.hstack([np.vstack([np.eye(3), -np.eye(3)]), np.zeros((6,6))])
    gx = np.concatenate([bounds[:,1], -bounds[:,0]])
    # Found that acts like a hard constraint
    no_track_scp = FilteredSCPMPC(Fx, gx, slack_penalty=100, num_iters=2, prune=False)
    # Acts like a medium-strength constraint
    soft_scp = FilteredSCPMPC(Fx, gx, slack_penalty=10, num_iters=2, prune=False)

    # Recovery RL
    critic_scp = pickle.load(open(os.path.join(EXP_DIR, POLICY_NAME + '_critic_recovery_policy.pkl'), 'rb'))
    critic_scp.gamma = 0.8
    # Increase gamma to be more conservative
    cons_critic_scp = copy.deepcopy(critic_scp)
    cons_critic_scp.gamma = 0.95

    # Each uses these respective alerters
    alert_systems = [cp_alerter, cp_alerter, cp_alerter, critic_alerter, critic_alerter]
    filter_systems = [backup_scp, no_track_scp, soft_scp, critic_scp, cons_critic_scp]
    filter_names = ['Backup MPC', 'Const. MPC', 'Penal. MPC', r'Critic ($\gamma = 0.8$)', r'Critic ($\gamma = 0.95$)']

    #### Get Filtering Data ####

    if LOAD_FILTERING_DATA:
        filtering_test_rollouts = pickle.load(open(os.path.join(EXP_DIR, 'filtering_test_rollouts'), 'rb'))
    else:
        filtering_test_rollouts = generate_filter_data(num_filter_test, exp_gen, policy, train_rollouts_list, alert_systems, filter_systems, eps_vals, verbose=True)
        pickle.dump(filtering_test_rollouts, open(os.path.join(EXP_DIR, 'filtering_test_rollouts'), 'wb'))

    #### Plot Filtering Data ####
    fracs_arr = estimate_filter_error(filtering_test_rollouts)

    ax, avg_fracs, quant_fracs, bounds = plot_filter_error(eps_vals, fracs_arr, beta, filter_names)

    #### Save Figures ####

    output_dir = '../Figures/modify_sim_figs'
    figsize = (5,3)

    if SAVE:
        names = ['mod_systematic']
        axes = [ax]
        for i, name in enumerate(names):
            ax = axes[i]
            full_name = os.path.join(output_dir, name)
            fig = ax.get_figure()

            # Resize
            fig.set_size_inches(*figsize) 
            fig.tight_layout()

            # Previously had bbox_inches='tight' but was clipping
            fig.savefig(full_name + '.svg')
            fig.savefig(full_name + '.png')

    plt.show()
