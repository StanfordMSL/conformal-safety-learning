import numpy as np
import copy
import matplotlib.pyplot as plt

import BasicTools.helpers as hp
import BasicTools.endpoint_sampler as es
from WarningSystem.verifying_warning import estimate_warning_stats_once
from WarningSystem.CP_alerter import CPAlertSystem
import BasicTools.plotting_helpers as vis

def gen_mixture_exps(weights_list, component_samplers, base_exp_gen):
    """Generate experiments with different mixtures over initial conditions."""
    exp_gens = []

    for weights in weights_list:
        # Generate a no-crash hybrid start sampler with given weights
        safe_set = base_exp_gen.safe_set_sampler.sample()
        start_sampler = es.NoCrashSampler(es.HybridSampler(component_samplers, weights), safe_set)
        exp_gen = copy.deepcopy(base_exp_gen)
        exp_gen.start_sampler = start_sampler
        exp_gens.append(exp_gen)

    return exp_gens

def gen_mix_train_rollouts(train_exp_gens, num_reps, num_fit, policy, verbose=True):
    mix_train_rollouts = [] # len(train_weights_list)
    for mix_exp_gen in train_exp_gens:
        train_rollouts_list = [] # len(num_reps)
        for _ in range(num_reps):
            train_rollouts = hp.execute_rollouts_until(num_fit, 'crash', mix_exp_gen, policy, None, verbose)
            train_rollouts_list.append(train_rollouts)
        mix_train_rollouts.append(train_rollouts_list)
    return mix_train_rollouts

def estimate_ood_stats(mix_test_rollouts, mix_train_rollouts, alert_systems, epsilon, verbose=True):
    '''Estimate the Pr(no warning | unsafe) for different training and test conditions.'''
    num_alerters = len(alert_systems)
    num_test_setups = len(mix_test_rollouts)
    num_train_setups = len(mix_train_rollouts)

    # Evaluate for each training setup and each alerter,
    # what is average coverage achieved under each different test setup
    average_miss = np.zeros((num_train_setups, num_alerters, num_test_setups))

    # Total looping: num_train_setups x num_alerters x num_reps x num_test_setups

    # Loop over different training setups
    for train_idx, train_rollouts_list in enumerate(mix_train_rollouts):
        num_reps = len(train_rollouts_list)
        if verbose:
            print(f'----> On training configuration {train_idx}')

        # Repeat for several training datasets under given training setup
        for train_rep, train_rollouts in enumerate(train_rollouts_list):
            if verbose:
                print(f'--> On training rep {train_rep}')

            for i, alerter in enumerate(alert_systems):
                # Fit the alerter once to current training dataset
                alert_system = copy.deepcopy(alerter)
                alert_system.fit(train_rollouts)

                # Evaluate given fitted alerter over different testing setups
                test_miss = np.zeros(len(mix_test_rollouts))              
                for j, test_rollouts in enumerate(mix_test_rollouts):
                    # Scalar test miss rate (conditional probability Pr(unsafe without warning | unsafe))               
                    test_miss[j] = estimate_warning_stats_once(test_rollouts, alert_system, [epsilon], verbose=False)[0].squeeze()

                average_miss[train_idx, i, :] += test_miss / num_reps

    return average_miss

def compute_coverage_gap(calib_weights, test_weights, N):
    """Compute the distribution shift conformal coverage gap between two mixture distributions."""
    tv_dist = 1/2 * np.linalg.norm(calib_weights - test_weights, ord=1)
    gap = N/(N+1) * (2 * tv_dist - tv_dist**2)
    return gap

def vis_dist_shift(mix_test_rollouts, test_weights_list, figsize, bounds=None, view_angles=(55,60)):
    """Visualize the test rollouts to see impact of distribution shift."""
    fig = plt.figure(figsize=figsize, constrained_layout=True)

    axsize = (figsize[0], figsize[1] / len(test_weights_list))

    axes = []
    for i in range(len(test_weights_list)):
        ax = fig.add_subplot(1, len(test_weights_list), i+1, projection='3d')
        ax.view_init(*view_angles)
        axes.append(ax)

    for i, test_rollouts in enumerate(mix_test_rollouts):
        safe_set = test_rollouts.trajs[0].safe_set
        ax = vis.plot_drone_rollouts(test_rollouts, ax=axes[i], plot_speed=True, plot_orientation=False, bounds=bounds, 
                                    show=False, add_colorbar=False, view_angles=view_angles, figsize=axsize, solid_error=True)   
        safe_set.plot(bounds=bounds,ax=ax)
        ax.set_title(r'$\tilde{w}_1$ = ' + f'{test_weights_list[i][0]}', fontsize=10)
        ax.tick_params(labelsize=8)
        ax.set_xlabel(ax.get_xlabel(), fontsize=8)
        ax.set_ylabel(ax.get_ylabel(), fontsize=8)
        ax.set_zlabel(ax.get_zlabel(), fontsize=8, labelpad=0)

        if i != 1:
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.set_zlabel('')
            ax.set_xticklabels('')
            ax.set_yticklabels('')
            ax.set_zticklabels('')
    
    return fig, axes

def plot_ood_stats(test_weights_list, train_weights_list, average_miss, epsilon, num_unsafe, train_colors, alerter_names=None, alerter_markers=None, figsize=None):
    fig, ax = plt.subplots(figsize=figsize)

    num_alerter = average_miss.shape[1]

    # x-axis: test condition (order by w1)
    # y-axis: associated average miss rate
    x_values = [weights[0] for weights in test_weights_list]
    # Use a finer grid for the theoretical bound
    bound_values = np.linspace(x_values[0], x_values[-1], 100)
    bound_weights_list = np.array([bound_values, 1 - bound_values]).T # N x 2

    # For each train setup
    for i, train_weights in enumerate(train_weights_list):
        color = train_colors[i]
        # Compute associated theoretical bound on miss rate (cutting bound at 1)
        bounds = np.clip([epsilon + compute_coverage_gap(train_weights, bound_weights, num_unsafe) for bound_weights in bound_weights_list], 0, 1)

        # For each associated alerter
        for j in range(num_alerter):
            if alerter_markers is not None:
                marker = alerter_markers[j]
            else:
                marker = 'o'
            
            name = r'$w_1 =$' + f'{train_weights[0]}'
            if alerter_names is not None:
                name += f": {alerter_names[j]}"

            # Plot the associated average miss rate across the different test setups
            coverages = average_miss[i,j,:]
            ax.plot(x_values, coverages, marker=marker, color=color, label=name)

            # Plot the associated theoretical bound
            ax.plot(bound_values, bounds, linestyle='dashed', color=color) # label=r'$w_1 =$' + f'{train_weights[0]}: Bound')

    ax.plot(bound_values, epsilon * np.ones(len((bound_values))), linestyle='dashed', color='black', label=r'$\epsilon$')

    ax.set_yticks(np.arange(0,1.1,0.1))
    ax.grid(True)
    ax.set_xlabel(r'Test First Component Weight $\tilde{w}_1$')
    ax.set_ylabel('Pr(no warning | unsafe)')
    ax.legend(loc='upper left')

    fig.suptitle('Miss Rate under Distribution Shift')

    return fig, ax