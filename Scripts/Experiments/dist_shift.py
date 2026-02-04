import pickle
import numpy as np
import os
import matplotlib.pyplot as plt

import BasicTools.helpers as hp
import BasicTools.endpoint_sampler as es
from BasicTools.experiment_info import ExperimentGenerator
from Policies.scp_mpc import SCPsolve, LinearOLsolve
from WarningSystem.CP_alerter import CPAlertSystem

from WarningSystem.verifying_dist_shift import gen_mixture_exps, gen_mix_train_rollouts, estimate_ood_stats, vis_dist_shift, plot_ood_stats


if __name__ == '__main__':
    #### User Settings ####
    EXP_NAME = 'pos'
    SYS_NAME = 'body'
    EXP_DIR = os.path.join('..', 'data', EXP_NAME + '_' + SYS_NAME)
    
    POLICY_NAME = 'mpc'

    verbose = True

    # Whether to load (or generate) the rollouts
    LOAD_DATA = True
    # Whether to save the rollouts
    SAVE_DATA = True
    # Whether to load (or generate) the experimental results
    LOAD = True
    # Whether to save the experimental results and figures
    SAVE = True

    output_dir = '../Figures/dist_shift_figs'

    figsize=(5,3)

    # Fix the random seed
    np.random.seed(0)

    num_mix = 5
    num_test = 100
    num_fit = 25
    num_reps = 10

    # What training mixtures to consider, first index = pos y, second index = neg y component
    train_weights_list = [(0,1), (0.25,0.75), (0.5, 0.5)]
    # cmap = plt.get_cmap('viridis')
    # color_vals = np.linspace(0.6, 1, len(train_weights_list))
    # train_colors = [cmap(v) for v in color_vals]
    train_colors = ['red', 'green', 'blue']

    # Note: ask for the minimum epsilon to be tight
    epsilon = 0.05

    #### Load the experiment generator #### 
    exp_gen = pickle.load(open(os.path.join(EXP_DIR, 'exp_gen.pkl'), 'rb'))
    bounds = np.array([[-12.5,12.5],[-12.5,12.5],[0,7.5]])

    #### Load the policy ####
    policy = pickle.load(open(os.path.join(EXP_DIR, POLICY_NAME + '_policy.pkl'), 'rb'))

    #### Generate the component distributions ####
    xg = exp_gen.goal_sampler.sample(1).squeeze()
    pos_y_sampler = es.RingSampler(center=xg[:3], rad_low=8, rad_high=10, 
                                    z_off_low=-1, z_off_high=1, v_high=0.2, angle_range=(0,np.pi))
    neg_y_sampler = es.RingSampler(center=xg[:3], rad_low=8, rad_high=10, 
                                    z_off_low=-1, z_off_high=1, v_high=0.2, angle_range=(-np.pi,0))
    component_samplers = [pos_y_sampler, neg_y_sampler]

    #### Generate the mixture weights (first entry corresponds to pos y, second to neg y) ####
    w1_list = np.linspace(0.0, 1.0, num_mix)
    test_weights_list = np.array([w1_list, 1 - w1_list]).T # N x 2
    test_exp_gens = gen_mixture_exps(test_weights_list, component_samplers, exp_gen)

    # Consider calibrating using data from a few different training mixtures
    train_exp_gens = gen_mixture_exps(train_weights_list, component_samplers, exp_gen)

    #### Generate the data ####

    print('Collecting data')

    if not LOAD_DATA and not LOAD:
        mix_test_rollouts = []
        for mix_exp_gen in test_exp_gens:
            test_rollouts = hp.execute_rollouts(num_test, mix_exp_gen, policy, None, verbose=True)
            mix_test_rollouts.append(test_rollouts)
        mix_train_rollouts = gen_mix_train_rollouts(train_exp_gens, num_reps, num_fit, policy, verbose=True)
        if SAVE_DATA:
            pickle.dump(mix_train_rollouts, open(os.path.join(EXP_DIR, 'mix_train_rollouts'), 'wb'))
            pickle.dump(mix_test_rollouts, open(os.path.join(EXP_DIR, 'mix_test_rollouts'), 'wb'))
    else:
        mix_test_rollouts = pickle.load(open(os.path.join(EXP_DIR, 'mix_test_rollouts'), 'rb'))
        mix_train_rollouts = pickle.load(open(os.path.join(EXP_DIR, 'mix_train_rollouts'), 'rb'))

    print('Finished collecting data')

    #### Visualize the test data ####
    num_vis = 3
    vis_inds = np.linspace(0, num_mix-1, num_vis).round().astype('int')
    vis_rollouts = [mix_test_rollouts[ind] for ind in vis_inds]
    vis_weights = [test_weights_list[ind] for ind in vis_inds]

    view_angles = (55,60)
    fig1, _ = vis_dist_shift(vis_rollouts, vis_weights, bounds=bounds, figsize=figsize, view_angles=view_angles)

    #### Evaluate the OOD performance ####

    lrt_cp_alerter = CPAlertSystem(transformer=None, pwr=True, type_flag='lrt', subselect=50)
    # norm_cp_alerter = CPAlertSystem(transformer=None, pwr=True, type_flag='norm')
    alert_systems = [lrt_cp_alerter]

    if LOAD:
        dist_shift_miss = pickle.load(open(os.path.join(EXP_DIR, 'dist_shift_miss'), 'rb'))
    else:
        dist_shift_miss = estimate_ood_stats(mix_test_rollouts, mix_train_rollouts, alert_systems, epsilon, verbose=True)

        if SAVE:
            pickle.dump(dist_shift_miss, open(os.path.join(EXP_DIR, 'dist_shift_miss'), 'wb'))

    #### Visualization ####
    fig2, _ = plot_ood_stats(test_weights_list, train_weights_list, dist_shift_miss, epsilon, num_fit, train_colors, None, None, figsize=figsize)

    #### Save figures ####
    
    if SAVE:
        names = ['shift_vis', 'shift_miss']
        figs = [fig1, fig2]

        for i, name in enumerate(names):
            full_name = os.path.join(output_dir, name)
            fig = figs[i]

            # Resize
            fig.set_size_inches(*figsize)

            fig.savefig(full_name + '.svg', bbox_inches='tight')
            fig.savefig(full_name + '.png', dpi=150, bbox_inches='tight')

    plt.show()

