import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import pickle
import copy
import os

import BasicTools.nn_utils as nn_utils
import BasicTools.helpers as hp
import BasicTools.plotting_helpers as vis
from BasicTools.experiment_info import ExperimentGenerator
from Policies.scp_mpc import SCPsolve, LinearOLsolve
from WarningSystem.alert_system import AlertSystem

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")            

class CriticAlertSystem(AlertSystem):    
    def __init__(self, num_models, layer_sizes, optimizer_args, batch_size, epochs, target_polyak, 
                 gamma=1, balance=False, use_safe=True, verbose=False, use_action=True):
        self.num_models = num_models
        self.layer_sizes = layer_sizes
        self.batch_size = batch_size
        self.epochs = epochs
        self.target_polyak = target_polyak
        self.gamma = gamma
        self.balance = balance
        self.use_safe = use_safe
        self.verbose = verbose
        self.use_action = use_action

        # Can have multiple critic models
        self.models = []
        for _ in range(self.num_models):
            model = nn_utils.FFReLUNet(layer_sizes, stoch=False, add_sigmoid=True)
            model = model.to(device).double()
            self.models.append(model)

        # Associated target models
        self.targets = []
        for m in self.models:
            t = copy.deepcopy(m).to(device).double()
            for p in t.parameters():
                p.requires_grad_(False)
            self.targets.append(t)

        # Optimizer takes in each model's parameters
        params = [p for m in self.models for p in m.parameters()]
        self.optimizer = torch.optim.Adam(params, **optimizer_args)

    def one_epoch(self, fit):
        '''Perform one epoch of training.'''
        for m in self.models: m.train(fit)
        for t in self.targets: t.eval()
        size = len(self.train_dl.dataset)

        running_loss = 0
        n_seen = 0

        for batch, (x, y) in enumerate(self.train_dl):
            x, y = x.to(device).double(), y.to(device).double()

            # Pessimistic so take max -> batch_size
            # The predicted Q(s_t, a_t)
            pred_stack = torch.stack([model(x).squeeze(-1) for model in self.models], dim=0)
            pred_Q, _ = pred_stack.max(dim=0)

            # The target c_t + (1 - c_t) Q(s_{t+1}, a_{t+1})
            tgt_stack = torch.stack([targ(y[:, :-1]).squeeze(-1) for targ in self.targets], dim=0)
            target_Q, _ = tgt_stack.max(dim=0) # No grad because not in params and turned off grad
            label = y[:, -1] + (1 - y[:, -1]) * self.gamma * target_Q

            # Calculate MSE loss wrt. target
            loss = self.loss_fn(pred_Q, label)
            
            # Track mean over the whole epoch
            bs = x.shape[0]
            running_loss += loss.item() * bs
            n_seen += bs
        
            # Backpropagation
            if fit:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            if self.verbose > 0 and batch % 20 == 0:
                loss, current = loss.item(), batch * len(x)
                print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

            # At end of batch, Polyak average to update each target network
            if fit:
                with torch.no_grad():
                    tau = self.target_polyak
                    for model, target in zip(self.models, self.targets):
                        for p, tp in zip(model.parameters(), target.parameters()):
                            tp.data.mul_(1 - tau).add_(tau * p.data)

        average_loss = running_loss / max(1, n_seen)
        return average_loss

    def train_model(self):
        '''Trains models across epochs.'''
        train_losses = []
        best_models = copy.deepcopy(self.models)
        best_loss = np.inf

        for t in range(self.epochs):
            if self.verbose:
                print(f"Epoch {t+1}\n-------------------------------")
            # Update the weights
            train_loss = self.one_epoch(True)
            train_losses.append(train_loss)
            if train_loss < best_loss:
                best_models = copy.deepcopy(self.models)
                best_loss = train_loss
                if self.verbose:
                    print("Updated best model")
            if self.verbose:
                print(f"Train Error: Avg loss: {train_loss:>8f}")

        return train_losses, best_models

    def prepare_to_train(self, rollouts):
        # 1. Form input and outputs
        # Each sample is s_t, a_t
        X = []
        # Each sample is s_{t+1}, a_{t+1}, c_t (0 = safe, 1 = unsafe)
        Y = []

        if self.use_safe:
            trajs = rollouts.trajs
        else:
            trajs = rollouts.get_flagged_subset('crash')

        for traj in trajs:
            # Shape n x (obs_dim + action_dim)
            num_obs = len(traj.observations)
            num_actions = len(traj.actions)
            if num_obs >= 2 and num_actions >= 2:
                if self.use_action:
                    x = np.hstack([traj.observations[:-2], traj.actions[:-1]])
                    # Append c_t
                    y = np.hstack([traj.observations[1:-1], traj.actions[1:],
                               np.zeros((num_actions-1,1))])
                else:
                    x = np.array(traj.observations[:-1])
                    # Append c_t
                    y = np.hstack([traj.observations[1:], np.zeros((num_obs-1,1))])
            else:
                continue
            # Mark terminal state as unsafe if crash
            if traj.flag == 'crash':
                y[-1,-1] = 1
            X.append(x)
            Y.append(y)
        self.X = np.concatenate(X, axis=0).astype(np.float64)
        self.Y = np.concatenate(Y, axis=0).astype(np.float64)

        # 2. Normalize input and output
        self.X_mean = np.mean(self.X, axis=0)
        self.X_std = np.std(self.X, axis=0)
        self.X = (self.X - self.X_mean) / self.X_std
        # Similarly normalize s,a components of Y
        self.Y[:,:-1] = (self.Y[:,:-1] - self.X_mean) / self.X_std

        # 3. Form the dataloader
        self.train_data = nn_utils.BasicDataset(self.X, self.Y)
        self.train_dl = DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True)

        # 4. Form loss function
        if self.balance:
            # c_t = 0 -> safe, c_t = 1 -> unsafe
            frac_unsafe = np.mean(self.Y[:,-1])
            # This applies to the label y = 1 i.e., unsafe so use frac_unsafe now
            self.weight = torch.tensor([1/frac_unsafe - 1]).to(device).double()
        else:
            self.weight = None
        self.loss_fn = nn_utils.choose_loss(self.weight, "MSE")

    def fit(self, rollouts):
        # Prepare the data
        self.prepare_to_train(rollouts)
        
        # Train the model
        train_losses, self.models = self.train_model()

        return train_losses

    def compute_cutoff(self, eps):
        self.cutoff = eps
    
    def predict(self, observations, actions=None):
        # Note: actions should be not None if use_action True
        # Normalize the observations
        if self.use_action:
            X = np.hstack([observations, actions])
        else:
            X = np.array(observations)
        X = (X - self.X_mean) / self.X_std

        with torch.no_grad():
            X_query = torch.tensor(X, dtype=torch.float64, device=device)
            preds_stack = torch.stack([m(X_query).squeeze(-1) for m in self.models], dim=0)
            preds, _ = preds_stack.max(dim=0)
            risks = preds.cpu().numpy()

        return risks

    def alert(self, observations, actions=None):
        risks = self.predict(observations, actions)
        return risks >= self.cutoff

def plot_drone_risk(rollouts, alerter, d=3, ax=None, bounds=None, alpha=1, vmin=0, vmax=1, epsilon=None):
    if ax is None:
        ax = vis.init_axes(d)

    for traj in rollouts.trajs:
        positions = traj.states[:-1,:d]

        scores = alerter.predict(traj.observations[:-1], traj.actions)
        if epsilon is not None:
            scores = (scores > epsilon)

        if d == 3:
            h = ax.scatter(positions[:,0], positions[:,1], positions[:,2], alpha=alpha, c=scores, vmin=vmin, vmax=vmax)
        else:
            h = ax.scatter(positions[:,0], positions[:,1], alpha=alpha, c=scores, vmin=0, vmax=vmax)

    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    if d == 3:
        ax.set_zlabel('z [m]')

    fig = ax.get_figure()
    fig.colorbar(h, ax=ax)

    vis.set_bounds(bounds, ax)

    return ax

if __name__ == '__main__':
    #### User Settings ####
    EXP_NAME = 'pos' # 'pos', 'speed', 'cbf'
    SYS_NAME = 'body' # 'body', 'linear'
    EXP_DIR = os.path.join('..', 'data', EXP_NAME + '_' + SYS_NAME)
    
    POLICY_NAME = 'mpc'

    LOAD = False

    seed = 0
    np.random.seed(seed)

    verbose = True

    # Conformal settings
    num_test_runs = 100

    #### Load the experiment generator #### 
    exp_gen = pickle.load(open(os.path.join(EXP_DIR, 'exp_gen.pkl'), 'rb'))
    bounds = np.array([[-12.5,12.5],[-12.5,12.5],[0,7.5]])

    #### Load the policy ####
    policy = pickle.load(open(os.path.join(EXP_DIR, POLICY_NAME + '_policy.pkl'), 'rb'))

    ### Define NN alert system ###
    num_models = 2
    # state_dim = 9, action_dim = 4
    use_action = True
    layer_sizes = [9 + 4 * use_action, 256, 256, 1]
    batch_size = 1000
    epochs = 1500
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
                                target_polyak=target_polyak, gamma=gamma, balance=balance, use_safe=use_safe, verbose=verbose, use_action=use_action)

    #### Get training rollouts ####
    if not LOAD:
        num_fit = 25
        rollouts = hp.execute_rollouts_until(num_fit, 'crash', exp_gen, policy, None, verbose, seed=seed)
    else:
        rollouts = pickle.load(open(os.path.join(EXP_DIR, 'rollouts.pkl'), 'rb'))
    beta = np.round(rollouts.count_subset('crash') / rollouts.num_runs, 3)
    print(f'beta = {beta}')

    #### Visualize the training data ####

    view_angles = (55,60)

    # Visualize the training rollouts
    safe_set = rollouts.trajs[0].safe_set
    ax1 = vis.plot_drone_rollouts(rollouts, ax=None, plot_speed=True, plot_orientation=False, bounds=bounds, 
                                  show=False, view_angles=view_angles, figsize=(4.5,3), solid_error=True)   
    safe_set.plot(bounds=bounds,ax=ax1)

    #### Fit alert system ####

    epsilon = 0.2
    train_losses = alerter.fit(rollouts)
    alerter.compute_cutoff(epsilon)
    beta = np.round(rollouts.count_subset('crash') / rollouts.num_runs, 3)

    #### Plot the resulting loss ####
    plt.figure()
    plt.plot(range(1,alerter.epochs+1), train_losses, label='Training')
    plt.xlabel('Epoch (After)')
    plt.ylabel('Loss')
    plt.title('Loss Curve')
    plt.legend()
    plt.grid(True)

    #### Generate new test rollouts with warning system ####
    test_rollouts = hp.execute_rollouts(num_test_runs, exp_gen, policy, alerter, verbose, seed=seed)
    error_frac = np.round(test_rollouts.count_subset('crash') / test_rollouts.num_runs, 3)
    alert_frac = np.round(test_rollouts.count_subset('alert') / test_rollouts.num_runs, 3)

    #### Visualize ####
    safe_set = test_rollouts.trajs[0].safe_set
    ax = safe_set.plot(bounds=bounds)
    theory_val = np.round(epsilon * beta, decimals=3)
    ax.set_title(f'Warning System C({epsilon}): Error Rate = {error_frac}, Alert Rate = {alert_frac}, ' + r'$\epsilon \beta = $' + f'{theory_val}')
    vis.plot_drone_rollouts(test_rollouts, ax, plot_speed=True, plot_orientation=False, bounds=bounds, show=False)

    ax = safe_set.plot(bounds=bounds)
    ax.set_title('Train Predicted Risk')
    plot_drone_risk(rollouts, alerter, ax=ax, bounds=bounds, alpha=1, vmin=0, vmax=1, epsilon=None)

    ax = safe_set.plot(bounds=bounds)
    ax.set_title('Test Predicted Risk')
    plot_drone_risk(rollouts, alerter, ax=ax, bounds=bounds, alpha=1, vmin=0, vmax=1, epsilon=None)

    plt.show()