import glob
import numpy as np
import os
import torch
from copy import deepcopy


class DataLoader:
    def __init__(self, 
        noise_multiplier: float = 1.0,
        theta_log: bool = True, 
        path_prefix="."):

        self.noise_multiplier = noise_multiplier
        self.path_prefix = path_prefix
        self.load_sim(theta_log=theta_log)
        self.load_std()
        self.load_ref()

        prior_file = self.path_prefix + 'data/simulation_data/prior.txt'
        self.theta_np = np.loadtxt(prior_file, delimiter=",")
        if theta_log:
            self.theta_np = np.log10(self.theta_np)

    def extract_numerical_identifier(self, filename):
        parts = filename.split('/')[-1].split('_')
        return parts[1] if len(parts) > 1 else None

    def load_sim(self, theta_log: bool = True):
        sim_files_pattern = self.path_prefix + "data/simulation_data/sim_[0-9]*_*.txt"
        sim_files = glob.glob(sim_files_pattern)
        self.num_sim_files = len(sim_files)  
        for file in sim_files:
            identifier = self.extract_numerical_identifier(file)
            data = np.loadtxt(file, delimiter=",").T
            setattr(self, f"sim_{identifier}_np", data)

    def load_std(self):
        std_files_pattern = self.path_prefix + "data/reference_data/std_[0-9]*_*.txt"
        std_files = glob.glob(std_files_pattern)
        for file in std_files:
            identifier = self.extract_numerical_identifier(file)
            data = np.loadtxt(file, delimiter=",").T
            setattr(self, f"std_{identifier}_np", data)

#    def load_ref(self):
#        std_files_pattern = self.path_prefix + "data/reference_data/ref_[0-9]*_*.txt"
#        std_files = glob.glob(std_files_pattern)
#        for file in std_files:
#            identifier = self.extract_numerical_identifier(file)
#            data = np.loadtxt(file, delimiter=",").T
#            setattr(self, f"ref_{identifier}_np", data)

#    def load_ref(self, data_path=None):
#        # Use data_path if provided, otherwise use self.path_prefix
#        base_path = data_path if data_path is not None else self.path_prefix
#        ref_files_pattern = os.path.join(base_path, "data/reference_data", "ref_[0-9]*_*.txt")
#        ref_files = glob.glob(ref_files_pattern)
#        if not ref_files:
#            raise FileNotFoundError("No reference files found in the specified directory")

#        for file in ref_files:
#            identifier = self.extract_numerical_identifier(file)
#            data = np.loadtxt(file, delimiter=",").T
#            setattr(self, f"ref_{identifier}_np", data)


    def load_ref(self, data_path=None):
        # Use data_path if provided, otherwise use self.path_prefix
        base_path = data_path if data_path is not None else self.path_prefix
        
        if 'existing_simulations' in base_path:
            print("Base path:", base_path)
            ref_files_pattern = os.path.join(base_path, "data/reference_data", "ref_[0-9]*_*.txt")
        else:
            print("Base path:", base_path)
            ref_files_pattern = os.path.join(base_path, "ref_[0-9]*_*.txt")

        
        #ref_files_pattern = os.path.join(base_path, "data/reference_data", "ref_[0-9]*_*.txt")
        ref_files = glob.glob(ref_files_pattern)
        for file in ref_files:
            identifier = self.extract_numerical_identifier(file)
            data = np.loadtxt(file, delimiter=",").T
            setattr(self, f"ref_{identifier}_np", data)

    def compute_abc_closest(self, num_samples: int = 10,):
        theta, x, xo = self.get_training_data()
        summed_error = torch.sum(torch.abs(x - xo), axis=1)
        sort_inds = torch.argsort(summed_error)
        best_errors = summed_error[sort_inds[:num_samples]]
        best_theta = theta[sort_inds[:num_samples]]
        best_x = x[sort_inds[:num_samples]]
        best_x_unnorm = self.unnorm(best_x)
        return best_theta, best_x_unnorm, best_errors

    def get_training_data(self):
        self.add_noise(noise_multiplier=self.noise_multiplier)
        self.zscore()
        theta, x, xo = self.concatenate_sims()
        return theta, x, xo

    def add_noise(self, noise_multiplier=1.0):
        if noise_multiplier is None:
            noise_multiplier = self.noise_multiplier
        self.x_noisy_list = []
        for x, xo_std in zip(self.x_list, self.xo_std_list,):
            noise_std = xo_std * noise_multiplier
            noise = torch.randn(x.shape).numpy() * noise_std
            self.x_noisy_list.append(x + noise)
        self.x_noisy_list = deepcopy(self.x_noisy_list)

    def zscore(self, z_score_theta=False):
        if z_score_theta:
            self.theta_tt_mean = torch.mean(self.theta_tt, dim=0)
            self.theta_tt_std = np.std(self.theta_tt, dim=0)
            self.theta_tt_zscored = (self.theta_tt - self.theta_tt_mean) / self.theta_tt_std
        else:
            self.theta_tt_mean = None
            self.theta_tt_std = None
            self.theta_tt_zscored = self.theta_tt

        self.x_mean_list = []
        self.x_std_list = []
        self.x_zscored = []
        self.xo_zscored = []
        for x, xo in zip(self.x_noisy_list, self.xo_list):
            x = torch.as_tensor(x, dtype=torch.float32)
            xo = torch.as_tensor(xo, dtype=torch.float32)
            mean_ = torch.mean(x)
            std_ = torch.std(x)
            self.x_mean_list.append(mean_)
            self.x_std_list.append(std_)

            self.x_zscored.append((x - mean_) / std_)
            self.xo_zscored.append((xo - mean_) / std_)

    def concatenate_sims(self):
        x = torch.cat(self.x_zscored, dim=1)
        xo = torch.cat(self.xo_zscored)
        return self.theta_tt_zscored, x, xo
        

    def unnorm(self, x):
        current_dim = 0
        x_unnorm = []
        for x_noisy, x_mean, x_std in zip(self.x_noisy_list, self.x_mean_list, self.x_std_list):
            num_dims = x_noisy.shape[1]
            x_current = x[:, current_dim : current_dim + num_dims]
            x_current_unnorm = x_current * x_std + x_mean
            current_dim += num_dims
            x_unnorm.append(x_current_unnorm)

        return torch.cat(x_unnorm, dim=1)



    def select_training_data(self) -> None:
        theta = torch.as_tensor(self.theta_np, dtype=torch.float32)

        x_np = []
        xo_np = []
        xo_std_np = []

        for i in range(1, self.num_sim_files + 1):
            sim_attr = f'sim_{i}_np'
            std_attr = f'std_{i}_np'
            ref_attr = f'ref_{i}_np'

            if hasattr(self, sim_attr):
                x_np.append(getattr(self, sim_attr))

            if hasattr(self, std_attr):
                xo_std_np.append(getattr(self, std_attr))

            if hasattr(self, ref_attr):
                xo_np.append(getattr(self, ref_attr))

        self.theta_tt = deepcopy(theta)
        self.x_list = deepcopy(x_np)
        self.xo_std_list = deepcopy(xo_std_np)
        self.xo_list = deepcopy(xo_np)
