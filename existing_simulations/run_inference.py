import pickle
import torch
import numpy as np
import sbi.utils as utils
import torch
from sbi.inference import SNPE, prepare_for_sbi
import matplotlib.pyplot as plt
import pickle
from copy import deepcopy
from torch import nn
from load_data import DataLoader
from run_sbi import run_sbi, eval_synthetic, eval_experimental, get_limits
from run_setup import merge_posterior_samples
from sbi.analysis import pairplot
import matplotlib.pyplot as plt
import os
import glob

from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import get_original_cwd, to_absolute_path
from os import listdir
from os.path import isfile, join



@hydra.main(config_path="config", config_name="inference")
def run_inference(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    print("Working directory : {}".format(os.getcwd()))
    os.mkdir("figs")
    os.mkdir("posterior_samples")
    os.mkdir("abc_samples")
    save_output = True

    path_to_results = "../results/outputs/"
    net_path = cfg.neural_net_path
    data_path = cfg.data_path

    # "/home/michael/Documents/middle_ear/results/outputs/2022-01-25/12-18-24__middle__noise_1.0__log_True__mdn/"

    # a folder might contain multiple setups.
    posterior_path = os.path.join(net_path, "posterior_objects")
    onlyfiles = [f for f in listdir(posterior_path) if isfile(join(posterior_path, f))]

    for file in onlyfiles:

        # the string posterior.pickle is exactly 16 digits long.
        options_str = file[:-16]

        with open(
            net_path + "/posterior_objects/" + options_str + "posterior.pickle", "rb"
        ) as handle:
            posterior = pickle.load(handle)
        with open(
            net_path + "/dataloaders/" + options_str + "dataloader.pickle", "rb"
        ) as handle:
            dl = pickle.load(handle)
        with open(
            net_path + "/dataloaders/" + options_str + "dataloader_no_noise.pickle",
            "rb",
        ) as handle:
            dl_no_noise = pickle.load(handle)
        #with open(
        #    net_path + "/dataloaders/" + options_str + "options.pickle", "rb"
        #) as handle:
        #    option = pickle.load(handle)

        torch.manual_seed(cfg.seed)
        dl.select_training_data()
        dl_no_noise.select_training_data()

        abc_theta, abc_x, _ = dl_no_noise.compute_abc_closest(num_samples=5)
        if cfg.theta_log:
            basis_10_factor = torch.log(torch.tensor([10.0]))
            abc_theta_exp = torch.exp(abc_theta * basis_10_factor)
        np.savetxt(
            fname=os.getcwd() + "/abc_samples/_theta.txt",
            X=abc_theta_exp.numpy(),
            delimiter=",",
        )
        np.savetxt(
            fname=os.getcwd() + "/abc_samples/_x.txt",
            X=abc_x,
            delimiter=",",
        )

        # experimental_path = "/home/michael/Documents/middle_ear/results/sims_210521_updated_fem_10k/Experimental_data/" 
        print("Loading reference data from:", data_path)
        
        reference_data = dl.load_ref(data_path)
        print(reference_data)

        dl.load_ref(data_path)

        dl.select_training_data()
        theta, x, xo = dl.get_training_data()

        torch.manual_seed(0)

        limits = get_limits(theta)

        eval_experimental(
            posterior,
            xo,
            theta,
            x,
            limits=limits,
            points=abc_theta,
            log_transformed_theta=cfg.theta_log,
            save=save_output,
            path_prefix=os.getcwd() + "/",
        )

        plt.close("all")


if __name__ == "__main__":
    run_inference()
