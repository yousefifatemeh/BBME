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
#from middle_ear.utils import merge_posterior_samples
from sbi.analysis import pairplot
import matplotlib.pyplot as plt
import os

from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import get_original_cwd, to_absolute_path
import glob


@hydra.main(config_path="config", config_name="default")
def run_setup(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    print("Working directory : {}".format(os.getcwd()))
    os.mkdir("figs")
    os.mkdir("posterior_samples")
    os.mkdir("posterior_objects")
    os.mkdir("dataloaders")
    os.mkdir("abc_samples")

    if cfg.all_seeds is not None:
        simulation_noise_seed = cfg.all_seeds
        shuffle_data_seed = cfg.all_seeds
        training_seed = cfg.all_seeds
    else:
        simulation_noise_seed = cfg.shuffle_data_seed
        shuffle_data_seed = cfg.shuffle_data_seed
        training_seed = cfg.training_seed

    ##
    path_prefix=get_original_cwd()
    print("Path Prefix:", path_prefix)
    ##

    dl = DataLoader(
        noise_multiplier=cfg.simulator.noise_multiplier,
        theta_log=cfg.simulator.theta_log,
        path_prefix=get_original_cwd() + "/",
    )

        # Defined for ABC.
    if cfg.simulator.abc_noise:
        abc_noise = cfg.simulator.noise_multiplier
    else:
        abc_noise = 0.0
    dl_no_noise = DataLoader(
            noise_multiplier=abc_noise,
            theta_log=cfg.simulator.theta_log,
            path_prefix=get_original_cwd() + "/",
    )



    num_train = cfg.net.num_train
    save_output = True


    torch.manual_seed(simulation_noise_seed)
    dl.select_training_data()
    dl_no_noise.select_training_data()

    abc_theta, abc_x, _ = dl_no_noise.compute_abc_closest(num_samples=5)
    if cfg.simulator.theta_log:
        basis_10_factor = torch.log(torch.tensor([10.0]))
        abc_theta_exp = torch.exp(abc_theta * basis_10_factor)
    else:
        abc_theta_exp = abc_theta
    np.savetxt(fname=os.getcwd() + "/abc_samples/theta.txt",
            X=abc_theta_exp.numpy(),
            delimiter=",",)
    np.savetxt(fname=os.getcwd() + "/abc_samples/x.txt",
            X=abc_x,
            delimiter=",",)

    theta, x, xo = dl.get_training_data()

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].plot(abc_x.T)
    ax[1].plot(xo)
    ax[2].plot(x[:10, :].T)
    plt.savefig(os.getcwd() + "/figs/stuff.png", dpi=200, bbox_inches="tight")

    _ = torch.manual_seed(shuffle_data_seed)
    random_permutation = torch.randperm(theta.shape[0])
    theta = theta[random_permutation]
    x = x[random_permutation]

    _ = torch.manual_seed(training_seed)
    posterior = run_sbi(
            theta[:num_train],
            x[:num_train],
            xo,
            density_estimator=cfg.net.density_estimator,
            embedded_dims=cfg.net.embedded_dims,
            constrain_prior=cfg.net.constrain_prior,
            save=save_output,
            path_prefix=os.getcwd() + "/",
    )

    limits = get_limits(theta)
    eval_synthetic(
            posterior,
            theta[num_train:],
            x[num_train:],
            limits,
            save=False,
            path_prefix=os.getcwd() + "/",
    )

    eval_experimental(
            posterior,
            xo,
            theta,
            x,
            limits=limits,
            points=abc_theta,
            log_transformed_theta=cfg.simulator.theta_log,
            save=save_output,
            path_prefix=os.getcwd() + "/",
    )
    with open(
            os.getcwd() + "/" + "dataloaders/dataloader.pickle",
            "wb",
    ) as handle:
        pickle.dump(dl, handle)
    with open(
            os.getcwd()
            + "/"
            + "dataloaders/"
            + "dataloader_no_noise.pickle",
            "wb",
    ) as handle:
        pickle.dump(dl_no_noise, handle)

    plt.close("all")


def merge_posterior_samples(path, num_samples=5, save_output=False):

    samples_to_send = []
    samples = np.loadtxt(path + "posterior_samples/samples.txt", delimiter=",")
    samples_to_send.append(samples[:num_samples])
    samples_to_send = np.concatenate(samples_to_send)

    np.savetxt(
        fname=path + "posterior_samples/samples_validate.txt",
        X=samples_to_send,
        delimiter=",",)

    map_to_send = []
    samples = np.loadtxt(path + "posterior_samples/map.txt", delimiter=",")
    map_to_send.append(np.asarray([samples]))
    map_to_send = np.concatenate(map_to_send)

    np.savetxt(
        fname=path + "posterior_samples/map_validate.txt",
        X=map_to_send,
        delimiter=",",)

    filepath = (
        get_original_cwd() + "/data/simulation_data/")
    theta_np = np.loadtxt(filepath + "prior.txt", delimiter=",")
    path = os.getcwd() + "/posterior_samples/"
    theta_pred_np = np.loadtxt(path + "samples_validate.txt", delimiter=",")
    theta_map_np = np.loadtxt(path + "map_validate.txt", delimiter=",")
    fig, ax = plt.subplots(1, 7, figsize=(20, 3))
    for i in range(7):
        ax[i].hist(theta_np[:, i])
        for m in theta_map_np[:, i]:
            ax[i].axvline(m, color="g")
        for sample in theta_pred_np[:, i]:
            ax[i].axvline(sample, color="r")
    if save_output:
        plt.savefig(
            os.getcwd() + "/figs/validation_samples.png",
            dpi=150,
            bbox_inches="tight",
            facecolor="w",
        )
    plt.close("all")


if __name__ == "__main__":
    run_setup()
