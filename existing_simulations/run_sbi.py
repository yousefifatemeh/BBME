import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import sbi.utils as utils
from sbi.inference import SNPE
from sbi.analysis import pairplot
import pickle
from copy import deepcopy
import numpy as np


class SummaryNet(nn.Module):
    def __init__(self, input_dim, embedded_dims):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 50),
            nn.ReLU(),
            nn.Linear(50, 50),
            nn.ReLU(),
            nn.Linear(50, embedded_dims),
        )

    def forward(self, x):
        return self.net(x)


def run_sbi(
    theta,
    x,
    xo,
    density_estimator,
    embedded_dims,
    constrain_prior=True,
    save=True,
    path_prefix=".",
):

    if density_estimator == "mdn":
        neural_net = utils.posterior_nn("mdn", z_score_theta=True, z_score_x=False)
    else:
        embedding_net = SummaryNet(input_dim=x.shape[1], embedded_dims=embedded_dims)
        neural_net = utils.posterior_nn(
            density_estimator,
            z_score_theta=True,
            z_score_x=False,
            embedding_net=embedding_net,
        )

    theta_mins, _ = torch.min(theta, dim=0)
    theta_maxs, _ = torch.max(theta, dim=0)
    prior = utils.BoxUniform(low=theta_mins, high=theta_maxs)
    prior = prior if constrain_prior else None

    inference = SNPE(prior=prior, density_estimator=neural_net)
    density_estimator = inference.append_simulations(theta, x).train(max_num_epochs=500)
    posterior = inference.build_posterior()

    if save:
        with open(
            path_prefix + "posterior_objects/posterior.pickle",
            "wb",
        ) as handle:
            pickle.dump(posterior, handle)

    return posterior


def eval_synthetic(
    posterior,
    theta,
    x,
    limits,
    log_transformed_theta: bool = True,
    save=True,
    path_prefix=".",
):
    num_samples = 2
    xo = x[:num_samples]
    gt = theta[:num_samples]

    i = 0
    for gt_, xo_ in zip(gt, xo):
        posterior_samples = posterior.sample((1000,), x=xo_)
        if log_transformed_theta:
            basis_10_factor = torch.log(torch.tensor([10.0]))
            posterior_samples_exp = torch.exp(posterior_samples * basis_10_factor)
        ticks = deepcopy(limits)
        ticks[ticks > 1] = np.round(ticks[ticks > 1])
        _ = pairplot(
            posterior_samples_exp,
            limits=limits,
            points=gt_,
            upper="kde",
            diag="kde",
            ticks=ticks,
            points_colors="r",
            figsize=(9, 9),
            title=f"Synthetic data posterior {i}\n" ,
        )
        if save:
            plt.savefig(
                path_prefix + "figs/" + f"posterior_synthetic_{i}.pdf",
                bbox_inches="tight",
                facecolor="w",
            )
        i += 1


def eval_experimental(
    posterior,
    xo,
    theta,
    x,
    limits,
    points,
    log_transformed_theta: bool = True,
    save=True,
    path_prefix=".",
):
    torch.manual_seed(0)
    print("xo", xo)
    posterior_samples = posterior.sample((1000,), x=xo)
    print("samples", posterior_samples)
    map_ = posterior.map(x=xo, num_iter=100, show_progress_bars=False)

    if log_transformed_theta:
        basis_10_factor = torch.log(torch.tensor([10.0]))
        posterior_samples_exp = torch.exp(posterior_samples * basis_10_factor)
        map_exp = torch.exp(map_ * basis_10_factor)
    if save:
        np.savetxt(
            fname=path_prefix + "posterior_samples/samples.txt",
            X=posterior_samples_exp.numpy()[:1000],
            delimiter=",",
        )
        np.savetxt(
            fname=path_prefix + "posterior_samples/map.txt",
            X=map_exp.numpy(),
            delimiter=",",
        )

    ticks = deepcopy(limits)
    ticks[ticks > 1] = np.round(ticks[ticks > 1])
    _ = pairplot(
        posterior_samples,
        limits=limits,
        points=torch.cat((posterior_samples[:5], map_.unsqueeze(0)), dim=0)
        .numpy()
        .tolist(),
        upper="kde",
        diag="kde",
        ticks=ticks,
        points_colors=["b"] * points.shape[0] + ["r"],
        points_offdiag={"markersize": 10},
        figsize=(9, 9),
        title="Experimental data posterior\n" ,
    )
    if save:
        plt.savefig(
            path_prefix + "figs/" + f"posterior_experimental.pdf",
            bbox_inches="tight",
            facecolor="w",
        )


def get_limits(theta):
    lower, _ = torch.min(theta, dim=0)
    upper, _ = torch.max(theta, dim=0)

    lower = lower.unsqueeze(0)
    upper = upper.unsqueeze(0)

    limits = torch.cat((lower, upper), dim=0).T
    return limits
