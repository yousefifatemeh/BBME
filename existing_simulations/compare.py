# fig_map_plus_5samples.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 0) PATHS (فقط این دو تا را تنظیم کن)
# =========================
ROOT = Path("/Users/fatemeh/Documents/McGillUniversity/BBME/SBI code/SBI_nn/existing_simulations")
RUN  = Path("/Users/fatemeh/Documents/McGillUniversity/BBME/SBI code/SBI_nn/existing_simulations/data/sbi_outputs/2026-02-01/10-52-47/0__maf__NumTrain_9999__EmbeddedDim_50__Noise_1.0__LogTheta_True__Seed1__ConstrainedPrior_True")

THETA_LOG10 = True          # چون LogTheta_True بوده
K_SHOW = 5                  # تعداد نمونه‌های سبز
SHOW_D = None               # None یعنی همه پارامترها، یا مثلا 7 بگذار برای کوچک‌تر شدن پنل A
MAX_SCATTER = 3000          # برای سریع‌تر شدن پنل A
SEED = 0

# =========================
# 1) FILES
# =========================
prior_path   = ROOT / "data/simulation_data/prior.txt"          # (N,D) theta-space
paraset_path = ROOT / "data/simulation_data/ParaSet1.csv"       # header has names
freq_path    = ROOT / "data/simulation_data/frequency.txt"      # (F,)

# simulations (F x N)
sim_paths = [
    ROOT / "data/simulation_data/sim_1_vmag.txt",
    ROOT / "data/simulation_data/sim_2_vph.txt",
    ROOT / "data/simulation_data/sim_3_zmag.txt",
    ROOT / "data/simulation_data/sim_4_zph.txt",
    ROOT / "data/simulation_data/sim_5_abs.txt",
]

# reference (F,)
ref_paths = [
    ROOT / "data/reference_data/ref_1_vmag.txt",
    ROOT / "data/reference_data/ref_2_vph.txt",
    ROOT / "data/reference_data/ref_3_zmag.txt",
    ROOT / "data/reference_data/ref_4_zph.txt",
    ROOT / "data/reference_data/ref_5_abs.txt",
]

# posterior outputs
map_path     = RUN / "posterior_samples/map.txt"       # (D,)
samples_path = RUN / "posterior_samples/samples.txt"   # (Ns x D)

# =========================
# 2) Load helpers
# =========================
def load_txt(path: Path) -> np.ndarray:
    try:
        return np.loadtxt(path, delimiter=",")
    except Exception:
        return np.loadtxt(path)

def load_names_from_paraset(csv_path: Path) -> list[str]:
    with open(csv_path, "r") as f:
        header = f.readline().strip()
    return [h.strip() for h in header.split(",")]

def nearest_indices(query_log: np.ndarray, prior_log: np.ndarray) -> np.ndarray:
    """
    query_log: (M, D)
    prior_log: (N, D)
    returns: (M,) argmin L2 distances
    """
    M = query_log.shape[0]
    N = prior_log.shape[0]
    idx = np.empty(M, dtype=int)

    chunk = 200
    for i in range(0, M, chunk):
        j = min(i + chunk, M)
        Q = query_log[i:j]  # (c,D)
        d2 = np.sum((Q[:, None, :] - prior_log[None, :, :])**2, axis=2)  # (c,N)
        idx[i:j] = np.argmin(d2, axis=1)
    return idx

# =========================
# 3) Load all data
# =========================
rng = np.random.default_rng(SEED)

f = load_txt(freq_path).reshape(-1)          # (F,)
prior = load_txt(prior_path)                 # (N,D)
names = load_names_from_paraset(paraset_path)

map_vec = load_txt(map_path).reshape(-1)     # (D,)
post = load_txt(samples_path)
if post.ndim == 1:
    post = post.reshape(1, -1)

sims = [load_txt(p) for p in sim_paths]      # each (F,N)
refs = [load_txt(p).reshape(-1) for p in ref_paths]

N, D = prior.shape
F = f.size
assert len(names) == D, f"ParaSet1.csv header length {len(names)} != D {D}"
for k, S in enumerate(sims):
    assert S.shape == (F, N), f"sim_{k+1} shape must be (F,N)=({F},{N}), got {S.shape}"
for k, r in enumerate(refs):
    assert r.size == F, f"ref_{k+1} must be (F,), got {r.shape}"

print("Loaded OK: prior", prior.shape, "post", post.shape, "sim", sims[0].shape)

# =========================
# 4) Choose 5 posterior samples + find nearest prior columns
# =========================
Ns = post.shape[0]
pick = rng.choice(Ns, size=min(K_SHOW, Ns), replace=False)
post_k = post[pick, :]  # (K,D)

if THETA_LOG10:
    prior_log = np.log10(prior)
    map_log = map_vec
    post_k_log = post_k
else:
    prior_log = prior
    map_log = map_vec
    post_k_log = post_k

idx_map = nearest_indices(map_log.reshape(1, -1), prior_log)[0]
idx_k   = nearest_indices(post_k_log, prior_log)  # (K,)

# Extract spectra
spec_map = [S[:, idx_map] for S in sims]                    # list of 5 vectors (F,)
spec_k   = [[S[:, idx_k[i]] for S in sims] for i in range(len(idx_k))]  # K x 5 x F

# =========================
# 5) Panel A data (scatter background)
# =========================
post_sc = post
if Ns > MAX_SCATTER:
    sc_idx = rng.choice(Ns, size=MAX_SCATTER, replace=False)
    post_sc = post[sc_idx, :]

if SHOW_D is None:
    SHOW_D = D
SHOW_D = min(SHOW_D, D)
dims = list(range(SHOW_D))

# =========================
# 6) Plot
# =========================
fig = plt.figure(figsize=(16, 9))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.15)

# ---- A) Pair-plot (lower triangle + hist diag)
gsA = gs[0].subgridspec(SHOW_D, SHOW_D, wspace=0.05, hspace=0.05)

for i, di in enumerate(dims):
    for j, dj in enumerate(dims):
        ax = fig.add_subplot(gsA[i, j])

        if i < j:
            ax.axis("off")
            continue

        if i == j:
            ax.hist(post_sc[:, di], bins=40, density=True, alpha=0.9)
            ax.axvline(map_vec[di], linewidth=2)  # MAP red line
            for s in post_k[:, di]:
                ax.axvline(s, linewidth=1)        # samples green lines
        else:
            ax.scatter(post_sc[:, dj], post_sc[:, di], s=3, alpha=0.15)
            ax.scatter([map_vec[dj]], [map_vec[di]], s=60)      # MAP red dot
            ax.scatter(post_k[:, dj], post_k[:, di], s=60)      # samples green dots

        if i < SHOW_D - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(names[dj], fontsize=9)

        if j > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(names[di], fontsize=9)

# ---- B) Spectra compare: ref black, MAP red, samples dark-green
gsB = gs[1].subgridspec(5, 1, hspace=0.25)

titles = ["Stapes |V|", "Stapes phase", "Impedance |Z|", "Impedance phase", "Absorbance"]

for k in range(5):
    ax = fig.add_subplot(gsB[k, 0])
    ax.set_xscale("log")

    # ref (black)
    ax.plot(f, refs[k], linewidth=2.2, color="black", label="ref")

    # MAP (red)
    ax.plot(f, spec_map[k], linewidth=2.2, color="red", label="MAP")

    # samples (dark-green)
    for i in range(len(idx_k)):
        ax.plot(f, spec_k[i][k], linewidth=1.6, color="darkgreen",
                alpha=0.95, label="samples" if i == 0 else None)

    if k in [0, 2]:
        ax.set_yscale("log")

    ax.set_title(titles[k], fontsize=11)
    if k < 4:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("Frequency (Hz)", fontsize=11)

    if k == 0:
        ax.legend(loc="best", fontsize=9)

fig.suptitle("A) Posterior params (MAP + 5 samples)   B) Spectra: ref vs MAP + 5 samples", fontsize=14)

out_png = RUN / "fig_map_plus_5samples.png"
out_pdf = RUN / "fig_map_plus_5samples.pdf"
fig.savefig(out_png, dpi=200, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
print("Saved:", out_png)
print("Saved:", out_pdf)
plt.show()
