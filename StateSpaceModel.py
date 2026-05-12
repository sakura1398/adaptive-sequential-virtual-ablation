import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler


# =========================================================
# Utilities
# =========================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def normalize_array(arr):
    arr = np.asarray(arr, dtype=float)
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-12)


# =========================================================
# Coordinates
# =========================================================
def build_region_coordinates(grid_size=5):
    """
    Project design choice:
    one hidden functional region per grid cell.
    """
    coords = []
    idx = 0
    for y in range(grid_size):
        for x in range(grid_size):
            coords.append((idx, x, y))
            idx += 1
    return coords


def build_sensor_coordinates(df_sample):
    """
    Sensors remain fixed and come directly from the dataframe.
    """
    coords = []
    for _, row in df_sample.iterrows():
        coords.append((int(row["electrode_id"]), float(row["x"]), float(row["y"])))
    return coords


# =========================================================
# Hidden state x0
# =========================================================
def build_initial_hidden_state(df_sample, feature_cols=None):
    """
    Build x0 from standardized features with equal weighting.

    This is a project modeling choice, not a clinical equation.
    """
    if feature_cols is None:
        feature_cols = ["FI", "Disp", "interaction", "DF"]

    X = df_sample[feature_cols].values
    scaler = StandardScaler()
    Xz = scaler.fit_transform(X)

    x0_raw = np.mean(Xz, axis=1)
    x0 = normalize_array(x0_raw)
    return x0


# =========================================================
# Observation matrix C
# =========================================================
def build_observation_matrix(sensor_coords, region_coords, alpha=1.0):
    """
    Geometry-based observation model:

        C_ij ~ 1 / (1 + alpha * d_ij^2)

    Then row-normalized so each sensor has total observation weight = 1.
    """
    n_sensors = len(sensor_coords)
    n_regions = len(region_coords)

    C = np.zeros((n_sensors, n_regions), dtype=float)

    for i, (_, sx, sy) in enumerate(sensor_coords):
        for j, (_, rx, ry) in enumerate(region_coords):
            d2 = (sx - rx) ** 2 + (sy - ry) ** 2
            C[i, j] = 1.0 / (1.0 + alpha * d2)

        C[i, :] /= (np.sum(C[i, :]) + 1e-12)

    return C


# =========================================================
# Functional similarity and coupling matrix A
# =========================================================
def build_functional_similarity(df_sample, feature_cols=None, tau=1.0):
    """
    Functional similarity from standardized features.
    """
    if feature_cols is None:
        feature_cols = ["FI", "Disp", "interaction", "DF"]

    X = df_sample[feature_cols].values
    scaler = StandardScaler()
    Xz = scaler.fit_transform(X)

    n = Xz.shape[0]
    S = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(n):
            d2 = np.sum((Xz[i] - Xz[j]) ** 2)
            S[i, j] = np.exp(-d2 / (tau ** 2 + 1e-12))

    np.fill_diagonal(S, 0.0)
    return S


def build_coupling_matrix(region_coords, df_sample, beta=1.0, tau=1.0):
    """
    Coupling = structural proximity * functional similarity

        A_ij = exp(-d_ij / beta) * functional_similarity_ij

    Then row-normalized for numerical stability.
    """
    n = len(region_coords)
    S_func = build_functional_similarity(df_sample, tau=tau)

    A = np.zeros((n, n), dtype=float)

    for i, (_, xi, yi) in enumerate(region_coords):
        for j, (_, xj, yj) in enumerate(region_coords):
            if i == j:
                continue

            d = np.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
            structural = np.exp(-d / (beta + 1e-12))
            A[i, j] = structural * S_func[i, j]

    row_sums = np.sum(A, axis=1, keepdims=True) + 1e-12
    A = A / row_sums
    return A


# =========================================================
# State transition F
# =========================================================
def build_state_transition_matrix(A, rho=0.90, eta=0.10):
    """
    State transition:

        F = rho * I + eta * A

    rho : self-persistence
    eta : influence of coupled neighbors
    """
    n = A.shape[0]
    F = rho * np.eye(n) + eta * A

    # stabilize if needed
    eigvals = np.linalg.eigvals(F)
    spectral_radius = np.max(np.abs(eigvals))
    if spectral_radius > 0.99:
        F = F * (0.99 / spectral_radius)

    return F


# =========================================================
# Noise covariances
# =========================================================
def build_noise_covariances(n_regions, n_sensors, q=1e-3, r=(0.02 ** 2)):
    """
    Q = q I
    R = r I

    These are project modeling choices for version 1.
    """
    Q = q * np.eye(n_regions)
    R = r * np.eye(n_sensors)
    return Q, R


# =========================================================
# True hidden trajectory and observations
# =========================================================
def simulate_hidden_trajectory(F, x0_true, Q, n_steps=8, seed=42, clip_state=True):
    """
    Simulate true hidden trajectory:

        x_{k+1} = F x_k + w_k

    This is used only to generate a recursive sequence for testing
    the state estimator.
    """
    rng = np.random.default_rng(seed)
    n_regions = len(x0_true)

    X_true = np.zeros((n_steps, n_regions), dtype=float)
    X_true[0] = x0_true.copy()

    for k in range(1, n_steps):
        w_k = rng.multivariate_normal(mean=np.zeros(n_regions), cov=Q)
        X_true[k] = F @ X_true[k - 1] + w_k

        if clip_state:
            X_true[k] = np.clip(X_true[k], 0.0, 1.0)

    return X_true


def simulate_observation_sequence(C, X_true, R, seed=42):
    """
    Simulate observation sequence:

        y_k = C x_k + v_k
    """
    rng = np.random.default_rng(seed)
    n_steps, _ = X_true.shape
    n_sensors = C.shape[0]

    Y = np.zeros((n_steps, n_sensors), dtype=float)

    for k in range(n_steps):
        v_k = rng.multivariate_normal(mean=np.zeros(n_sensors), cov=R)
        Y[k] = C @ X_true[k] + v_k

    return Y


# =========================================================
# Kalman filter core
# =========================================================
def initialize_kalman_prior(n_regions, prior_value=0.20, prior_var=0.25):
    """
    Non-trivial prior instead of starting from zeros.
    """
    x_init = np.ones(n_regions, dtype=float) * prior_value
    P_init = np.eye(n_regions, dtype=float) * prior_var
    return x_init, P_init


def kalman_predict(x_prev, P_prev, F, Q):
    """
    Prediction step:
        x_pred = F x_prev
        P_pred = F P_prev F^T + Q
    """
    x_pred = F @ x_prev
    P_pred = F @ P_prev @ F.T + Q

    # numerical symmetrization
    P_pred = 0.5 * (P_pred + P_pred.T)
    return x_pred, P_pred


def kalman_update(x_pred, P_pred, y_obs, C, R, project_state=True):
    """
    Update step using Joseph stabilized covariance update.
    """
    n = len(x_pred)
    I = np.eye(n)

    S = C @ P_pred @ C.T + R
    K = P_pred @ C.T @ np.linalg.inv(S)

    innovation = y_obs - (C @ x_pred)
    x_upd = x_pred + K @ innovation

    if project_state:
        x_upd = np.clip(x_upd, 0.0, 1.0)

    # Joseph form for covariance update
    KC = K @ C
    P_upd = (I - KC) @ P_pred @ (I - KC).T + K @ R @ K.T

    # numerical symmetrization
    P_upd = 0.5 * (P_upd + P_upd.T)

    return x_upd, P_upd, K, innovation


def run_kalman_filter_over_sequence(
    F,
    C,
    Q,
    R,
    Y,
    x_init=None,
    P_init=None,
    project_state=True
):
    """
    Run recursive Kalman filtering over a sequence of observations.
    """
    n_steps = Y.shape[0]
    n_regions = F.shape[0]

    if x_init is None or P_init is None:
        x_init, P_init = initialize_kalman_prior(n_regions)

    X_pred = np.zeros((n_steps, n_regions), dtype=float)
    X_upd = np.zeros((n_steps, n_regions), dtype=float)
    P_list = []
    K_list = []
    innovation_list = []

    x_prev = x_init.copy()
    P_prev = P_init.copy()

    for k in range(n_steps):
        x_pred, P_pred = kalman_predict(x_prev, P_prev, F, Q)
        x_upd, P_upd, K, innovation = kalman_update(
            x_pred, P_pred, Y[k], C, R, project_state=project_state
        )

        X_pred[k] = x_pred
        X_upd[k] = x_upd
        P_list.append(P_upd.copy())
        K_list.append(K.copy())
        innovation_list.append(innovation.copy())

        x_prev = x_upd
        P_prev = P_upd

    return {
        "X_pred": X_pred,
        "X_upd": X_upd,
        "P_list": P_list,
        "K_list": K_list,
        "innovation_list": innovation_list,
        "x_init": x_init,
        "P_init": P_init
    }


# =========================================================
# Plotting
# =========================================================
def plot_region_map(region_coords, values, title, save_path=None, cmap="magma"):
    grid_size = int(np.sqrt(len(region_coords)))
    Z = np.zeros((grid_size, grid_size), dtype=float)

    for idx, x, y in region_coords:
        Z[int(y), int(x)] = values[idx]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(Z, annot=True, cmap=cmap, cbar=True, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Region x")
    ax.set_ylabel("Region y")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_matrix(M, title, save_path=None, cmap="viridis"):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(M, cmap=cmap, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Column index")
    ax.set_ylabel("Row index")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_sensor_output(df_sample, y_obs, title, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(
        df_sample["x"],
        df_sample["y"],
        c=y_obs,
        s=250,
        cmap="coolwarm",
        edgecolors="black"
    )

    for _, row in df_sample.iterrows():
        ax.text(
            row["x"], row["y"], str(int(row["electrode_id"])),
            ha="center", va="center", fontsize=9, color="black"
        )

    fig.colorbar(sc, ax=ax, label="Observed value")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_mean_state_trajectory(X_true, X_est, save_path=None):
    """
    Global state summary across time.
    """
    true_mean = np.mean(X_true, axis=1)
    est_mean = np.mean(X_est, axis=1)
    t = np.arange(len(true_mean))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t, true_mean, marker="o", label="True mean hidden state")
    ax.plot(t, est_mean, marker="s", label="Estimated mean hidden state")
    ax.set_title("Mean Hidden State Over Time")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Mean hidden state")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_uncertainty_trace(P_list, save_path=None):
    """
    Trace(P) across time as a scalar uncertainty summary.
    """
    traces = [np.trace(P) for P in P_list]
    t = np.arange(len(traces))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t, traces, marker="o")
    ax.set_title("State Uncertainty Trace Over Time")
    ax.set_xlabel("Time step")
    ax.set_ylabel("trace(P)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_innovation_norm(innovation_list, save_path=None):
    """
    Norm of innovation across time.
    """
    values = [np.linalg.norm(v) for v in innovation_list]
    t = np.arange(len(values))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t, values, marker="o")
    ax.set_title("Innovation Norm Over Time")
    ax.set_xlabel("Time step")
    ax.set_ylabel("||innovation||")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax