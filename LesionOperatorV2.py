import numpy as np
from StateSpaceModel import build_state_transition_matrix


# =========================================================
# Basic lesion on hidden state
# =========================================================
def build_single_region_lesion_operator(n_regions, lesion_idx, lambda_lesion=0.0):
    L = np.eye(n_regions, dtype=float)
    L[lesion_idx, lesion_idx] = lambda_lesion
    return L


def apply_lesion_to_state(x_before, lesion_idx, lambda_lesion=0.0, clip_state=True):
    L = build_single_region_lesion_operator(len(x_before), lesion_idx, lambda_lesion)
    x_after = L @ x_before

    if clip_state:
        x_after = np.clip(x_after, 0.0, 1.0)

    return x_after, L


# =========================================================
# Coupling lesion
# =========================================================
def apply_lesion_to_coupling(A_before, lesion_idx, gamma_lesion=0.0):
    """
    gamma_lesion = 0.0 -> full conduction block
    """
    A_after = A_before.copy()

    # cut outgoing and incoming coupling
    A_after[lesion_idx, :] *= gamma_lesion
    A_after[:, lesion_idx] *= gamma_lesion

    # row normalization, but keep zero rows zero
    row_sums = np.sum(A_after, axis=1, keepdims=True)
    safe_row_sums = np.where(row_sums > 1e-12, row_sums, 1.0)
    A_after = np.where(row_sums > 1e-12, A_after / safe_row_sums, A_after)

    return A_after


# =========================================================
# Stronger post-lesion transition matrix
# =========================================================
def build_post_lesion_transition_matrix(
    A_after,
    lesion_idx,
    rho=0.90,
    eta=0.10,
    scar_leak=0.0,
    zero_lesion_column=True
):
    """
    Build F_after and enforce scar-like suppression.

    Key idea:
    - lesion node should not self-persist strongly
    - lesion node should not drive or receive strong dynamics
    """
    F_after = build_state_transition_matrix(A_after, rho=rho, eta=eta)

    # lesion node dynamics are clamped
    F_after[lesion_idx, :] = 0.0
    F_after[lesion_idx, lesion_idx] = scar_leak

    if zero_lesion_column:
        F_after[:, lesion_idx] = 0.0
        F_after[lesion_idx, lesion_idx] = scar_leak

    return F_after


# =========================================================
# Clamp utilities
# =========================================================
def clamp_state_vector(x, lesion_idx, clamp_value=0.0):
    x = x.copy()
    x[lesion_idx] = clamp_value
    return x


def clamp_covariance(P, lesion_idx, lesion_var=1e-5):
    P = P.copy()
    P[lesion_idx, :] = 0.0
    P[:, lesion_idx] = 0.0
    P[lesion_idx, lesion_idx] = lesion_var
    return P


# =========================================================
# Process noise after lesion
# =========================================================
def inflate_process_noise(
    Q_before,
    lesion_idx,
    A_reference=None,
    neighbor_inflation=4.0,
    lesion_q_scale=0.10
):
    """
    Important change:
    - do NOT inflate Q strongly on lesion node
    - instead inflate nearby/coupled nodes
    """
    Q_after = Q_before.copy()

    # reduce process noise on the scarred node itself
    Q_after[lesion_idx, lesion_idx] *= lesion_q_scale

    if A_reference is not None:
        coupled = np.where(
            (A_reference[lesion_idx] > 1e-6) | (A_reference[:, lesion_idx] > 1e-6)
        )[0]

        for idx in coupled:
            if idx != lesion_idx:
                Q_after[idx, idx] *= neighbor_inflation

    Q_after = 0.5 * (Q_after + Q_after.T)
    return Q_after


# =========================================================
# Transform estimator prior after lesion
# =========================================================
def transform_prior_after_lesion(
    x_est_before,
    P_before,
    lesion_idx,
    lambda_lesion=0.0,
    clamp_value=0.0,
    lesion_var=1e-5
):
    """
    Use previous posterior to form post-lesion prior,
    then clamp lesion node strongly.
    """
    n = len(x_est_before)
    L = build_single_region_lesion_operator(n, lesion_idx, lambda_lesion)

    x_post_prior = L @ x_est_before
    x_post_prior = np.clip(x_post_prior, 0.0, 1.0)
    x_post_prior = clamp_state_vector(x_post_prior, lesion_idx, clamp_value)

    P_post_prior = L @ P_before @ L.T
    P_post_prior = clamp_covariance(P_post_prior, lesion_idx, lesion_var=lesion_var)

    return x_post_prior, P_post_prior, L


# =========================================================
# Hidden disorder metric
# =========================================================
def hidden_disorder_metric(x, mode="mean"):
    x = np.asarray(x, dtype=float)

    if mode == "mean":
        return float(np.mean(x))
    elif mode == "l1_mean":
        return float(np.sum(np.abs(x)) / len(x))
    else:
        raise ValueError(f"Unknown disorder mode: {mode}")


# =========================================================
# Viability
# =========================================================
def largest_connected_component_ratio(A, threshold=1e-3):
    n = A.shape[0]
    B = ((A > threshold) | (A.T > threshold)).astype(int)

    visited = [False] * n
    component_sizes = []

    for start in range(n):
        if visited[start]:
            continue

        stack = [start]
        visited[start] = True
        size = 0

        while stack:
            node = stack.pop()
            size += 1

            neighbors = np.where(B[node] > 0)[0]
            for nb in neighbors:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)

        component_sizes.append(size)

    if len(component_sizes) == 0:
        return 0.0

    return max(component_sizes) / n


def check_viability(x_after, A_after, theta_min=0.05, gamma_min=0.5, threshold=1e-3):
    mean_activity = float(np.mean(x_after))
    lcc_ratio = largest_connected_component_ratio(A_after, threshold=threshold)

    ok_activity = mean_activity >= theta_min
    ok_connectivity = lcc_ratio >= gamma_min

    return {
        "mean_activity": mean_activity,
        "largest_component_ratio": lcc_ratio,
        "ok_activity": bool(ok_activity),
        "ok_connectivity": bool(ok_connectivity),
        "is_viable": bool(ok_activity and ok_connectivity)
    }


# =========================================================
# Post-lesion true trajectory with hard clamp
# =========================================================
def simulate_post_lesion_hidden_trajectory(
    F_after,
    x0_post,
    Q_after,
    lesion_idx,
    n_steps=8,
    seed=123,
    clamp_value=0.0,
    clip_state=True
):
    """
    Simulate true post-lesion trajectory, while keeping the lesion node
    scar-like at every time step.
    """
    rng = np.random.default_rng(seed)
    n_regions = len(x0_post)

    X = np.zeros((n_steps, n_regions), dtype=float)
    X[0] = x0_post.copy()
    X[0] = clamp_state_vector(X[0], lesion_idx, clamp_value)

    for k in range(1, n_steps):
        w_k = rng.multivariate_normal(mean=np.zeros(n_regions), cov=Q_after)
        X[k] = F_after @ X[k - 1] + w_k

        if clip_state:
            X[k] = np.clip(X[k], 0.0, 1.0)

        X[k] = clamp_state_vector(X[k], lesion_idx, clamp_value)

    return X


# =========================================================
# Full lesion evaluation
# =========================================================
def evaluate_single_lesion_v2(
    x_before,
    A_before,
    Q_before,
    lesion_idx,
    lambda_lesion=0.0,
    gamma_lesion=0.0,
    rho=0.90,
    eta=0.10,
    scar_leak=0.0,
    theta_min=0.05,
    gamma_min=0.5,
    disorder_mode="mean"
):
    x_after0, L = apply_lesion_to_state(
        x_before=x_before,
        lesion_idx=lesion_idx,
        lambda_lesion=lambda_lesion,
        clip_state=True
    )

    # hard clamp the lesioned node
    x_after0 = clamp_state_vector(x_after0, lesion_idx, clamp_value=0.0)

    A_after = apply_lesion_to_coupling(
        A_before=A_before,
        lesion_idx=lesion_idx,
        gamma_lesion=gamma_lesion
    )

    F_after = build_post_lesion_transition_matrix(
        A_after=A_after,
        lesion_idx=lesion_idx,
        rho=rho,
        eta=eta,
        scar_leak=scar_leak,
        zero_lesion_column=True
    )

    Q_after = inflate_process_noise(
        Q_before=Q_before,
        lesion_idx=lesion_idx,
        A_reference=A_before,
        neighbor_inflation=4.0,
        lesion_q_scale=0.10
    )

    D_before = hidden_disorder_metric(x_before, mode=disorder_mode)
    D_after0 = hidden_disorder_metric(x_after0, mode=disorder_mode)
    delta0 = D_before - D_after0

    viability = check_viability(
        x_after=x_after0,
        A_after=A_after,
        theta_min=theta_min,
        gamma_min=gamma_min
    )

    return {
        "lesion_idx": lesion_idx,
        "L": L,
        "x_before": x_before,
        "x_after0": x_after0,
        "A_before": A_before,
        "A_after": A_after,
        "F_after": F_after,
        "Q_after": Q_after,
        "D_before": D_before,
        "D_after0": D_after0,
        "delta0": delta0,
        "viability": viability
    }