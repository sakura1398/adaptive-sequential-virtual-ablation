import numpy as np
from StateSpaceModel import build_state_transition_matrix


# =========================================================
# 1. Lesion operator on hidden state
# =========================================================
def build_single_region_lesion_operator(n_regions, lesion_idx, lambda_lesion=0.0):
    """
    Build lesion operator L such that:

        x_after = L x_before

    lambda_lesion = 0.0  -> full electrical silencing
    lambda_lesion = 0.1  -> severe suppression but not full zero
    """
    L = np.eye(n_regions, dtype=float)
    L[lesion_idx, lesion_idx] = lambda_lesion
    return L


def apply_lesion_to_state(x_before, lesion_idx, lambda_lesion=0.0, clip_state=True):
    """
    Apply lesion to the hidden state.
    """
    L = build_single_region_lesion_operator(len(x_before), lesion_idx, lambda_lesion)
    x_after = L @ x_before

    if clip_state:
        x_after = np.clip(x_after, 0.0, 1.0)

    return x_after, L


# =========================================================
# 2. Lesion operator on coupling
# =========================================================
def apply_lesion_to_coupling(A_before, lesion_idx, gamma_lesion=0.0):
    """
    Reduce coupling to/from the ablated region.

    gamma_lesion = 0.0 -> full conduction block
    gamma_lesion = 0.1 -> strongly reduced coupling
    """
    A_after = A_before.copy()

    A_after[lesion_idx, :] *= gamma_lesion
    A_after[:, lesion_idx] *= gamma_lesion

    # re-normalize rows for numerical stability
    row_sums = np.sum(A_after, axis=1, keepdims=True) + 1e-12
    A_after = A_after / row_sums

    return A_after


# =========================================================
# 3. Hidden disorder metric
# =========================================================
def hidden_disorder_metric(x, mode="mean"):
    """
    Version-1 disorder metric:
    mean hidden abnormal burden

    Other options can be added later if needed.
    """
    x = np.asarray(x, dtype=float)

    if mode == "mean":
        return float(np.mean(x))
    elif mode == "l1_mean":
        return float(np.sum(np.abs(x)) / len(x))
    else:
        raise ValueError(f"Unknown disorder mode: {mode}")


# =========================================================
# 4. Viability
# =========================================================
def largest_connected_component_ratio(A, threshold=1e-3):
    """
    Compute ratio of largest connected component
    from a thresholded undirected adjacency matrix.
    """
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
    """
    Viability constraints:
    1) enough total activity remains
    2) graph remains sufficiently connected
    """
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
# 5. Post-lesion dynamics
# =========================================================
def build_post_lesion_transition_matrix(A_after, rho=0.90, eta=0.10):
    """
    Rebuild F after lesion from the updated coupling matrix.
    """
    F_after = build_state_transition_matrix(A_after, rho=rho, eta=eta)
    return F_after


def inflate_process_noise(Q_before, lesion_idx, inflation_factor=8.0, neighbor_inflation=2.0, A_reference=None):
    """
    After lesion, the system should temporarily become more uncertain.

    We increase process noise:
    - strongly at the lesioned region
    - mildly at regions coupled to it
    """
    Q_after = Q_before.copy()

    # lesion region gets strong inflation
    Q_after[lesion_idx, lesion_idx] *= inflation_factor

    # neighboring / coupled regions get mild inflation
    if A_reference is not None:
        coupled = np.where((A_reference[lesion_idx] > 1e-6) | (A_reference[:, lesion_idx] > 1e-6))[0]
        for idx in coupled:
            if idx != lesion_idx:
                Q_after[idx, idx] *= neighbor_inflation

    Q_after = 0.5 * (Q_after + Q_after.T)
    return Q_after


def transform_prior_after_lesion(x_est_before, P_before, lesion_idx,
                                 lambda_lesion=0.0,
                                 state_inflation=0.05):
    """
    The estimator should not restart from zero after lesion.
    It should transform the previous posterior into a post-lesion prior.

    x_post_prior = L x_est_before
    P_post_prior = L P_before L^T + inflation
    """
    n = len(x_est_before)
    L = build_single_region_lesion_operator(n, lesion_idx, lambda_lesion)

    x_post_prior = L @ x_est_before
    x_post_prior = np.clip(x_post_prior, 0.0, 1.0)

    P_post_prior = L @ P_before @ L.T
    P_post_prior[lesion_idx, lesion_idx] += state_inflation

    P_post_prior = 0.5 * (P_post_prior + P_post_prior.T)
    return x_post_prior, P_post_prior, L


# =========================================================
# 6. One-shot lesion evaluation
# =========================================================
def evaluate_single_lesion(
    x_before,
    A_before,
    Q_before,
    lesion_idx,
    lambda_lesion=0.0,
    gamma_lesion=0.0,
    rho=0.90,
    eta=0.10,
    theta_min=0.05,
    gamma_min=0.5,
    disorder_mode="mean"
):
    """
    Apply lesion and return the full post-lesion system pieces.
    """
    x_after0, L = apply_lesion_to_state(
        x_before=x_before,
        lesion_idx=lesion_idx,
        lambda_lesion=lambda_lesion,
        clip_state=True
    )

    A_after = apply_lesion_to_coupling(
        A_before=A_before,
        lesion_idx=lesion_idx,
        gamma_lesion=gamma_lesion
    )

    F_after = build_post_lesion_transition_matrix(
        A_after=A_after,
        rho=rho,
        eta=eta
    )

    Q_after = inflate_process_noise(
        Q_before=Q_before,
        lesion_idx=lesion_idx,
        inflation_factor=8.0,
        neighbor_inflation=2.0,
        A_reference=A_before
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