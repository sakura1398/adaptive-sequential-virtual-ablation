import numpy as np
import matplotlib.pyplot as plt

from StateSpaceModel import kalman_predict, kalman_update


def _diag_values(M):
    return np.diag(M).copy()


def _safe_diag_matrix(diag_values, min_val=1e-8):
    diag_values = np.maximum(diag_values, min_val)
    return np.diag(diag_values)


def apply_hard_clamp_to_state_and_cov(
    x,
    P,
    clamp_indices=None,
    clamp_values=None,
    clamp_variance=1e-5
):
    """
    Force selected state indices to fixed values and keep their uncertainty tiny.
    """
    if clamp_indices is None or len(clamp_indices) == 0:
        return x, P

    x = x.copy()
    P = P.copy()

    for idx, value in zip(clamp_indices, clamp_values):
        x[idx] = value
        P[idx, :] = 0.0
        P[:, idx] = 0.0
        P[idx, idx] = clamp_variance

    return x, P


def adaptive_update_measurement_noise(
    R_prev,
    innovation,
    alpha_r=0.10,
    r_min=1e-5,
    r_max=5e-2
):
    prev_diag = _diag_values(R_prev)
    target_diag = np.clip(innovation ** 2, r_min, r_max)

    new_diag = (1.0 - alpha_r) * prev_diag + alpha_r * target_diag
    R_new = _safe_diag_matrix(new_diag, min_val=r_min)
    return R_new


def adaptive_update_process_noise(
    Q_prev,
    state_correction,
    alpha_q=0.10,
    q_min=1e-5,
    q_max=1e-2,
    lesion_boost=1.0
):
    prev_diag = _diag_values(Q_prev)
    target_diag = np.clip((state_correction ** 2) * lesion_boost, q_min, q_max)

    new_diag = (1.0 - alpha_q) * prev_diag + alpha_q * target_diag
    Q_new = _safe_diag_matrix(new_diag, min_val=q_min)
    return Q_new


def run_adaptive_kalman_filter_over_sequence_v2(
    F,
    C,
    Q_init,
    R_init,
    Y,
    x_init,
    P_init,
    project_state=True,
    alpha_q=0.10,
    alpha_r=0.10,
    q_min=1e-5,
    q_max=1e-2,
    r_min=1e-5,
    r_max=5e-2,
    lesion_boost_schedule=None,
    clamp_indices=None,
    clamp_values=None,
    clamp_variance=1e-5
):
    n_steps = Y.shape[0]
    n_regions = F.shape[0]

    if lesion_boost_schedule is None:
        lesion_boost_schedule = np.ones(n_steps, dtype=float)
    else:
        lesion_boost_schedule = np.asarray(lesion_boost_schedule, dtype=float)

    X_pred = np.zeros((n_steps, n_regions), dtype=float)
    X_upd = np.zeros((n_steps, n_regions), dtype=float)

    P_list = []
    K_list = []
    innovation_list = []

    Q_list = []
    R_list = []
    q_level_list = []
    r_level_list = []

    x_prev = x_init.copy()
    P_prev = P_init.copy()
    Q_curr = Q_init.copy()
    R_curr = R_init.copy()

    for k in range(n_steps):
        # predict
        x_pred, P_pred = kalman_predict(x_prev, P_prev, F, Q_curr)
        x_pred, P_pred = apply_hard_clamp_to_state_and_cov(
            x_pred, P_pred,
            clamp_indices=clamp_indices,
            clamp_values=clamp_values,
            clamp_variance=clamp_variance
        )

        # update
        x_upd, P_upd, K, innovation = kalman_update(
            x_pred, P_pred, Y[k], C, R_curr, project_state=project_state
        )

        x_upd, P_upd = apply_hard_clamp_to_state_and_cov(
            x_upd, P_upd,
            clamp_indices=clamp_indices,
            clamp_values=clamp_values,
            clamp_variance=clamp_variance
        )

        # adaptive Q and R
        state_correction = x_upd - x_pred
        boost_k = lesion_boost_schedule[k]

        Q_next = adaptive_update_process_noise(
            Q_prev=Q_curr,
            state_correction=state_correction,
            alpha_q=alpha_q,
            q_min=q_min,
            q_max=q_max,
            lesion_boost=boost_k
        )

        R_next = adaptive_update_measurement_noise(
            R_prev=R_curr,
            innovation=innovation,
            alpha_r=alpha_r,
            r_min=r_min,
            r_max=r_max
        )

        X_pred[k] = x_pred
        X_upd[k] = x_upd

        P_list.append(P_upd.copy())
        K_list.append(K.copy())
        innovation_list.append(innovation.copy())

        Q_list.append(Q_curr.copy())
        R_list.append(R_curr.copy())
        q_level_list.append(float(np.mean(np.diag(Q_curr))))
        r_level_list.append(float(np.mean(np.diag(R_curr))))

        x_prev = x_upd
        P_prev = P_upd
        Q_curr = Q_next
        R_curr = R_next

    return {
        "X_pred": X_pred,
        "X_upd": X_upd,
        "P_list": P_list,
        "K_list": K_list,
        "innovation_list": innovation_list,
        "Q_list": Q_list,
        "R_list": R_list,
        "q_level_list": q_level_list,
        "r_level_list": r_level_list,
        "x_init": x_init,
        "P_init": P_init
    }


def plot_adaptive_noise_levels(q_level_list, r_level_list, title="Adaptive Noise Levels Over Time", save_path=None):
    t = np.arange(len(q_level_list))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t, q_level_list, marker="o", label="mean diag(Q_k)")
    ax.plot(t, r_level_list, marker="s", label="mean diag(R_k)")
    ax.set_title(title)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Noise level")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_qr_ratio(q_level_list, r_level_list, title="Q/R Ratio Over Time", save_path=None):
    q = np.asarray(q_level_list, dtype=float)
    r = np.asarray(r_level_list, dtype=float)
    ratio = q / (r + 1e-12)

    t = np.arange(len(ratio))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t, ratio, marker="o")
    ax.set_title(title)
    ax.set_xlabel("Time step")
    ax.set_ylabel("mean diag(Q_k) / mean diag(R_k)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax