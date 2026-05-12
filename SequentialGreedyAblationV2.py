import numpy as np
import pandas as pd

from StateSpaceModel import (
    build_state_transition_matrix,
    simulate_observation_sequence
)

from LesionOperatorV2 import (
    hidden_disorder_metric,
    check_viability
)

from AdaptiveKalmanModelV2 import (
    run_adaptive_kalman_filter_over_sequence_v2
)


# =========================================================
# Multi-lesion helper functions
# =========================================================
def clamp_state_multi(x, lesion_set, clamp_value=0.0):
    x = x.copy()
    for idx in lesion_set:
        x[idx] = clamp_value
    return x


def clamp_covariance_multi(P, lesion_set, lesion_var=1e-5):
    P = P.copy()
    for idx in lesion_set:
        P[idx, :] = 0.0
        P[:, idx] = 0.0
        P[idx, idx] = lesion_var
    return P


def apply_new_lesion_to_coupling(A_before, new_lesion_idx):
    """
    Add one new lesion to the existing coupling matrix.
    Previously lesioned nodes are assumed already embedded in A_before.
    """
    A_after = A_before.copy()

    A_after[new_lesion_idx, :] = 0.0
    A_after[:, new_lesion_idx] = 0.0

    # row-normalize remaining nonzero rows
    row_sums = np.sum(A_after, axis=1, keepdims=True)
    safe_row_sums = np.where(row_sums > 1e-12, row_sums, 1.0)
    A_after = np.where(row_sums > 1e-12, A_after / safe_row_sums, A_after)

    return A_after


def build_post_lesion_transition_matrix_multi(
    A_after,
    lesion_set,
    rho=0.90,
    eta=0.10,
    scar_leak=0.0
):
    """
    Build F_after and force ALL lesioned nodes to remain scar-like.
    """
    F_after = build_state_transition_matrix(A_after, rho=rho, eta=eta)

    for idx in lesion_set:
        F_after[idx, :] = 0.0
        F_after[:, idx] = 0.0
        F_after[idx, idx] = scar_leak

    return F_after


def inflate_process_noise_multi(
    Q_before,
    current_A_before,
    new_lesion_idx,
    lesion_set,
    neighbor_inflation=4.0,
    lesion_q_scale=0.10
):
    """
    Keep lesion nodes quiet, but let neighbors adapt more.
    """
    Q_after = Q_before.copy()

    # keep all lesioned nodes low-noise
    for idx in lesion_set:
        Q_after[idx, idx] *= lesion_q_scale

    # inflate neighbors of the NEW lesion only
    coupled = np.where(
        (current_A_before[new_lesion_idx] > 1e-6) |
        (current_A_before[:, new_lesion_idx] > 1e-6)
    )[0]

    for idx in coupled:
        if idx not in lesion_set:
            Q_after[idx, idx] *= neighbor_inflation

    Q_after = 0.5 * (Q_after + Q_after.T)
    return Q_after


def transform_prior_after_multi_lesion(
    x_est_before,
    P_before,
    lesion_set,
    clamp_value=0.0,
    lesion_var=1e-5
):
    x_post_prior = clamp_state_multi(x_est_before, lesion_set, clamp_value=clamp_value)
    x_post_prior = np.clip(x_post_prior, 0.0, 1.0)

    P_post_prior = clamp_covariance_multi(P_before, lesion_set, lesion_var=lesion_var)

    return x_post_prior, P_post_prior


def simulate_post_lesion_hidden_trajectory_multi(
    F_after,
    x0_post,
    Q_after,
    lesion_set,
    n_steps=8,
    seed=123,
    clamp_value=0.0,
    clip_state=True
):
    rng = np.random.default_rng(seed)
    n_regions = len(x0_post)

    X = np.zeros((n_steps, n_regions), dtype=float)
    X[0] = clamp_state_multi(x0_post, lesion_set, clamp_value=clamp_value)

    for k in range(1, n_steps):
        w_k = rng.multivariate_normal(mean=np.zeros(n_regions), cov=Q_after)
        X[k] = F_after @ X[k - 1] + w_k

        if clip_state:
            X[k] = np.clip(X[k], 0.0, 1.0)

        X[k] = clamp_state_multi(X[k], lesion_set, clamp_value=clamp_value)

    return X


# =========================================================
# One sequential candidate trial
# =========================================================
def run_single_candidate_trial_seq_v2(
    new_lesion_idx,
    active_lesions,
    x_true_pre,
    x_est_pre,
    P_pre,
    A_before,
    Q_before,
    R_before,
    C,
    n_steps_post=8,
    post_boost_schedule=None,
    seed_dyn=123,
    seed_obs=456,
    rho=0.90,
    eta=0.10,
    return_detailed=False
):
    if post_boost_schedule is None:
        post_boost_schedule = np.array(
            [5.0, 3.0, 2.0, 1.5, 1.2, 1.1, 1.0, 1.0],
            dtype=float
        )

    lesion_set = sorted(set(active_lesions) | {new_lesion_idx})

    # 1) state immediately after adding the new lesion
    x_true_post0 = clamp_state_multi(x_true_pre, lesion_set, clamp_value=0.0)

    # 2) update coupling
    A_after = apply_new_lesion_to_coupling(A_before, new_lesion_idx)

    # 3) build transition matrix with ALL lesioned nodes clamped
    F_after = build_post_lesion_transition_matrix_multi(
        A_after=A_after,
        lesion_set=lesion_set,
        rho=rho,
        eta=eta,
        scar_leak=0.0
    )

    # 4) update process noise
    Q_after = inflate_process_noise_multi(
        Q_before=Q_before,
        current_A_before=A_before,
        new_lesion_idx=new_lesion_idx,
        lesion_set=lesion_set,
        neighbor_inflation=4.0,
        lesion_q_scale=0.10
    )

    # 5) viability check
    viability = check_viability(
        x_after=x_true_post0,
        A_after=A_after,
        theta_min=0.05,
        gamma_min=0.5
    )

    # 6) simulate post-lesion true trajectory
    X_true_post = simulate_post_lesion_hidden_trajectory_multi(
        F_after=F_after,
        x0_post=x_true_post0,
        Q_after=Q_after,
        lesion_set=lesion_set,
        n_steps=n_steps_post,
        seed=seed_dyn,
        clamp_value=0.0,
        clip_state=True
    )

    # 7) simulate observations
    Y_post = simulate_observation_sequence(
        C=C,
        X_true=X_true_post,
        R=R_before,
        seed=seed_obs
    )

    # 8) transform estimator prior
    x_init_post, P_init_post = transform_prior_after_multi_lesion(
        x_est_before=x_est_pre,
        P_before=P_pre,
        lesion_set=lesion_set,
        clamp_value=0.0,
        lesion_var=1e-5
    )

    # 9) adaptive filtering with ALL lesioned nodes clamped
    akf_post = run_adaptive_kalman_filter_over_sequence_v2(
        F=F_after,
        C=C,
        Q_init=Q_after,
        R_init=R_before,
        Y=Y_post,
        x_init=x_init_post,
        P_init=P_init_post,
        project_state=True,
        alpha_q=0.12,
        alpha_r=0.10,
        q_min=1e-5,
        q_max=2e-2,
        r_min=1e-5,
        r_max=6e-2,
        lesion_boost_schedule=post_boost_schedule,
        clamp_indices=lesion_set,
        clamp_values=[0.0] * len(lesion_set),
        clamp_variance=1e-5
    )

    X_upd_post = akf_post["X_upd"]
    P_list_post = akf_post["P_list"]
    innovation_list_post = akf_post["innovation_list"]
    q_post = akf_post["q_level_list"]
    r_post = akf_post["r_level_list"]

    x_true_post_final = X_true_post[-1]
    x_est_post_final = X_upd_post[-1]
    P_post_final = P_list_post[-1]

    pre_true_burden = hidden_disorder_metric(x_true_pre)
    pre_est_burden = hidden_disorder_metric(x_est_pre)

    post_true_initial_burden = hidden_disorder_metric(x_true_post0)
    post_true_final_burden = hidden_disorder_metric(x_true_post_final)
    post_est_final_burden = hidden_disorder_metric(x_est_post_final)

    delta_immediate_true = pre_true_burden - post_true_initial_burden
    delta_final_true = pre_true_burden - post_true_final_burden
    delta_final_est = pre_est_burden - post_est_final_burden

    result = {
        "new_lesion_idx": new_lesion_idx,
        "active_lesions_before": list(active_lesions),
        "lesion_set_after": list(lesion_set),
        "is_viable": bool(viability["is_viable"]),
        "mean_activity": float(viability["mean_activity"]),
        "largest_component_ratio": float(viability["largest_component_ratio"]),
        "pre_true_burden": float(pre_true_burden),
        "pre_est_burden": float(pre_est_burden),
        "post_true_initial_burden": float(post_true_initial_burden),
        "post_true_final_burden": float(post_true_final_burden),
        "post_est_final_burden": float(post_est_final_burden),
        "delta_immediate_true": float(delta_immediate_true),
        "delta_final_true": float(delta_final_true),
        "delta_final_est": float(delta_final_est),
        "innovation_mean_norm": float(np.mean([np.linalg.norm(v) for v in innovation_list_post])),
        "innovation_final_norm": float(np.linalg.norm(innovation_list_post[-1])),
        "q_final_mean": float(q_post[-1]),
        "r_final_mean": float(r_post[-1])
    }

    for idx in lesion_set:
        result[f"lesion_node_true_final_{idx}"] = float(x_true_post_final[idx])
        result[f"lesion_node_est_final_{idx}"] = float(x_est_post_final[idx])

    if return_detailed:
        result["detailed"] = {
            "x_true_pre": x_true_pre.copy(),
            "x_est_pre": x_est_pre.copy(),
            "x_true_post0": x_true_post0.copy(),
            "x_true_post_final": x_true_post_final.copy(),
            "x_est_post_final": x_est_post_final.copy(),
            "A_after": A_after.copy(),
            "F_after": F_after.copy(),
            "Q_after": Q_after.copy(),
            "X_true_post": X_true_post.copy(),
            "X_upd_post": X_upd_post.copy(),
            "P_list_post": [p.copy() for p in P_list_post],
            "innovation_list_post": [v.copy() for v in innovation_list_post],
            "q_post": list(q_post),
            "r_post": list(r_post),
            "y_post_initial": Y_post[0].copy(),
            "y_post_final": Y_post[-1].copy(),
            "P_post_final": P_post_final.copy()
        }

    return result


# =========================================================
# Evaluate all remaining candidates for one step
# =========================================================
def evaluate_remaining_candidates_seq_v2(
    active_lesions,
    x_true_pre,
    x_est_pre,
    P_pre,
    A_before,
    Q_before,
    R_before,
    C,
    n_regions,
    n_repeats=10,
    n_steps_post=8,
    base_seed=1000
):
    remaining_candidates = [i for i in range(n_regions) if i not in active_lesions]

    all_trials = []
    summary_rows = []

    for lesion_idx in remaining_candidates:
        candidate_trials = []

        for rep in range(n_repeats):
            seed_dyn = base_seed + lesion_idx * 100 + rep * 2
            seed_obs = base_seed + lesion_idx * 100 + rep * 2 + 1

            res = run_single_candidate_trial_seq_v2(
                new_lesion_idx=lesion_idx,
                active_lesions=active_lesions,
                x_true_pre=x_true_pre,
                x_est_pre=x_est_pre,
                P_pre=P_pre,
                A_before=A_before,
                Q_before=Q_before,
                R_before=R_before,
                C=C,
                n_steps_post=n_steps_post,
                seed_dyn=seed_dyn,
                seed_obs=seed_obs,
                return_detailed=False
            )

            res["repeat_id"] = rep
            candidate_trials.append(res)
            all_trials.append(res)

        df_candidate = pd.DataFrame(candidate_trials)

        is_viable = bool(df_candidate["is_viable"].iloc[0])

        mean_delta_final_est = df_candidate["delta_final_est"].mean()
        std_delta_final_est = df_candidate["delta_final_est"].std(ddof=1)

        mean_delta_final_true = df_candidate["delta_final_true"].mean()
        std_delta_final_true = df_candidate["delta_final_true"].std(ddof=1)

        mean_delta_immediate_true = df_candidate["delta_immediate_true"].mean()
        std_delta_immediate_true = df_candidate["delta_immediate_true"].std(ddof=1)

        ranking_score = mean_delta_final_est if is_viable else -1e9

        summary_rows.append({
            "lesion_idx": lesion_idx,
            "is_viable": is_viable,
            "ranking_score": ranking_score,
            "mean_delta_immediate_true": mean_delta_immediate_true,
            "std_delta_immediate_true": std_delta_immediate_true,
            "mean_delta_final_true": mean_delta_final_true,
            "std_delta_final_true": std_delta_final_true,
            "mean_delta_final_est": mean_delta_final_est,
            "std_delta_final_est": std_delta_final_est,
            "mean_post_true_final_burden": df_candidate["post_true_final_burden"].mean(),
            "std_post_true_final_burden": df_candidate["post_true_final_burden"].std(ddof=1),
            "mean_post_est_final_burden": df_candidate["post_est_final_burden"].mean(),
            "std_post_est_final_burden": df_candidate["post_est_final_burden"].std(ddof=1),
            "mean_activity": float(df_candidate["mean_activity"].iloc[0]),
            "largest_component_ratio": float(df_candidate["largest_component_ratio"].iloc[0]),
            "mean_innovation_norm": df_candidate["innovation_mean_norm"].mean(),
            "mean_q_final": df_candidate["q_final_mean"].mean(),
            "mean_r_final": df_candidate["r_final_mean"].mean()
        })

    df_trials = pd.DataFrame(all_trials)
    df_summary = pd.DataFrame(summary_rows).sort_values(
        by="ranking_score",
        ascending=False
    ).reset_index(drop=True)

    return df_trials, df_summary


# =========================================================
# Random baseline for one step
# =========================================================
def sample_random_baseline_seq_v2(df_summary, n_samples=1000, seed=123):
    rng = np.random.default_rng(seed)

    valid_scores = df_summary[df_summary["is_viable"]]["mean_delta_final_est"].values
    if len(valid_scores) == 0:
        return np.array([])

    return rng.choice(valid_scores, size=n_samples, replace=True)


# =========================================================
# Full sequential greedy loop
# =========================================================
def run_sequential_greedy_ablation_v2(
    x_true_pre0,
    x_est_pre0,
    P_pre0,
    A_pre0,
    Q_pre0,
    R_pre0,
    C,
    n_regions,
    max_lesions=3,
    n_repeats=10,
    n_steps_post=8,
    eps_stop=0.005,
    burden_target=None,
    base_seed=1000
):
    current_x_true = x_true_pre0.copy()
    current_x_est = x_est_pre0.copy()
    current_P = P_pre0.copy()
    current_A = A_pre0.copy()
    current_Q = Q_pre0.copy()
    current_R = R_pre0.copy()

    active_lesions = []
    step_records = []
    step_outputs = []
    stop_reason = "max_lesions_reached"

    for step_id in range(1, max_lesions + 1):
        df_trials, df_summary = evaluate_remaining_candidates_seq_v2(
            active_lesions=active_lesions,
            x_true_pre=current_x_true,
            x_est_pre=current_x_est,
            P_pre=current_P,
            A_before=current_A,
            Q_before=current_Q,
            R_before=current_R,
            C=C,
            n_regions=n_regions,
            n_repeats=n_repeats,
            n_steps_post=n_steps_post,
            base_seed=base_seed + step_id * 10000
        )

        if len(df_summary) == 0:
            stop_reason = "no_remaining_candidates"
            break

        viable_summary = df_summary[df_summary["is_viable"]].copy()
        if len(viable_summary) == 0:
            stop_reason = "no_viable_candidate"
            step_outputs.append({
                "step_id": step_id,
                "df_trials": df_trials,
                "df_summary": df_summary,
                "random_scores": np.array([])
            })
            break

        best_row = viable_summary.iloc[0]
        best_idx = int(best_row["lesion_idx"])
        best_score = float(best_row["mean_delta_final_est"])

        random_scores = sample_random_baseline_seq_v2(
            df_summary=viable_summary,
            n_samples=1000,
            seed=base_seed + step_id * 777
        )

        step_outputs.append({
            "step_id": step_id,
            "df_trials": df_trials,
            "df_summary": df_summary,
            "random_scores": random_scores
        })

        if best_score < eps_stop:
            stop_reason = "marginal_gain_too_small"
            break

        detailed = run_single_candidate_trial_seq_v2(
            new_lesion_idx=best_idx,
            active_lesions=active_lesions,
            x_true_pre=current_x_true,
            x_est_pre=current_x_est,
            P_pre=current_P,
            A_before=current_A,
            Q_before=current_Q,
            R_before=current_R,
            C=C,
            n_steps_post=n_steps_post,
            seed_dyn=base_seed + step_id * 500 + 1,
            seed_obs=base_seed + step_id * 500 + 2,
            return_detailed=True
        )

        det = detailed["detailed"]

        step_records.append({
            "step_id": step_id,
            "selected_lesion_idx": best_idx,
            "ranking_score": best_score,
            "mean_delta_final_true": float(best_row["mean_delta_final_true"]),
            "std_delta_final_true": float(best_row["std_delta_final_true"]),
            "mean_delta_final_est": float(best_row["mean_delta_final_est"]),
            "std_delta_final_est": float(best_row["std_delta_final_est"]),
            "pre_true_burden": hidden_disorder_metric(current_x_true),
            "pre_est_burden": hidden_disorder_metric(current_x_est),
            "post_true_initial_burden": hidden_disorder_metric(det["x_true_post0"]),
            "post_true_final_burden": hidden_disorder_metric(det["x_true_post_final"]),
            "post_est_final_burden": hidden_disorder_metric(det["x_est_post_final"]),
            "n_active_lesions_after": len(active_lesions) + 1
        })

        # update current system to final post-lesion adapted state
        current_x_true = det["x_true_post_final"].copy()
        current_x_est = det["x_est_post_final"].copy()
        current_P = det["P_post_final"].copy()
        current_A = det["A_after"].copy()
        current_Q = det["Q_after"].copy()
        # current_R remains unchanged in this version

        active_lesions.append(best_idx)

        if burden_target is not None:
            if hidden_disorder_metric(current_x_true) <= burden_target:
                stop_reason = "burden_target_reached"
                break

    df_history = pd.DataFrame(step_records)

    return {
        "history": df_history,
        "step_outputs": step_outputs,
        "final_active_lesions": active_lesions,
        "final_x_true": current_x_true,
        "final_x_est": current_x_est,
        "final_P": current_P,
        "final_A": current_A,
        "final_Q": current_Q,
        "final_R": current_R,
        "stop_reason": stop_reason
    }