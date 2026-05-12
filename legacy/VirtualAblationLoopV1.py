import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from LesionOperatorV2 import (
    evaluate_single_lesion_v2,
    transform_prior_after_lesion,
    hidden_disorder_metric,
    simulate_post_lesion_hidden_trajectory
)

from AdaptiveKalmanModelV2 import run_adaptive_kalman_filter_over_sequence_v2
from StateSpaceModel import simulate_observation_sequence


# =========================================================
# Single candidate trial
# =========================================================
def run_single_candidate_trial_v1(
    lesion_idx,
    x_true_pre_final,
    x_est_pre_final,
    P_pre_final,
    A_before,
    Q_before,
    R_before,
    C,
    n_steps_post=8,
    post_boost_schedule=None,
    seed_dyn=123,
    seed_obs=456,
    return_detailed=False
):
    """
    Run one full post-lesion experiment for one candidate region.
    """
    if post_boost_schedule is None:
        post_boost_schedule = np.array([5.0, 3.0, 2.0, 1.5, 1.2, 1.1, 1.0, 1.0], dtype=float)

    # 1) lesion system
    lesion_result = evaluate_single_lesion_v2(
        x_before=x_true_pre_final,
        A_before=A_before,
        Q_before=Q_before,
        lesion_idx=lesion_idx,
        lambda_lesion=0.0,
        gamma_lesion=0.0,
        rho=0.90,
        eta=0.10,
        scar_leak=0.0,
        theta_min=0.05,
        gamma_min=0.5,
        disorder_mode="mean"
    )

    x_true_post0 = lesion_result["x_after0"]
    A_after = lesion_result["A_after"]
    F_after = lesion_result["F_after"]
    Q_after = lesion_result["Q_after"]
    viability = lesion_result["viability"]

    # 2) simulate true post-lesion trajectory
    X_true_post = simulate_post_lesion_hidden_trajectory(
        F_after=F_after,
        x0_post=x_true_post0,
        Q_after=Q_after,
        lesion_idx=lesion_idx,
        n_steps=n_steps_post,
        seed=seed_dyn,
        clamp_value=0.0,
        clip_state=True
    )

    # 3) simulate observations
    Y_post = simulate_observation_sequence(
        C=C,
        X_true=X_true_post,
        R=R_before,
        seed=seed_obs
    )

    # 4) transform estimator prior
    x_init_post, P_init_post, L = transform_prior_after_lesion(
        x_est_before=x_est_pre_final,
        P_before=P_pre_final,
        lesion_idx=lesion_idx,
        lambda_lesion=0.0,
        clamp_value=0.0,
        lesion_var=1e-5
    )

    # 5) adaptive Kalman after lesion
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
        clamp_indices=[lesion_idx],
        clamp_values=[0.0],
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

    y_post_initial = Y_post[0]
    y_post_final = Y_post[-1]

    # 6) metrics
    pre_true_burden = hidden_disorder_metric(x_true_pre_final)
    pre_est_burden = hidden_disorder_metric(x_est_pre_final)

    post_true_initial_burden = hidden_disorder_metric(x_true_post0)
    post_true_final_burden = hidden_disorder_metric(x_true_post_final)
    post_est_final_burden = hidden_disorder_metric(x_est_post_final)

    delta_immediate_true = pre_true_burden - post_true_initial_burden
    delta_final_true = pre_true_burden - post_true_final_burden
    delta_final_est = pre_est_burden - post_est_final_burden

    result = {
        "lesion_idx": lesion_idx,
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
        "lesion_node_true_final": float(x_true_post_final[lesion_idx]),
        "lesion_node_est_final": float(x_est_post_final[lesion_idx]),
        "innovation_mean_norm": float(np.mean([np.linalg.norm(v) for v in innovation_list_post])),
        "innovation_final_norm": float(np.linalg.norm(innovation_list_post[-1])),
        "q_final_mean": float(q_post[-1]),
        "r_final_mean": float(r_post[-1])
    }

    if return_detailed:
        result["detailed"] = {
            "x_true_post0": x_true_post0,
            "A_after": A_after,
            "F_after": F_after,
            "Q_after": Q_after,
            "X_true_post": X_true_post,
            "X_upd_post": X_upd_post,
            "P_list_post": P_list_post,
            "innovation_list_post": innovation_list_post,
            "q_post": q_post,
            "r_post": r_post,
            "y_post_initial": y_post_initial,
            "y_post_final": y_post_final,
            "P_post_final": P_post_final
        }

    return result


# =========================================================
# Evaluate all candidates with repeated trials
# =========================================================
def evaluate_all_candidates_v1(
    x_true_pre_final,
    x_est_pre_final,
    P_pre_final,
    A_before,
    Q_before,
    R_before,
    C,
    n_regions,
    n_repeats=10,
    n_steps_post=8,
    base_seed=1000
):
    """
    Evaluate all candidate lesion regions.
    Each candidate is repeated n_repeats times.
    """
    all_trials = []
    summary_rows = []

    post_boost_schedule = np.array([5.0, 3.0, 2.0, 1.5, 1.2, 1.1, 1.0, 1.0], dtype=float)

    for lesion_idx in range(n_regions):
        candidate_trials = []

        for rep in range(n_repeats):
            seed_dyn = base_seed + lesion_idx * 100 + rep * 2
            seed_obs = base_seed + lesion_idx * 100 + rep * 2 + 1

            result = run_single_candidate_trial_v1(
                lesion_idx=lesion_idx,
                x_true_pre_final=x_true_pre_final,
                x_est_pre_final=x_est_pre_final,
                P_pre_final=P_pre_final,
                A_before=A_before,
                Q_before=Q_before,
                R_before=R_before,
                C=C,
                n_steps_post=n_steps_post,
                post_boost_schedule=post_boost_schedule,
                seed_dyn=seed_dyn,
                seed_obs=seed_obs,
                return_detailed=False
            )

            result["repeat_id"] = rep
            candidate_trials.append(result)
            all_trials.append(result)

        df_candidate = pd.DataFrame(candidate_trials)

        is_viable = bool(df_candidate["is_viable"].iloc[0])

        mean_delta_final_est = df_candidate["delta_final_est"].mean()
        std_delta_final_est = df_candidate["delta_final_est"].std(ddof=1)

        mean_delta_final_true = df_candidate["delta_final_true"].mean()
        std_delta_final_true = df_candidate["delta_final_true"].std(ddof=1)

        mean_delta_immediate_true = df_candidate["delta_immediate_true"].mean()
        std_delta_immediate_true = df_candidate["delta_immediate_true"].std(ddof=1)

        mean_post_est_final = df_candidate["post_est_final_burden"].mean()
        std_post_est_final = df_candidate["post_est_final_burden"].std(ddof=1)

        mean_post_true_final = df_candidate["post_true_final_burden"].mean()
        std_post_true_final = df_candidate["post_true_final_burden"].std(ddof=1)

        mean_lesion_node_true_final = df_candidate["lesion_node_true_final"].mean()
        mean_lesion_node_est_final = df_candidate["lesion_node_est_final"].mean()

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
            "mean_post_true_final_burden": mean_post_true_final,
            "std_post_true_final_burden": std_post_true_final,
            "mean_post_est_final_burden": mean_post_est_final,
            "std_post_est_final_burden": std_post_est_final,
            "mean_lesion_node_true_final": mean_lesion_node_true_final,
            "mean_lesion_node_est_final": mean_lesion_node_est_final,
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
# Random baseline
# =========================================================
def sample_random_baseline_v1(df_summary, n_samples=1000, seed=123):
    """
    Random control baseline:
    randomly choose one viable region many times
    """
    rng = np.random.default_rng(seed)

    valid_scores = df_summary[df_summary["is_viable"]]["mean_delta_final_est"].values
    if len(valid_scores) == 0:
        return np.array([])

    samples = rng.choice(valid_scores, size=n_samples, replace=True)
    return samples


# =========================================================
# Helper plotting
# =========================================================
def plot_region_score_heatmap(region_coords, score_values, title, save_path=None, cmap="viridis"):
    grid_size = int(np.sqrt(len(region_coords)))
    Z = np.full((grid_size, grid_size), np.nan)

    for idx, x, y in region_coords:
        val = score_values[idx]
        if val <= -1e8:
            Z[int(y), int(x)] = np.nan
        else:
            Z[int(y), int(x)] = val

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(Z, annot=True, fmt=".3f", cmap=cmap, cbar=True, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Region x")
    ax.set_ylabel("Region y")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_region_viability_heatmap(region_coords, viable_values, title, save_path=None, cmap="mako"):
    grid_size = int(np.sqrt(len(region_coords)))
    Z = np.zeros((grid_size, grid_size))

    for idx, x, y in region_coords:
        Z[int(y), int(x)] = viable_values[idx]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(Z, annot=True, fmt=".0f", cmap=cmap, cbar=True, vmin=0, vmax=1, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Region x")
    ax.set_ylabel("Region y")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_sorted_candidate_scores(df_summary, save_path=None):
    df_plot = df_summary.copy().sort_values(by="mean_delta_final_est", ascending=False)

    labels = [str(int(i)) for i in df_plot["lesion_idx"].values]
    means = df_plot["mean_delta_final_est"].values
    stds = df_plot["std_delta_final_est"].fillna(0.0).values

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(labels)), means, yerr=stds, capsize=4)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_title("Candidate Ranking by Final Estimated Disorder Reduction")
    ax.set_xlabel("Lesion region index (sorted)")
    ax.set_ylabel("Mean delta_final_est ± std")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_random_baseline_hist(random_scores, best_score, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 5))

    if len(random_scores) > 0:
        ax.hist(random_scores, bins=25, alpha=0.75)
        ax.axvline(best_score, linestyle="--", linewidth=2, label=f"Best targeted = {best_score:.3f}")
        ax.set_title("Random Baseline vs Best Targeted Candidate")
        ax.set_xlabel("Random candidate score")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.3)
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No viable random baseline", ha="center", va="center")
        ax.set_axis_off()

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax