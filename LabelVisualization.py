import os
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from DataSet import generate_dataset_nonlinear


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_labels(df_sample, save_path=None, show_now=False, close_after=False):
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = df_sample["label"].map({0: "skyblue", 1: "red"})

    ax.scatter(
        df_sample["x"],
        df_sample["y"],
        c=colors,
        s=250,
        edgecolors="black"
    )

    for _, row in df_sample.iterrows():
        ax.text(
            row["x"], row["y"], str(int(row["electrode_id"])),
            ha="center", va="center", fontsize=9, color="black"
        )

    source1_x = df_sample["source1_x"].iloc[0]
    source1_y = df_sample["source1_y"].iloc[0]
    source2_x = df_sample["source2_x"].iloc[0]
    source2_y = df_sample["source2_y"].iloc[0]

    ax.scatter(source1_x, source1_y, c="red", s=300, marker="X", edgecolors="black", label="Source 1")
    ax.scatter(source2_x, source2_y, c="blue", s=300, marker="X", edgecolors="black", label="Source 2")

    slow_x = df_sample["slow_x"].iloc[0]
    slow_y = df_sample["slow_y"].iloc[0]
    slow_r = df_sample["slow_r"].iloc[0]
    slow_circle = Circle((slow_x, slow_y), slow_r, fill=False, color="green", linewidth=2, label="Slow Region")
    ax.add_patch(slow_circle)

    scar_x = df_sample["scar_x"].iloc[0]
    scar_y = df_sample["scar_y"].iloc[0]
    scar_r = df_sample["scar_r"].iloc[0]
    scar_circle = Circle((scar_x, scar_y), scar_r, fill=False, color="purple", linewidth=2, label="Scar Region")
    ax.add_patch(scar_circle)

    ax.set_title("Important vs Non-important Electrodes")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if show_now:
        plt.show()

    if close_after:
        plt.close(fig)

    return fig, ax


if __name__ == "__main__":
    output_dir = "results/labels"
    ensure_dir(output_dir)

    df = generate_dataset_nonlinear(n_samples=100, grid_size=5)
    sample_id = 0
    df_sample = df[df["sample_id"] == sample_id].copy()

    plot_labels(
        df_sample,
        save_path=f"{output_dir}/labels.png",
        show_now=False,
        close_after=False
    )

    plt.show()