import matplotlib.pyplot as plt
from DataSet import generate_dataset_nonlinear
from Visualization import plot_feature_map, ensure_dir
from LabelVisualization import plot_labels

output_dir = "results/all_visualizations"
ensure_dir(output_dir)

df = generate_dataset_nonlinear(n_samples=100, grid_size=5)
sample_id = 0
df_sample = df[df["sample_id"] == sample_id].copy()

feature_settings = {
    "LAT": "viridis",
    "A": "plasma",
    "FI": "inferno",
    "DF": "cividis",
    "Disp": "magma",
    "interaction": "coolwarm",
    "score": "coolwarm"
}

for feature, cmap in feature_settings.items():
    plot_feature_map(
        df_sample,
        feature,
        save_path=f"{output_dir}/{feature}.png",
        cmap=cmap,
        show_now=False,
        close_after=False
    )

plot_labels(
    df_sample,
    save_path=f"{output_dir}/labels.png",
    show_now=False,
    close_after=False
)

# همه با هم
plt.show()