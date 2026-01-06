import os
import argparse
import csv
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from mpl_toolkits.mplot3d import Axes3D


def get_data(path, plot_dim):
    file_arr = None
    with open(path, "r") as f:
        file_arr = np.array(list(csv.reader(f)))
    f.close()
    file_arr_headless = file_arr[1:]
    labs = file_arr[0, 1 : 1 + plot_dim]

    num_columns = file_arr_headless.shape[1]
    plot_dims = min(3, num_columns)

    names = file_arr_headless[:, 0]
    numerical = file_arr_headless[:, 1:].astype(float)
    X = MinMaxScaler().fit_transform(numerical)

    plot_tups = numerical[:, 0:plot_dims]

    return names, plot_tups, X, labs


def plot_results(names, plot_tups, cluster_ass, plot_title, labs, save_plot):
    fig = plt.figure()

    LAB_FONT_SIZE = 5
    LAB_VERT_POS = "bottom"
    LAB_HOR_POS = "center"

    dims = plot_tups.shape[1]
    if dims == 1:
        ax = fig.add_subplot(111)
        ax.scatter(plot_tups[:, 0], [0] * len(plot_tups), c=cluster_ass)
        for i, name in enumerate(names):
            ax.text(plot_tups[i, 0], 0.1, name, fontsize=6, ha="center", va="bottom")
        ax.set_xlim(np.min(plot_tups[:, 0]) - 1, np.max(plot_tups[:, 0]) + 1)
        ax.set_ylim(-1, 1)
        ax.set_xlabel(labs[0])
    elif dims == 2:
        ax = fig.add_subplot(111)
        ax.scatter(plot_tups[:, 0], plot_tups[:, 1], c=cluster_ass)
        for i, name in enumerate(names):
            ax.text(
                plot_tups[i, 0],
                plot_tups[i, 1] + 0.1,
                name,
                fontsize=LAB_FONT_SIZE,
                ha=LAB_HOR_POS,
                va=LAB_VERT_POS,
            )
        ax.set_xlim(np.min(plot_tups[:, 0]) - 1, np.max(plot_tups[:, 0]) + 1)
        ax.set_ylim(np.min(plot_tups[:, 1]) - 1, np.max(plot_tups[:, 1]) + 1)
        ax.set_xlabel(labs[0])
        ax.set_ylabel(labs[1])
    elif dims == 3:
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(plot_tups[:, 0], plot_tups[:, 1], plot_tups[:, 2], c=cluster_ass)
        for i, name in enumerate(names):
            ax.text(
                plot_tups[i, 0],
                plot_tups[i, 1],
                plot_tups[i, 2] + 0.1,
                name,
                fontsize=LAB_FONT_SIZE,
                ha=LAB_HOR_POS,
                va=LAB_VERT_POS,
            )
        ax.set_xlim(np.min(plot_tups[:, 0]) - 1, np.max(plot_tups[:, 0]) + 1)
        ax.set_ylim(np.min(plot_tups[:, 1]) - 1, np.max(plot_tups[:, 1]) + 1)
        ax.set_zlim(np.min(plot_tups[:, 2]) - 1, np.max(plot_tups[:, 2]) + 1)
        ax.set_xlabel(labs[0])
        ax.set_ylabel(labs[1])
        ax.set_zlabel(labs[2])

    plt.get_current_fig_manager().set_window_title("Balanced Clustering")
    ax.set_title(plot_title)

    if save_plot:
        os.makedirs("outputs", exist_ok=True)
        plt.savefig(f"outputs/{plot_title.replace(' ', '_')}", dpi=250)

    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Balanced Clustering Script")
    parser.add_argument(
        "-i",
        "--input_path",
        required=False,
        default="input.csv",
        help="Path to the CSV file (ex. presets/FBS.csv)",
    )
    parser.add_argument(
        "-c",
        "--max_clusters",
        type=int,
        required=False,
        default=5,
        help="Maximum number of clusters allowed",
    )
    parser.add_argument(
        "-d",
        "--plot_dim",
        required=False,
        type=int,
        default=3,
        help="Plots first d columns of csv",
    )
    parser.add_argument(
        "-t",
        "--plot_title",
        required=False,
        default="",
        help="Title for the plot",
    )
    parser.add_argument(
        "-s",
        "--save_plot",
        required=False,
        default="f",
        help="True (t) or False (f) to save plot to outputs folder",
    )
    args = parser.parse_args()
    args.save_plot = True if args.save_plot.lower() == "t" else False
    names, plot_tups, X, labs = get_data(args.input_path, args.plot_dim)

    scores = []
    point_plot_info = []

    for k in range(2, args.max_clusters + 2):
        n_clusters = int(np.ceil(len(X) / k))
        kmeans = KMeans(n_clusters)
        kmeans.fit(X)
        centers = kmeans.cluster_centers_
        centers = (
            centers.reshape(-1, 1, X.shape[-1]).repeat(k, 1).reshape(-1, X.shape[-1])
        )
        distance_matrix = cdist(X, centers)
        clusters = linear_sum_assignment(distance_matrix)[1] // k
        score = distance_matrix[:, clusters].sum()
        scores.append(score)
        point_plot_info.append((names, plot_tups, clusters))

    if len(scores) <= 2:
        elbow_idx = np.argmin(scores)
    else:
        scores = [scores[i] / scores[i + 1] for i in range(len(scores) - 1)]
        scores = [scores[i] / scores[i - 1] for i in range(1, len(scores))]
        elbow_idx = np.argmin(scores) + 1

    plot_results(*point_plot_info[elbow_idx], args.plot_title, labs, args.save_plot)


if __name__ == "__main__":
    main()
