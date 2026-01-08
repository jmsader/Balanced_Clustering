import os
import argparse
import csv
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment


def get_data(path, plot_dim):
    """
    Load and preprocess data from a CSV file.

    Args:
        path: Path to the CSV file
        plot_dim: Number of dimensions to use for plotting

    Returns:
        names: Array of data point names (first column)
        plot_tups: Numerical data for plotting (first plot_dim columns)
        X: Normalized feature matrix for clustering
        labs: Column labels for the plot dimensions
    """
    # Read CSV file into numpy array
    file_arr = None
    with open(path, "r") as f:
        file_arr = np.array(list(csv.reader(f)))
    f.close()

    # Separate header row from data
    file_arr_headless = file_arr[1:]
    labs = file_arr[0, 1 : 1 + plot_dim]

    # Determine actual number of dimensions available for plotting
    num_columns = file_arr_headless.shape[1]
    plot_dims = min(3, num_columns)

    # Extract names and numerical data
    names = file_arr_headless[:, 0]
    numerical = file_arr_headless[:, 1:].astype(float)

    # Normalize features to [0, 1] range for clustering
    X = MinMaxScaler().fit_transform(numerical)

    # Extract data for visualization
    plot_tups = numerical[:, 0:plot_dims]

    return names, plot_tups, X, labs


def plot_results(names, plot_tups, cluster_ass, plot_title, labs, save_plot):
    """
    Visualize clustering results in 1D, 2D, or 3D.

    Args:
        names: Array of data point names to label on the plot
        plot_tups: Coordinates for plotting each data point
        cluster_ass: Cluster assignment for each data point
        plot_title: Title to display on the plot
        labs: Axis labels for the plot
        save_plot: Boolean flag to save the plot to disk
    """
    fig = plt.figure()

    # Configure text label appearance
    LAB_FONT_SIZE = 5
    LAB_VERT_POS = "bottom"
    LAB_HOR_POS = "center"

    # Determine dimensionality and create appropriate plot
    dims = plot_tups.shape[1]
    if dims == 1:
        # Create 1D scatter plot along x-axis
        ax = fig.add_subplot(111)
        ax.scatter(plot_tups[:, 0], [0] * len(plot_tups), c=cluster_ass)
        for i, name in enumerate(names):
            ax.text(plot_tups[i, 0], 0.1, name, fontsize=6, ha="center", va="bottom")
        ax.set_xlim(np.min(plot_tups[:, 0]) - 1, np.max(plot_tups[:, 0]) + 1)
        ax.set_ylim(-1, 1)
        ax.set_xlabel(labs[0])
    elif dims == 2:
        # Create 2D scatter plot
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
        # Create 3D scatter plot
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

    # Set window and plot titles
    plt.get_current_fig_manager().set_window_title("Balanced Clustering")
    ax.set_title(plot_title)

    # Save plot to file if requested
    if save_plot:
        os.makedirs("outputs", exist_ok=True)
        plt.savefig(f"outputs/{plot_title.replace(' ', '_')}", dpi=250)

    plt.show()


def main():
    """
    Main function to perform balanced K-means clustering with automatic elbow detection.

    The algorithm:
    1. Loads and normalizes data from CSV
    2. Tests different cluster sizes (from 2 to max_clusters+1 points per cluster)
    3. For each size, performs balanced clustering using linear sum assignment
    4. Uses elbow method to determine optimal number of clusters
    5. Visualizes the results
    """
    # Parse command line arguments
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

    # Convert save_plot string argument to boolean
    args.save_plot = True if args.save_plot.lower() == "t" else False

    # Load and preprocess data
    names, plot_tups, X, labs = get_data(args.input_path, args.plot_dim)

    # Store clustering scores and results for each cluster size
    scores = []
    point_plot_info = []

    # Try different cluster sizes (k points per cluster)
    for k in range(2, args.max_clusters + 2):
        # Calculate number of clusters needed for k points per cluster
        n_clusters = int(np.ceil(len(X) / k))

        # Perform initial K-means clustering
        kmeans = KMeans(n_clusters)
        kmeans.fit(X)
        centers = kmeans.cluster_centers_

        # Replicate centers k times to enable balanced assignment
        centers = (
            centers.reshape(-1, 1, X.shape[-1]).repeat(k, 1).reshape(-1, X.shape[-1])
        )

        # Compute distance matrix between all points and all center copies
        distance_matrix = cdist(X, centers)

        # Use Hungarian algorithm to find optimal balanced assignment
        clusters = linear_sum_assignment(distance_matrix)[1] // k

        # Calculate total assignment cost for this clustering
        score = distance_matrix[:, clusters].sum()
        scores.append(score)
        point_plot_info.append((names, plot_tups, clusters))

    # Detect elbow point to find optimal number of clusters
    if len(scores) <= 2:
        # Not enough data points for elbow detection, use minimum score
        elbow_idx = np.argmin(scores)
    else:
        # Calculate score ratios to find elbow
        scores = [scores[i] / scores[i + 1] for i in range(len(scores) - 1)]
        scores = [scores[i] / scores[i - 1] for i in range(1, len(scores))]
        elbow_idx = np.argmin(scores) + 1

    # Visualize the optimal clustering result
    plot_results(*point_plot_info[elbow_idx], args.plot_title, labs, args.save_plot)


if __name__ == "__main__":
    main()
