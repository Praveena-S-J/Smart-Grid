import matplotlib.pyplot as plt
from environment import GRID_SIZE, START, GOAL, OBSTACLES


def plot_path(path):

    fig, ax = plt.subplots()

    ax.set_xlim(-0.5, GRID_SIZE - 0.5)
    ax.set_ylim(-0.5, GRID_SIZE - 0.5)

    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))

    ax.grid(True)

    # Obstacles
    for obstacle in OBSTACLES:
        ax.scatter(
            obstacle[1],
            GRID_SIZE - 1 - obstacle[0],
            s=500,
            marker='s'
        )

    # Start
    ax.text(
        START[1],
        GRID_SIZE - 1 - START[0],
        "S",
        fontsize=15
    )

    # Goal
    ax.text(
        GOAL[1],
        GRID_SIZE - 1 - GOAL[0],
        "G",
        fontsize=15
    )

    # Path
    x = [p[1] for p in path]
    y = [GRID_SIZE - 1 - p[0] for p in path]

    ax.plot(x, y, marker='o')

    plt.title("Optimal Path")
    plt.show()