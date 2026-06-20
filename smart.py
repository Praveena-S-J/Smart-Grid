import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import time

from environment import GRID_SIZE, OBSTACLES
from agent import ACTIONS, get_next_state

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Smart Grid RL Dashboard",
    page_icon="🚀",
    layout="wide"
)

# =========================
# LOAD MODEL
# =========================

MODEL_PATH = "models/qtable.npy"

if not os.path.exists(MODEL_PATH):
    st.error("❌ qtable.npy not found. Run qlearning.py first.")
    st.stop()

q_table = np.load(MODEL_PATH)

# =========================
# SIDEBAR
# =========================

st.sidebar.header("⚙️ Navigation Settings")

start_row = st.sidebar.selectbox(
    "Start Row",
    list(range(GRID_SIZE))
)

start_col = st.sidebar.selectbox(
    "Start Column",
    list(range(GRID_SIZE))
)

goal_row = st.sidebar.selectbox(
    "Goal Row",
    list(range(GRID_SIZE)),
    index=GRID_SIZE - 1
)

goal_col = st.sidebar.selectbox(
    "Goal Column",
    list(range(GRID_SIZE)),
    index=GRID_SIZE - 1
)

start = (start_row, start_col)
goal = (goal_row, goal_col)

# =========================
# GET PATH FUNCTION
# =========================

def get_path(start, goal):

    state = start
    path = [state]

    visited = set()

    max_steps = GRID_SIZE * GRID_SIZE * 3

    for _ in range(max_steps):

        if state == goal:
            break

        if state in visited:
            break

        visited.add(state)

        action_index = np.argmax(
            q_table[state[0], state[1]]
        )

        action = ACTIONS[action_index]

        state = get_next_state(
            state,
            action
        )

        path.append(state)

    return path

# =========================
# DRAW GRID FUNCTION
# =========================

def draw_grid(path):

    fig, ax = plt.subplots(figsize=(8, 8))

    for i in range(GRID_SIZE + 1):
        ax.plot([0, GRID_SIZE], [i, i], color="black")
        ax.plot([i, i], [0, GRID_SIZE], color="black")

    for obs in OBSTACLES:

        ax.add_patch(
            plt.Rectangle(
                (obs[1], GRID_SIZE - obs[0] - 1),
                1,
                1,
                alpha=0.3
            )
        )

        ax.text(
            obs[1] + 0.5,
            GRID_SIZE - obs[0] - 0.5,
            "X",
            fontsize=16,
            ha="center"
        )

    if len(path) > 1:

        x = [p[1] + 0.5 for p in path]
        y = [GRID_SIZE - p[0] - 0.5 for p in path]

        ax.plot(
            x,
            y,
            marker="o",
            linewidth=2
        )

    ax.set_xlim(0, GRID_SIZE)
    ax.set_ylim(0, GRID_SIZE)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")

    return fig

# =========================
# CREATE PATH
# =========================

path = get_path(start, goal)

# =========================
# TITLE
# =========================

st.title("🚀 Smart Grid World Navigation using Q-Learning")

# =========================
# TABS
# =========================

tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Grid World",
    "📊 Analytics",
    "🧠 Q-Table",
    "🚀 Advanced Insights"
])

# =========================
# TAB 1
# =========================

with tab1:

    st.subheader("Grid Visualization")

    fig = draw_grid(path)
    st.pyplot(fig)

    st.write("Optimal Path")
    st.write(path)

# =========================
# TAB 2
# =========================

with tab2:

    st.metric("Path Length", len(path))

# =========================
# TAB 3
# =========================

with tab3:

    row = st.selectbox("Row", list(range(GRID_SIZE)))
    col = st.selectbox("Column", list(range(GRID_SIZE)))

    q_values = q_table[row, col]

    st.dataframe(
        pd.DataFrame({
            "Action": ACTIONS,
            "Q-Value": q_values
        })
    )

# =========================
# TAB 4
# =========================

with tab4:

    max_q = np.max(q_table, axis=2)

    fig_heat, ax_heat = plt.subplots()

    heat = ax_heat.imshow(max_q)

    plt.colorbar(heat)

    st.pyplot(fig_heat)

st.success("✅ Dashboard Ready")