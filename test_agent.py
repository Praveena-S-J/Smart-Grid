import numpy as np
from agent import ACTIONS, get_next_state
from environment import START, GOAL

q_table = np.load("models/qtable.npy")

state = START
path = [state]
visited = set()

while state != GOAL:

    if state in visited:
        print("Loop detected!")
        break

    visited.add(state)

    action_index = np.argmax(q_table[state[0], state[1]])
    action = ACTIONS[action_index]

    state = get_next_state(state, action)
    path.append(state)

print("Optimal Path:")
for step in path:
    print(step)