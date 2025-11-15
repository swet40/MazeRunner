# app.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from pathfinding import astar_path, grid_to_bitmask
from model import SmallCNN
from utils import make_input_tensor, path_to_target_tensor
from train_utils import ReplayBuffer, train_step
from agent import AgentBrain

st.set_page_config(layout="wide")
st.title("MazeRunner - Agent Edition")

# ---------------- SESSION STATE INIT ----------------
if "grid" not in st.session_state:
    st.session_state.grid = np.zeros((10, 10), dtype=np.uint8)

if "start" not in st.session_state:
    st.session_state.start = (0, 0)

if "goal" not in st.session_state:
    st.session_state.goal = (9, 9)

# Model, optimizer, replay, agent
if "model" not in st.session_state:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = SmallCNN().to(device)
    st.session_state.model = m
    st.session_state.opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    st.session_state.criterion = nn.BCELoss()
    st.session_state.replay = ReplayBuffer(capacity=1000)
    st.session_state.device = device
    st.session_state.agent = AgentBrain()

# ---------------- UI CONTROLS ----------------
col_left, col_mid, col_right = st.columns([1, 1, 1])

with col_left:
    st.subheader("Editor")
    # radio stores into session_state under key "mode_radio"
    mode = st.radio(
        "Mode",
        ["toggle obstacle", "set start", "set goal", "clear grid"],
        key="mode_radio",
    )

    if st.button("Reset model weights"):
        st.session_state.model = SmallCNN().to(st.session_state.device)
        st.session_state.opt = torch.optim.Adam(
            st.session_state.model.parameters(), lr=1e-3
        )
        st.session_state.replay = ReplayBuffer(capacity=1000)

with col_mid:
    st.subheader("Training")
    train_steps = st.slider("Train steps after each edit", 0, 50, 8, 1)
    batch_size = st.slider("Batch size", 1, 64, 8, 1)

with col_right:
    st.subheader("Agent")
    st.write("Agent Memory:", st.session_state.agent.memory_size())
    st.write("Last Insight:", st.session_state.agent.last_insight())

# ---------------- GRID EDITOR ----------------
st.write("Click grid to edit:")

# local copy for editing
grid = st.session_state.grid

# Column headers (0..9)
header = st.columns(11)
header[0].write("")  # top-left corner
for cc in range(10):
    header[cc + 1].write(f"**{cc}**")

# Row buttons
for rr in range(10):
    row = st.columns(11)
    row[0].write(f"**{rr}**")  # row index

    for cc in range(10):
        btn_key = f"cell_{rr}_{cc}"

        # label S/G if applicable
        label = ""
        if (rr, cc) == st.session_state.start:
            label = "S"
        elif (rr, cc) == st.session_state.goal:
            label = "G"

        clicked = row[cc + 1].button(label or " ", key=btn_key)
        if clicked:
            # Read the fresh radio value (mode)
            current_mode = st.session_state.get("mode_radio", mode)

            # store last click for debug
            st.session_state.last_click = {"r": rr, "c": cc, "mode": current_mode}

            # handle modes
            if current_mode == "toggle obstacle":
                # don't toggle start/goal positions
                if (rr, cc) not in [st.session_state.start, st.session_state.goal]:
                    grid[rr, cc] = 1 - grid[rr, cc]
                    # st.session_state.grid = grid

            elif current_mode == "set start":
                # only set start on free cell
                if grid[rr, cc] == 0 and (rr, cc) != st.session_state.goal:
                    st.session_state.start = (rr, cc)

            elif current_mode == "set goal":
                # only set goal on free cell
                if grid[rr, cc] == 0 and (rr, cc) != st.session_state.start:
                    st.session_state.goal = (rr, cc)

            elif current_mode == "clear grid":
                st.session_state.grid = np.zeros((10, 10), dtype=np.uint8)

            # force immediate rerun so path / model / agent update
            st.rerun()

# Debug info (placed after grid loop)
st.write(
    "DEBUG post-editor:",
    {
        "start": st.session_state.start,
        "goal": st.session_state.goal,
        "grid_sum": int(np.sum(st.session_state.grid)),
        "last_click": st.session_state.get("last_click", None),
        "mode_radio": st.session_state.get("mode_radio", None),
    },
)

# ---------------- PATHFINDING (A*) ----------------
st.write("DEBUG before-A*: start,goal ->", st.session_state.start, st.session_state.goal)

path = astar_path(st.session_state.grid, st.session_state.start, st.session_state.goal)

st.write("DEBUG A* result length:", len(path) - 1 if path else None)

# ---------------- ADD SAMPLE TO REPLAY BUFFER ----------------
inp = make_input_tensor(st.session_state.grid, st.session_state.start, st.session_state.goal)
target = path_to_target_tensor(path)
st.session_state.replay.add(inp.squeeze(0), target.squeeze(0))

# ---------------- MODEL TRAINING ----------------
if train_steps > 0 and len(st.session_state.replay) > 0:
    losses = []
    for _ in range(train_steps):
        xs, ys = st.session_state.replay.sample(batch_size)
        xs = xs.float()
        ys = ys.float().unsqueeze(1) if ys.dim() == 3 else ys.float()
        try:
            loss = train_step(
                st.session_state.model,
                st.session_state.opt,
                st.session_state.criterion,
                xs,
                ys,
                st.session_state.device,
            )
            losses.append(loss)
        except Exception as e:
            st.write("Training Error:", e)

    if losses:
        st.write(f"Avg Training Loss: {sum(losses)/len(losses):.4f}")

# ---------------- MODEL INFERENCE ----------------
st.session_state.model.eval()
with torch.no_grad():
    inp = make_input_tensor(st.session_state.grid, st.session_state.start, st.session_state.goal)
    inp = inp.to(st.session_state.device)
    pred = st.session_state.model(inp)
    heatmap = pred.squeeze().cpu().numpy()

# ---------------- AGENT BRAIN ----------------
bitmask = grid_to_bitmask(st.session_state.grid)
agent_insight = st.session_state.agent.observe_and_insight(
    grid=st.session_state.grid,
    start=st.session_state.start,
    goal=st.session_state.goal,
    path=path,
)

# ---------------- VISUALIZATIONS ----------------
fig_left, axl = plt.subplots(figsize=(4, 4))
axl.imshow(st.session_state.grid, cmap="gray_r", vmin=0, vmax=1)

if path:
    pr = [p[0] for p in path]
    pc = [p[1] for p in path]
    axl.plot(pc, pr, marker="o", color="cyan")

axl.scatter([st.session_state.start[1]], [st.session_state.start[0]], marker="s", color="green", s=80)
axl.scatter([st.session_state.goal[1]], [st.session_state.goal[0]], marker="X", color="red", s=80)

axl.set_title("A* Shortest Path")
axl.set_xticks([]); axl.set_yticks([])

fig_right, axr = plt.subplots(figsize=(4, 4))
im = axr.imshow(heatmap, vmin=0, vmax=1)
axr.set_title("CNN Heatmap Prediction")
axr.set_xticks([]); axr.set_yticks([])
plt.colorbar(im, ax=axr, fraction=0.046, pad=0.04)

c1, c2 = st.columns(2)
with c1:
    st.pyplot(fig_left)
with c2:
    st.pyplot(fig_right)

# ---------------- SIDEBAR AGENT OUTPUT ----------------
st.sidebar.header("Agent Console")

st.sidebar.subheader("Insights")
for line in agent_insight["text"]:
    st.sidebar.write(line)

st.sidebar.subheader("Recommended Action")
st.sidebar.write(agent_insight["action"])

st.sidebar.subheader("Stats")
st.sidebar.json(agent_insight["stats"])
