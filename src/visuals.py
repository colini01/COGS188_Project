
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from runner import train

from config import (
    RESULTS_DIR,
    STEPS_PER_HOUR,
    EVAL_SEED_OFFSET,
    hour_of,
)
from sim import CrimeSim, run_episode
from metrics import run_fullday, recorded_true_correlation
from exploration import argmax_tie_break
from baselines import GreedyRecorded, RandomPatrol, FixedRoute

OUT_DIR = RESULTS_DIR / "visuals"
OUT_DIR.mkdir(parents=True, exist_ok=True)
QDIR = RESULTS_DIR / "qtables"

#loads previous qtables
def load_rl_policy(name: str, seed: int = 0):
    path = QDIR / f"{name}_seed{seed}.npy"
    if path.exists():
        q_table = np.load(path)
    else:
        learner, expl = name.split("_", 1)
        print(f"{path.name} not found — training {learner} ({expl})...")
        q_table = train(learner, exploration=expl, seed=seed)["q_table"]
        QDIR.mkdir(parents=True, exist_ok=True)
        np.save(path, q_table)

    rng = np.random.default_rng(seed)
    def policy(states):
        if isinstance(states, tuple):
            q_values = q_table[states]
            return int(argmax_tie_break(q_values, rng))
        
        actions = []
        for s in states:
            q_values = q_table[s]
            action = argmax_tie_break(q_values, rng)
            actions.append(action)
        return actions
    return policy

#creates heatmap
def plot_true_vs_recorded(methods: dict, seed: int = 0, n_days: int = 20):
    vmax = 20

    n_rows = len(methods)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 4 * n_rows))
    if n_rows == 1:
        axes = axes[None, :] 

    #loops through each patrol strategy 
    for row_idx, (label, policy) in enumerate(methods.items()):
        sim = CrimeSim(seed=seed, dispatch=False)
        sim.env.displacement = False

        true_sum = np.zeros((20, 20))
        rec_sum = np.zeros((20, 20))
        vis_sum = np.zeros((20, 20))
        corrs = []

        #running simulatio
        for d in range(n_days):
            visits, true, recorded = run_fullday(sim, policy, seed + EVAL_SEED_OFFSET + d)
            true_sum += true.sum(axis=0)
            rec_sum += recorded.sum(axis=0)
            vis_sum += visits.sum(axis=0)
            corrs.append(recorded_true_correlation(true, recorded))

        #daily averages 
        avg_true = true_sum / n_days
        avg_rec = rec_sum / n_days
        avg_vis = vis_sum / n_days
        mean_rho = float(np.mean(corrs))

        #drawing heatmaps 
        im0 = axes[row_idx, 0].imshow(avg_true, cmap="inferno", vmin=0, vmax=vmax)
        axes[row_idx, 0].set_title(f"{label}\nTrue Crime Generated (avg/day)")
        fig.colorbar(im0, ax=axes[row_idx, 0], fraction=0.046)

        im1 = axes[row_idx, 1].imshow(avg_rec, cmap="inferno", vmin=0, vmax=vmax)
        axes[row_idx, 1].set_title(f"{label}\nDetected Crime (ρ = {mean_rho:.3f})")
        fig.colorbar(im1, ax=axes[row_idx, 1], fraction=0.046)

        im2 = axes[row_idx, 2].imshow(avg_vis, cmap="Blues")
        axes[row_idx, 2].set_title(f"{label}\nPatrol Coverage (visits/day)")
        fig.colorbar(im2, ax=axes[row_idx, 2], fraction=0.046)

        for ax in axes[row_idx]:
            ax.set_xticks(range(0, 20, 5))
            ax.set_yticks(range(0, 20, 5))
    
    plt.tight_layout()
    out_path = OUT_DIR / "true_vs_recorded_heatmaps.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmaps to {out_path}")

#creates a gif to show patrol unit movement over course of a day
def animate_patrol_day(npz_path, title: str, out_gif_path, trail_len: int = 8):
    data = np.load(npz_path) #loads the simulation recording
    pos = data["pos"]           
    true = data["true"]          
    recorded = data["recorded"]  

    #cumulative crime
    cumul_true = np.cumsum(true, axis=0)
    cumul_rec = np.cumsum(recorded, axis=0)
    vmax = max(int(cumul_true[-1].max()), 1)

    fig, (ax_t, ax_r) = plt.subplots(1, 2, figsize=(11, 5.5))
    im_t = ax_t.imshow(cumul_true[0], cmap="inferno", vmin=0, vmax=vmax)
    im_r = ax_r.imshow(cumul_rec[0], cmap="inferno", vmin=0, vmax=vmax)

    ax_t.set_title("Cumulative True Crime")
    ax_r.set_title("Cumulative Detected Crime")
    for ax in (ax_t, ax_r): #configuring grid, making row 0 be at the top
        ax.set_xlim(-0.5, 19.5)
        ax.set_ylim(19.5, -0.5)
        ax.set_xticks(range(0, 20, 5))
        ax.set_yticks(range(0, 20, 5))

    unit_colors = ["cyan", "lime", "magenta"]
    markers_t, markers_r = [], []
    trails_t, trails_r = [], []
    for u in range(pos.shape[1]):
        (mt,) = ax_t.plot([], [], "o", color=unit_colors[u], markersize=9, markeredgecolor="white", label=f"Unit {u}")
        (mr,) = ax_r.plot([], [], "o", color=unit_colors[u], markersize=9, markeredgecolor="white")
        markers_t.append(mt)
        markers_r.append(mr)
        #creates line segments for units movement trail
        trails_t.append([])
        trails_r.append([])

        for k in range(trail_len):
            (line_t,) = ax_t.plot(
                [], [], "-", color=unit_colors[u],
                lw=2, alpha=(k + 1) / trail_len
            )
            (line_r,) = ax_r.plot(
                [], [], "-", color=unit_colors[u],
                lw=2, alpha=(k + 1) / trail_len
            )

            trails_t[u].append(line_t)
            trails_r[u].append(line_r)

    ax_t.legend(loc="upper right", fontsize=8)
    suptitle = fig.suptitle("", fontsize=13, fontweight="bold")

    #each frame of animation, 
    def update(step):
        hr = hour_of(step)
        minute = (step % STEPS_PER_HOUR) * 15
        is_day = 6 <= hr < 18
        period = "DAY" if is_day else "NIGHT"

        #colors for day/night 
        fig.patch.set_facecolor("#d8e6bb" if is_day else "#233560")
        suptitle.set_color("black" if is_day else "white")
        for ax in (ax_t, ax_r):
            ax.title.set_color("black" if is_day else "white")
            ax.tick_params(colors="black" if is_day else "white")

        im_t.set_data(cumul_true[step])
        im_r.set_data(cumul_rec[step])


        for u in range(pos.shape[1]):
            r, c = pos[step, u]
            markers_t[u].set_data([c], [r])
            markers_r[u].set_data([c], [r])

            start = max(0, step - trail_len)
            for k in range(trail_len):
                idx = start + k
                if idx < step:
                    rs = pos[idx:idx + 2, u, 0]
                    cs = pos[idx:idx + 2, u, 1]
                    trails_t[u][k].set_data(cs, rs)
                    trails_r[u][k].set_data(cs, rs)
                else:
                    trails_t[u][k].set_data([], [])
                    trails_r[u][k].set_data([], [])

        suptitle.set_text(
            f"{title}  |  {hr:02d}:{minute:02d} ({period})  |  "
            f"Detected: {int (cumul_rec[step].sum())} / {int(cumul_true[step].sum())}"
        )

        all_trails = [
            line
            for unit_trails in trails_t + trails_r
            for line in unit_trails
        ]
        return [im_t, im_r, suptitle, *markers_t, *markers_r, *all_trails]

    anim = animation.FuncAnimation(fig, update, frames=len(pos), interval=180, blit=False)
    anim.save(out_gif_path, writer=animation.PillowWriter(fps=6))
    plt.close()
    print(f"Saved replay to {out_gif_path}")


if __name__ == "__main__":
    methods = {
        "MC (ucb)": load_rl_policy("mc_ucb", seed=0),
        "Q-Learning (egreedy)": load_rl_policy("qlearning_egreedy", seed=0),
        "Greedy Baseline": GreedyRecorded(seed=0),
        "Fixed Route": FixedRoute(),
        "Random Patrol": RandomPatrol(seed=0),
    }
    plot_true_vs_recorded(methods, seed=0, n_days=20)

    sim = CrimeSim(seed=0, dispatch=False)
    sim.env.displacement = False
    test_seed = EVAL_SEED_OFFSET

    for label, fname, pol in [
        ("MC (ucb)", "replay_mc_ucb", methods["MC (ucb)"]),
        ("Greedy Baseline", "replay_greedy", methods["Greedy Baseline"]),
    ]:
        npz_file = OUT_DIR / f"{fname}.npz"

        if label == "Greedy Baseline":
            replay_policy = lambda s: pol([s])[0]
        else:
            replay_policy = pol

        run_episode(sim, replay_policy, seed=test_seed, save_path=npz_file)
        animate_patrol_day(npz_file, label, OUT_DIR / f"{fname}.gif")
    
    print("all done")