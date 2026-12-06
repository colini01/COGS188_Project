import os
os.environ.setdefault("TQDM_DISABLE", "1")
import numpy as np

from sim import CrimeSim
from exploration import argmax_tie_break
from qlearning import q_learning
from monte_carlo import monte_carlo
from sarsa import train_sarsa
from config import ALPHA, GAMMA, EPS_DECAY, N_TRAIN_EPISODES, N_EVAL_EPISODES, EVAL_SEED_OFFSET


# Trains one learner (qlearning, sarsa or mc) on a fresh simulator & returns its q-table 
# as well as the reward and catch rate of every training episode
def train(learner, exploration="egreedy", seed=0, n_episodes=N_TRAIN_EPISODES,
          alpha=ALPHA, gamma=GAMMA, eps_decay=EPS_DECAY, dispatch=False, displacement=False):
    sim = CrimeSim(seed=seed, dispatch=dispatch)
    sim.env.displacement = displacement
    keywords=dict(alpha=alpha, gamma=gamma, exploration=exploration, opt_init=exploration == "optinit",
              eps_decay=eps_decay, seed=seed)
    if learner == "qlearning":
        q, rewards, catches = q_learning(sim, num_episodes=n_episodes, **keywords)
    elif learner == "mc":
        q, rewards, catches = monte_carlo(sim, num_episodes=n_episodes, **keywords)
    else:
        #currently sarsa returns a different output from the other learners (agent, history, evals)
        agent, history, _ = train_sarsa(sim, n_episodes=n_episodes, eval_every=0, **keywords)
        q, rewards, catches = agent.Q, history[:, 0], history[:, 1]
    return {"sim": sim, "q_table": q, "train_reward": np.asarray(rewards), "train_catch": np.asarray(catches)}

# plays full days w/ a fixed policy (no learning) on fixed  seeds 
# & returns one row per day: reward, catch rate, expected catch rate
def evaluate_policy(sim, policy, n_episodes=N_EVAL_EPISODES, run_seed=0):
    rows = []
    for i in range(n_episodes):
        states, done, total = sim.reset(run_seed + EVAL_SEED_OFFSET + i), False, 0.0        
        while not done:
            states, rewards, done, info = sim.step(policy(states))
            total += sum(rewards)
        rows.append((total, info["catch_rate"], info["expected_catch_rate"]))
    return np.array(rows)

# trains a learnr, then tests its greedy policy on days so each run
#gives training curves + a final catch rate score
#this is the function experiments.py calls for every run
def run_and_evaluate(learner, exploration="egreedy", seed=0, n_eval=N_EVAL_EPISODES, **keyword):
    output = train(learner, exploration, seed, **keyword) #using train helper
    rng = np.random.default_rng(seed) #this only breaks ties bw/ equal q values
    greedy = lambda states: [argmax_tie_break(output["q_table"][s], rng) for s in states]
    output["eval"] = evaluate_policy(output["sim"], greedy, n_eval, run_seed=seed) #using eval policy helper
    output["catch"] = float(output["eval"][:, 1].mean())
    return output

#**keyword collects setting shared by all learners and passes them along