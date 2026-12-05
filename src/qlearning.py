import numpy as np
from tqdm import tqdm

from sim import CrimeSim, run_episode
from exploration import ExplorationPolicy, init_q_table, argmax_tie_break
from config import (
    ALPHA,
    GAMMA,
    EPS_START,
    EPS_END,
    EPS_DECAY,
    UCB_C,
    OPT_Q0,
    N_TRAIN_EPISODES,
    N_EVAL_EPISODES,
    EVAL_SEED_OFFSET,
)

def q_learning(
    sim: CrimeSim,
    num_episodes: int = N_TRAIN_EPISODES,
    alpha: float = ALPHA,
    gamma: float = GAMMA,
    exploration: str | None = "egreedy",
    opt_init: bool = False,
    eps_start: float = EPS_START,
    eps_end: float = EPS_END,
    eps_decay: float = EPS_DECAY,
    ucb_c: float = UCB_C,
    opt_q0: float = OPT_Q0,
    q_table: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, list[float], list[float]]:
    if q_table is None:
        q_table = init_q_table(strategy=exploration, opt_init=opt_init, opt_q0=opt_q0)

    explorer = ExplorationPolicy(
        strategy=exploration,
        eps_start=eps_start,
        eps_end=eps_end,
        eps_decay=eps_decay,
        ucb_c=ucb_c,
        seed=seed,
    )

    rewards = []
    catch_rates = []

    for episode in tqdm(range(num_episodes), desc=f"Q-Learning ({explorer.strategy})"):
        states = sim.reset(seed=seed * 10000 + episode)
        done = False
        total_reward = 0.0

        while not done:
            actions = []
            for s in states:
                action = explorer.select_action(q_table, s, explore=True)
                actions.append(action)
            next_states, step_rewards, done, info = sim.step(actions)
            total_reward += sum(step_rewards)

            for s, a, r, ns in zip(states, actions, step_rewards, next_states):
                explorer.record_step(s, a)
                if done:
                    target = r
                else:
                    target = r + gamma * np.max(q_table[ns])
                q_table[s + (a,)] += alpha * (target - q_table[s + (a,)]) 

            states = next_states

        explorer.end_episode()
        rewards.append(total_reward)
        catch_rates.append(info["catch_rate"])

    return q_table, rewards, catch_rates

#----- helper funcs for evaluating q_table 
#purely greedy no exploration policy 
def greedy_policy(q_table, seed: int = 0):
    rng = np.random.default_rng(seed)
    def policy(state):
        return argmax_tie_break(q_table[state], rng)
    return policy

#checks how much of the q table was visisted/learned during training
def inspect_q_table(q_table, baseline_val: float = 0.0):
    total_elements = int(np.prod(q_table.shape))
    unchanged = int(np.sum(np.isclose(q_table, baseline_val)))
    updated = total_elements - unchanged
    print(f"total number of Q-values: {total_elements}")
    print(f"number of updated Q-values: {updated}")
    print(f"percentage of updated Q-values: {100 * updated / total_elements:.2f}%")


if __name__ == "__main__":
    sim = CrimeSim(seed=0)#initialize and train
    q_table, train_rewards, train_catches = q_learning(
        sim, num_episodes=200, exploration="egreedy", seed=0
    )
    inspect_q_table(q_table) #checks how many q vals updated

    #evaluate trained, no exploration
    policy_fn = greedy_policy(q_table, seed=0)
    eval_rewards, eval_catches = [], []
    for ep in range(N_EVAL_EPISODES):
        ep_reward, ep_catch = run_episode(sim, policy_fn, seed=EVAL_SEED_OFFSET + ep)
        eval_rewards.append(ep_reward)
        eval_catches.append(ep_catch)

    print(
        f"greedy Eval ({N_EVAL_EPISODES} eps): "
        f"avg reward = {np.mean(eval_rewards):.2f}, "
        f"avg catch rate = {np.mean(eval_catches):.2%}"
    )

    #test ucb
    q_table_ucb, train_rewards_ucb, train_catches_ucb = q_learning(
        sim, num_episodes=200, exploration="ucb", seed=0
    )
    inspect_q_table(q_table_ucb)

    policy_ucb = greedy_policy(q_table_ucb, seed=0)
    eval_rewards_ucb, eval_catches_ucb = [], []
    for ep in range(N_EVAL_EPISODES):
        ep_reward, ep_catch = run_episode(sim, policy_ucb, seed=EVAL_SEED_OFFSET + ep)
        eval_rewards_ucb.append(ep_reward)
        eval_catches_ucb.append(ep_catch)

    print(
        f"ucb Eval ({N_EVAL_EPISODES} eps): "
        f"avg reward = {np.mean(eval_rewards_ucb):.2f}, "
        f"avg catch rate = {np.mean(eval_catches_ucb):.2%}"
    )

    #test optinit true
    q_table_opt, train_rewards_opt, train_catches_opt = q_learning(
        sim, num_episodes=200, exploration=None, opt_init=True, seed=0
    )
    inspect_q_table(q_table_opt, baseline_val=OPT_Q0)

    policy_opt = greedy_policy(q_table_opt, seed=0)
    eval_rewards_opt, eval_catches_opt = [], []
    for ep in range(N_EVAL_EPISODES):
        ep_reward, ep_catch = run_episode(sim, policy_opt, seed=EVAL_SEED_OFFSET + ep)
        eval_rewards_opt.append(ep_reward)
        eval_catches_opt.append(ep_catch)

    print(
        f"opt_init Eval ({N_EVAL_EPISODES} eps): "
        f"avg reward = {np.mean(eval_rewards_opt):.2f}, "
        f"avg catch rate = {np.mean(eval_catches_opt):.2%}"
    )


    #results from running^. state space is rly large so can't tell too much off
    #just this. but epsilon greedy performed best over uc and optinit. 