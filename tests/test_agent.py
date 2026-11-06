import numpy as np

from rl_trader.agent import QLearningAgent


def test_unseen_state_initializes_to_zero_q_values():
    agent = QLearningAgent(state_size=3, action_size=4)
    q = agent._q(agent._key(np.array([0.1, 0.2, 0.3])))
    assert (q == 0).all()


def test_act_greedy_picks_highest_q_action():
    agent = QLearningAgent(state_size=3, action_size=4)
    key = agent._key(np.array([0.1, 0.2, 0.3]))
    agent.q_table[key] = np.array([0.0, -1.0, 5.0, 2.0])
    assert agent.act_greedy(np.array([0.1, 0.2, 0.3])) == 2


def test_learn_moves_q_value_towards_target():
    agent = QLearningAgent(state_size=2, action_size=2, alpha=0.5, gamma=0.9)
    state = np.array([0.0, 0.0])
    next_state = np.array([1.0, 1.0])
    agent.learn(state, action=0, reward=1.0, next_state=next_state, done=False)
    q = agent._q(agent._key(state))
    assert q[0] == 0.5   # alpha * (reward + gamma*0 - 0) = 0.5 * 1.0


def test_epsilon_decays_only_on_done():
    agent = QLearningAgent(state_size=2, action_size=2, epsilon=1.0, epsilon_decay=0.9)
    state = np.array([0.0, 0.0])
    agent.learn(state, 0, 1.0, state, done=False)
    assert agent.epsilon == 1.0
    agent.learn(state, 0, 1.0, state, done=True)
    assert agent.epsilon == 0.9


def test_epsilon_never_drops_below_minimum():
    agent = QLearningAgent(state_size=2, action_size=2, epsilon=0.02,
                            epsilon_min=0.01, epsilon_decay=0.5)
    state = np.array([0.0, 0.0])
    agent.learn(state, 0, 1.0, state, done=True)
    assert agent.epsilon >= 0.01


def test_rounded_states_share_a_q_table_entry():
    agent = QLearningAgent(state_size=2, action_size=2, precision=2)
    k1 = agent._key(np.array([0.101, 0.202]))
    k2 = agent._key(np.array([0.104, 0.199]))
    assert k1 == k2


def test_greedy_defaults_to_action_zero_on_a_never_seen_state():
    # Documents a real limitation found by running the full walk-forward
    # backtest: with an 11-dimensional continuous state space rounded to 2
    # decimal places, out-of-sample states almost never match any state seen
    # during training, so act_greedy() falls back to argmax of an all-zero Q
    # row, i.e. action 0 (hold), on nearly every out-of-sample step. This is
    # why the walk-forward test folds in the full backtest show ~0 trades.
    agent = QLearningAgent(state_size=3, action_size=4)
    agent.learn(np.array([0.1, 0.1, 0.1]), action=1, reward=1.0,
                next_state=np.array([0.1, 0.1, 0.1]), done=True)
    unseen_state = np.array([0.9, 0.9, 0.9])
    assert agent.act_greedy(unseen_state) == 0
