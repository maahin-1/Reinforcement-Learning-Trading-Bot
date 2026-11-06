import numpy as np


class QLearningAgent:
    """
    Tabular Q-Learning agent with epsilon-greedy exploration.

    State keys are formed by rounding the state vector to `precision`
    decimal places, giving a discrete hash into the Q-table dict.
    """

    def __init__(
        self,
        state_size: int,
        action_size: int = 4,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        precision: int = 2,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.precision = precision
        self.q_table: dict = {}

    # ------------------------------------------------------------------

    def _key(self, state: np.ndarray) -> tuple:
        return tuple(np.round(state, self.precision))

    def _q(self, key: tuple) -> np.ndarray:
        if key not in self.q_table:
            self.q_table[key] = np.zeros(self.action_size)
        return self.q_table[key]

    # ------------------------------------------------------------------

    def act(self, state: np.ndarray) -> int:
        """Epsilon-greedy action selection (used during training)."""
        if np.random.rand() < self.epsilon:
            return int(np.random.randint(self.action_size))
        return int(np.argmax(self._q(self._key(state))))

    def act_greedy(self, state: np.ndarray) -> int:
        """Pure greedy action (used during evaluation — no exploration)."""
        return int(np.argmax(self._q(self._key(state))))

    def learn(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        key = self._key(state)
        next_key = self._key(next_state)
        target = reward + (0.0 if done else self.gamma * np.max(self._q(next_key)))
        q = self._q(key)
        q[action] += self.alpha * (target - q[action])
        if done and self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
