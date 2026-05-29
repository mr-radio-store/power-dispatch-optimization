# =====================================================
# Dynamic Power Dispatch Optimization with SB3
# =====================================================

import gym
import numpy as np
from gym import spaces

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO


# =====================================================
# 1. Dynamic Environment
# =====================================================
class PowerDispatchEnv(gym.Env):
    """
    Power dispatch environment with dynamic demand, renewables,
    battery storage, and stochastic disturbances.
    """
    def __init__(self):
        super().__init__()

        self.dt = 1.0  # hour
        self.max_steps = 24  # daily dispatch

        # Generator
        self.Pg_max = 100.0  # MW
        self.cost_a = 0.01
        self.cost_b = 2.0

        # Battery
        self.soc_max = 100.0
        self.soc_min = 20.0
        self.eta = 0.95

        # Spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([0.0]),
            high=np.array([1.0]),
            dtype=np.float32
        )

        self.reset()

    def reset(self):
        self.step_count = 0
        self.soc = 60.0 + np.random.randn() * 2.0
        self.prev_Pg = 50.0

        # Base demand and renewable profiles
        t = np.linspace(0, 2*np.pi, 24)
        self.demand_profile = 60 + 20*np.sin(t) + np.random.randn(24) * 2.0
        self.renewable_profile = 30 * np.maximum(0, np.sin(t - 1)) + np.random.randn(24)

        # Disturbance (e.g., sudden load change)
        self.disturbances = np.random.uniform(-5, 5, size=24)

        return self._get_obs()

    def step(self, action):
        Pg = float(np.clip(action[0], 0.0, 1.0) * self.Pg_max)

        # Add noise to demand and renewable for realism
        demand = self.demand_profile[self.step_count] + np.random.randn() * 1.0
        renewable = self.renewable_profile[self.step_count] + np.random.randn() * 1.0

        # Include disturbance
        disturbance = self.disturbances[self.step_count]
        supply = Pg + renewable
        imbalance = demand - supply + disturbance

        # Battery absorbs imbalance
        self.soc += self.eta * (-imbalance) * self.dt
        self.soc = np.clip(self.soc, self.soc_min, self.soc_max)

        # Cost and reward
        cost = self.cost_a * Pg**2 + self.cost_b * Pg
        penalty = 50.0 * abs(imbalance)
        reward = -cost - penalty - 0.01 * (Pg - self.prev_Pg)**2

        self.prev_Pg = Pg
        self.step_count += 1
        done = self.step_count >= self.max_steps

        return self._get_obs(), reward, done, {}

    def _get_obs(self):
        idx = min(self.step_count, self.max_steps - 1)
        return np.array([
            self.demand_profile[idx],
            self.renewable_profile[idx],
            self.soc,
            self.prev_Pg,
            self.disturbances[idx]
        ], dtype=np.float32)


# =====================================================
# 2. Train PPO
# =====================================================
def train():
    env = PowerDispatchEnv()

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        gamma=0.99,
        n_steps=512,
        batch_size=64,
        verbose=1
    )

    model.learn(total_timesteps=150_000)
    model.save("ppo_power_dispatch_dynamic")

    return env, model


# =====================================================
# 3. Evaluate & Save Figure
# =====================================================
def evaluate(env, model, filename="power_dispatch_dynamic.png"):
    obs = env.reset()

    Pg_log, soc_log, demand_log, ren_log, dist_log = [], [], [], [], []

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)

        Pg_log.append(obs[3])
        soc_log.append(obs[2])
        demand_log.append(obs[0])
        ren_log.append(obs[1])
        dist_log.append(obs[4])

    plt.figure(figsize=(10, 5))
    plt.plot(demand_log, label="Demand")
    plt.plot(ren_log, label="Renewable")
    plt.plot(Pg_log, label="Generator Output")
    plt.plot(dist_log, linestyle="--", alpha=0.5, label="Disturbance")
    plt.legend()
    plt.title("Dynamic Power Dispatch Optimization")
    plt.xlabel("Hour")
    plt.ylabel("Power (MW) / SOC")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved {filename}")


# =====================================================
# 4. Main
# =====================================================
if __name__ == "__main__":
    env, model = train()
    evaluate(env, model)
