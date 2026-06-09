import gymnasium as gym
import numpy as np
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

# Parameters
episodes      = 50000
alpha         = 0.1
gamma         = 0.99
epsilon_start = 1.0
epsilon_min   = 0.01
epsilon_decay = 0.995

# Discretisation
N_BINS = 20

bins = np.array([
    [-2.4,  2.4 ],
    [-3.0,  3.0 ],
    [-0.42, 0.42],
    [-3.0,  3.0 ],
])

def discretize(obs):
    """Map a continuous observation to a tuple of integer bin indices."""
    ratios  = [(obs[i] - bins[i][0]) / (bins[i][1] - bins[i][0]) for i in range(4)]
    indices = [int(round((N_BINS - 1) * min(1.0, max(0.0, r)))) for r in ratios]
    return tuple(indices)

# Q-table
env     = gym.make("CartPole-v1")
q_table = np.zeros((N_BINS, N_BINS, N_BINS, N_BINS, env.action_space.n))

epsilon      = epsilon_start
best_reward  = 0
reward_log   = []

for ep in range(episodes):
    obs, _  = env.reset()
    state   = discretize(obs)
    done    = False
    total_r = 0

    while not done:
        if np.random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        obs, reward, terminated, truncated, _ = env.step(action)
        next_state = discretize(obs)
        done       = terminated or truncated
        total_r   += reward

        q_table[state][action] += alpha * (
            reward
            + gamma * np.max(q_table[next_state])
            - q_table[state][action]
        )

        state = next_state

    # Decay of epsilon
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    reward_log.append(total_r)
    if total_r > best_reward:
        best_reward = total_r

    if ep % 500 == 0:
        avg = np.mean(reward_log[-100:]) if len(reward_log) >= 100 else np.mean(reward_log)
        print(f"Episode {ep:5d} | ε={epsilon:.3f} | avg(last 100)={avg:.1f} | best={best_reward:.0f}")

env.close()
print("\nTraining finished!")
print(f"Best single-episode reward: {best_reward}")
print(f"Avg reward over last 100 episodes: {np.mean(reward_log[-100:]):.1f}")

# Video
print("\nRecording video …")
demo_env = gym.make("CartPole-v1", render_mode="rgb_array")

frames  = []
obs, _  = demo_env.reset()
state   = discretize(obs)
done    = False
step    = 0

while not done:
    frame = demo_env.render()
    frames.append(frame)

    action = np.argmax(q_table[state])

    obs, reward, terminated, truncated, _ = demo_env.step(action)
    state = discretize(obs)
    done  = terminated or truncated
    step += 1

demo_env.close()

print(f"Demo lasted {step} steps ({step/30:.1f} seconds at 30 fps)")

if len(frames) < 2:
    print("Video was too short, the agent may still need more training.")
else:
    clip = ImageSequenceClip(frames, fps=30)
    clip.write_videofile("cartpole_video.mp4", logger=None)
    print("Video saved as cartpole_video.mp4")
