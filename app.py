import gradio as gr
import gymnasium as gym
import numpy as np
import time

# ==========================================
# ۱. تعریف کلاس عامل (همان کلاس QLearningAgent)
# ==========================================
class QLearningAgent:
    def __init__(self, env, n_bins=(12, 24, 12, 24)):
        self.env = env
        self.n_bins = n_bins
        self.state_bounds = list(zip(env.observation_space.low, env.observation_space.high))
        self.state_bounds[1] = [-1.0, 1.0]
        self.state_bounds[3] = [-1.0, 1.0]
        self.q_table = np.zeros(n_bins + (env.action_space.n,))

    def discretize_state(self, state):
        ratios = [(state[i] + abs(self.state_bounds[i][0])) /
                  (self.state_bounds[i][1] - self.state_bounds[i][0]) for i in range(4)]
        new_state = [int(round((self.n_bins[i] - 1) * ratios[i])) for i in range(4)]
        new_state = [min(self.n_bins[i] - 1, max(0, new_state[i])) for i in range(4)]
        return tuple(new_state)

# ==========================================
# ۲. بارگذاری Q-Table آموزش‌دیده
# ==========================================
# فرض بر این است که فایل q_table.npy را در کنار app.py آپلود کرده‌ای
# اگر فایل را ندارید، باید یک بار train.py را اجرا کنید تا ساخته شود.
try:
    q_table = np.load("q_table.npy")
except FileNotFoundError:
    q_table = None

env = gym.make("CartPole-v1", render_mode="rgb_array")
agent = QLearningAgent(env)
if q_table is not None:
    agent.q_table = q_table

# ==========================================
# ۳. تابع اجرای دمو
# ==========================================
def run_demo(episodes=3):
    if q_table is None:
        return "خطا: فایل q_table.npy پیدا نشد. لطفاً ابتدا مدل را آموزش دهید."
    
    results = []
    for ep in range(episodes):
        state, _ = env.reset()
        state = agent.discretize_state(state)
        total_reward = 0
        done = False
        frames = []
        
        while not done and total_reward < 500:
            action = np.argmax(agent.q_table[state])  # فقط بهترین عمل
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = agent.discretize_state(next_state)
            total_reward += reward
            # برای سادگی، اینجا ویدیو ذخیره نمی‌کنیم، فقط نتیجه را برمی‌گردانیم
            # اگر خواستی ویدیو بسازی، باید از imageio استفاده کنی
        
        results.append(f"اپیزود {ep+1}: پاداش = {int(total_reward)}")
    
    return "\n".join(results)

# ==========================================
# ۴. ساخت رابط گرافیکی Gradio
# ==========================================
with gr.Blocks(title="Q-Learning CartPole Demo") as demo:
    gr.Markdown("# 🎯 Q-Learning CartPole Agent")
    gr.Markdown("این عامل با استفاده از الگوریتم Q-Learning جدولی آموزش دیده است. روی دکمه کلیک کنید تا عملکرد آن را ببینید.")
    
    with gr.Row():
        episodes_input = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="تعداد اپیزودهای تست")
        run_btn = gr.Button("اجرای دمو", variant="primary")
    
    output_text = gr.Textbox(label="نتایج", lines=10)
    
    run_btn.click(fn=run_demo, inputs=episodes_input, outputs=output_text)

if __name__ == "__main__":
    demo.launch()
