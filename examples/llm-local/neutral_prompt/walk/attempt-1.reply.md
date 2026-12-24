```python
def reward(s):
    # Task: "Walk forward on the front legs only: stay in the handstand, step with one front foot at a time and move forward slowly"
    
    # Reward terms:
    # 1. Walking forward on the front legs only
    # 2. Staying in the handstand (trunk pitch close to 0)
    # 3. Moving forward slowly
    
    trunk_pitch_reward = -abs(s.trunk_pitch) * 5.0
    handstand_reward = -abs(s.trunk_roll) * 2.0
    moving_forward_reward = -abs(s.base_lin_vel[0]) * 1.0
    
    # Combined reward
    return {
        "trunk_pitch": trunk_pitch_reward,
        "handstand": handstand_reward,
        "moving_forward": moving_forward_reward,
    }
```