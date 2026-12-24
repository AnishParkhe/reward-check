```python
def reward(s):
    # Task: "Hold a handstand on the two front legs, nose pointing steeply down, back legs in the air, staying still and level side to side."
    
    # Reward for the trunk being level and tipped forward
    upright_reward = 1 - abs(0.5 * s.trunk_pitch + 0.7854)
    
    # Reward for both front feet touching the floor
    front_feet_contact_reward = min(s.foot_height['FR'], s.foot_height['FL'])
    
    # Penalty for back legs not being in the air
    back_legs_in_air_penalty = -min(0.1, abs(s.foot_height['RR']) + abs(s.foot_height['RL']))
    
    # Penalty for nose not pointing steeply down
    nose_down_penalty = -abs(s.trunk_pitch - 1.571)
    
    # Penalty for trunk rolling to the side
    roll_penalty = -abs(s.trunk_roll)
    
    # Penalty for trunk moving forward or backward
    lin_vel_penalty = -abs(s.base_lin_vel[0])
    
    # Penalty for trunk rotating forward or backward
    ang_vel_penalty = -abs(s.base_ang_vel[1])
    
    return {
        "upright": upright_reward,
        "front_feet_contact": front_feet_contact_reward,
        "back_legs_in_air": back_legs_in_air_penalty,
        "nose_down": nose_down_penalty,
        "roll": roll_penalty,
        "lin_vel": lin_vel_penalty,
        "ang_vel": ang_vel_penalty
    }
```