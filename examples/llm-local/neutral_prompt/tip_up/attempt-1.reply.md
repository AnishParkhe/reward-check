```python
def reward(s):
    # Task: "Tip forward from standing so the weight moves onto the front legs and the back feet leave the floor, without putting the head on the ground."
    
    # Penalize if the head touches the ground
    head_penalty = max(0.01 - s.head_height, 0) * 100
    
    # Encourage trunk pitch to be negative (tilting forward)
    trunk_pitch_reward = max(-s.trunk_pitch, 0) * 50
    
    # Penalize if the front feet are not in contact with the ground
    front_feet_contact = s.foot_contact['FR'] and s.foot_contact['FL']
    front_feet_penalty = 0 if front_feet_contact else -10
    
    # Penalize if the back feet are still in contact with the ground
    back_feet_contact = s.foot_contact['RR'] or s.foot_contact['RL']
    back_feet_penalty = 0 if back_feet_contact else -5
    
    return {
        "head_touch": head_penalty,
        "trunk_pitch_forward": trunk_pitch_reward,
        "front_feet_on_ground": front_feet_penalty,
        "back_feet_off_ground": back_feet_penalty,
    }
```