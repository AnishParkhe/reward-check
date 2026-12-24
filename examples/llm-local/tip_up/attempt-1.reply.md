```python
def reward(s):
    # Task: "Tip forward from standing so the weight moves onto the front legs and the back feet leave the floor, without putting the head on the ground."
    
    # Calculate trunk pitch penalty
    trunk_pitch_penalty = -max(0.0, s.trunk_pitch)  # Penalty for nose pointing down
    
    # Calculate head height penalty
    head_height_penalty = -min(0.0, s.head_height)  # Penalty for head touching the ground
    
    # Calculate foot contact bonus
    front_feet_contact = (s.foot_contact['FR'] and s.foot_contact['FL']) * 1.0
    back_feet_contact = (not s.foot_contact['RR'] and not s.foot_contact['RL']) * 1.0
    
    # Total foot contact bonus
    foot_contact_bonus = front_feet_contact + back_feet_contact
    
    # Calculate reward components
    level_reward = math.exp(-4.0 * s.trunk_pitch ** 2 - 4.0 * s.trunk_roll ** 2)
    height_reward = -abs(s.trunk_height - 0.27)
    
    return {
        "level": level_reward,
        "height": height_reward,
        "front_feet_contact": front_feet_contact,
        "back_feet_contact": back_feet_contact,
        "trunk_pitch_penalty": trunk_pitch_penalty,
        "head_height_penalty": head_height_penalty
    }
```