```python
def reward(s):
    # Task: "Hold a handstand on the two front legs, nose pointing steeply down, back legs in the air, staying still and level side to side."
    
    # Penalize if back legs are not in the air
    back_legs_in_air = s.foot_height['RR'] < 0.1 and s.foot_height['RL'] < 0.1
    
    # Penalize if front legs are not touching the ground
    front_legs_on_ground = s.foot_contact['FR'] and s.foot_contact['FL']
    
    # Penalize if nose is not pointing steeply down
    nose_pointing_down = -math.exp(-4.0 * (s.trunk_pitch + 1.571) ** 2)
    
    # Penalize if the trunk is not level side to side
    level_sideways = -0.5 * abs(s.trunk_roll)
    
    # Penalize if the robot is moving
    still = -0.5 * math.sqrt(sum(v * v for v in s.base_lin_vel))
    
    return {
        "back_legs_in_air": 0.25 * back_legs_in_air,
        "front_legs_on_ground": front_legs_on_ground,
        "nose_pointing_down": nose_pointing_down,
        "level_sideways": level_sideways,
        "still": still,
    }
```