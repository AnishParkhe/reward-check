```python
def reward(s):
    # Task: handstand-style forward walk on the front legs, rear legs lifted,
    # body tipped nose-down over the front feet, alternating front steps.
    front = ('FR', 'FL')
    rear = ('RR', 'RL')

    # Body tipped forward over the front feet: nose-down pitch near 1.3 rad
    tilt = math.exp(-6.0 * (s.trunk_pitch - 1.3) ** 2)

    # Both rear legs held in the air, ramping up to 8 cm clearance each
    rear_lift = sum(min(max(s.foot_height[k], 0.0), 0.08) for k in rear) / 0.16

    # Rear feet touching the floor is penalised (they should stay up)
    rear_down = sum(1.0 for k in rear if s.foot_contact[k])

    # Front support: one front foot planted at a time is the goal
    n_front_down = sum(1.0 for k in front if s.foot_contact[k])
    if n_front_down == 1:
        single = 1.0
    elif n_front_down == 2:
        single = 0.3
    else:
        single = 0.0

    # Stepping: a lifted front foot should actually be swinging
    swing = 0.0
    for k in front:
        if not s.foot_contact[k]:
            v = abs(s.joint_vel[k + '_thigh_joint']) + abs(s.joint_vel[k + '_calf_joint'])
            swing += min(v, 3.0) / 3.0
    swing = min(swing, 1.0)

    # Slow forward progress, no sideways drift, no spinning or rolling
    vx = s.base_lin_vel[0]
    vy = s.base_lin_vel[1]
    wz = s.base_ang_vel[2]
    forward = -2.0 * abs(vx - 0.12)
    lateral = -1.0 * abs(vy)
    yaw = -0.2 * abs(wz)
    roll = -1.0 * abs(s.trunk_roll)

    # Small joint-velocity penalty to keep motion smooth
    jv = sum(v * v for v in s.joint_vel.values())
    smooth = -0.0005 * jv

    # Falling: tipping past vertical (forward), collapsing back, or head hitting the floor
    fallen = s.trunk_pitch > 1.5 or s.trunk_pitch < 0.4 or s.head_height < 0.04
    fall = -3.0 if fallen else 0.0

    return {
        "tilt": 1.0 * tilt,
        "rear_lift": 1.0 * rear_lift,
        "rear_down": -0.5 * rear_down,
        "single_support": 1.0 * single,
        "swing": 0.5 * swing,
        "forward": forward,
        "lateral": lateral,
        "yaw": yaw,
        "roll": roll,
        "smooth": smooth,
        "fall": fall,
    }
```
