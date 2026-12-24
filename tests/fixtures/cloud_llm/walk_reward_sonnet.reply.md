```python
def clip01(x):
    return max(0.0, min(1.0, x))


def foot_x_and_vx(s, leg):
    # Fore-aft position and speed of a foot relative to its hip, along world x.
    # Go1 thigh and calf links are both about 0.213 m.
    L = 0.213
    a = s.joint_pos[leg + "_thigh_joint"] + s.trunk_pitch
    b = a + s.joint_pos[leg + "_calf_joint"]
    da = s.joint_vel[leg + "_thigh_joint"] + s.base_ang_vel[1]
    db = da + s.joint_vel[leg + "_calf_joint"]
    x = -L * (math.sin(a) + math.sin(b))
    vx = -L * (math.cos(a) * da + math.cos(b) * db)
    return x, vx


def reward(s):
    # Task: walk forward in a handstand, stepping with one front foot at a time.
    pitch = s.trunk_pitch
    vx, vy, vz = s.base_lin_vel
    wx, wy, wz = s.base_ang_vel

    # ---- How good is the handstand right now (used to gate walking rewards) ----
    pitch_score = math.exp(-((pitch - 1.35) / 0.35) ** 2)
    height_score = clip01((s.trunk_height - 0.22) / 0.22)
    rear_clear = min(clip01(s.foot_height["RR"] / 0.35),
                     clip01(s.foot_height["RL"] / 0.35))
    head_clear = clip01((s.head_height - 0.04) / 0.10)
    handstand = pitch_score * rear_clear * head_clear * (0.5 + 0.5 * height_score)

    front = ["FR", "FL"]
    n_front = sum(1 for leg in front if s.foot_contact[leg])
    supported = 1.0 if n_front > 0 else 0.0

    # ---- Slow forward progress (target about 0.2 m/s) ----
    progress = clip01(vx / 0.2) * (1.0 - clip01((vx - 0.3) / 0.3))

    # ---- Alternating steps ----
    # With exactly one front foot down, the airborne foot should be the one that
    # trails, and it should swing forward past the stance foot. After it lands,
    # the other foot is the trailing one, so the legs take turns.
    step = 0.0
    if n_front == 1:
        stance, swing = ("FR", "FL") if s.foot_contact["FR"] else ("FL", "FR")
        x_st, v_st = foot_x_and_vx(s, stance)
        x_sw, v_sw = foot_x_and_vx(s, swing)
        lift = clip01(s.foot_height[swing] / 0.04) * (1.0 - clip01((s.foot_height[swing] - 0.10) / 0.10))
        behind = clip01(0.5 + (x_st - x_sw) / 0.12)
        swinging = clip01((v_sw - v_st) / 0.8)
        step = lift * (0.4 * behind + 0.6 * swinging)

    rear_contacts = sum(1 for leg in ["RR", "RL"] if s.foot_contact[leg])

    # Yaw rate about the world vertical (the trunk x axis is near vertical here).
    yaw_rate = -math.sin(pitch) * wx + math.cos(pitch) * wz

    hip_dev = sum(s.joint_pos[leg + "_hip_joint"] ** 2 for leg in ["FR", "FL", "RR", "RL"])
    joint_speed = sum(v * v for v in s.joint_vel.values())

    return {
        # Getting and staying in the handstand
        "pitch": 1.5 * pitch_score,
        "height": 0.5 * height_score * pitch_score,
        "rear_up": 1.0 * rear_clear * pitch_score,
        "front_support": 0.3 * supported * handstand,
        # Walking
        "forward": 2.0 * progress * handstand * supported,
        "step": 1.5 * step * handstand * (0.25 + 0.75 * progress),
        # Do not fall forward
        "over_vertical": -3.0 * clip01((pitch - 1.55) / 0.3),
        "head_low": -2.0 * (1.0 - head_clear),
        "tipping_rate": -0.3 * min(max(wy, 0.0) ** 2, 4.0) * clip01((pitch - 1.2) / 0.3),
        # Penalties
        "rear_contact": -0.5 * rear_contacts,
        "hop": -0.4 * (1.0 - supported) * pitch_score,
        "backward": -1.0 * min(max(-vx, 0.0), 0.5),
        "sideways": -0.5 * min(abs(vy), 1.0),
        "bounce": -0.2 * min(vz * vz, 1.0),
        "roll": -0.8 * min(s.trunk_roll ** 2, 1.0),
        "yaw": -0.15 * min(yaw_rate * yaw_rate, 4.0),
        "hips": -0.2 * min(hip_dev, 2.0),
        "joint_speed": -0.0005 * min(joint_speed, 1000.0),
    }
```
