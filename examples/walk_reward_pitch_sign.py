# Hand-written example (not LLM output) with a deliberate bug: the pitch sign is flipped.
def reward(s):
    nose_down = -s.trunk_pitch  # BUG: assumes negative trunk_pitch is nose down
    front = ("FR", "FL")
    back = ("RR", "RL")
    lifted = sum(s.foot_height[leg] > 0.03 for leg in front)
    handstand = nose_down > 1.0 and min(s.foot_height[leg] for leg in back) > 0.3
    return {
        "tip": 2.5 * min(nose_down, 1.22) / 1.22,
        "back_legs_up": 2.0 * sum(min(s.foot_height[leg] / 0.5, 1.0) for leg in back) / 2,
        "front_support": 1.5 * sum(s.foot_contact[leg] for leg in front),
        "step": 2.0 if handstand and lifted == 1 else 0.0,
        # a negative thigh velocity carries a lifted foot forward
        "swing": sum(max(-0.5, min(0.5, -s.joint_vel[leg + "_thigh_joint"] / 4.0))
                     for leg in front if s.foot_height[leg] > 0.03),
        "forward": 2.0 * max(-0.3, min(s.base_lin_vel[0], 0.3)),
        "too_fast": -1.0 * max(0.0, abs(s.base_lin_vel[0]) - 0.5),
        "past_vertical": -3.0 * max(0.0, nose_down - 1.4),
        "head_on_floor": -3.0 if s.head_height < 0.08 else 0.0,
        "spin": -0.2 * abs(s.base_ang_vel[1]),
    }
