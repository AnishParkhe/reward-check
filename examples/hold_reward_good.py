# Hand-written example (not LLM output): a hold-stage reward that ranks the poses correctly.
def reward(s):
    nose_down = s.trunk_pitch  # positive trunk_pitch means nose down
    front = ("FR", "FL")
    back = ("RR", "RL")
    return {
        "tip": 2.5 * min(nose_down, 1.22) / 1.22,
        "back_legs_up": 2.0 * sum(min(s.foot_height[leg] / 0.5, 1.0) for leg in back) / 2,
        "front_support": 1.5 * sum(s.foot_contact[leg] for leg in front),
        "past_vertical": -3.0 * max(0.0, nose_down - 1.4),
        "head_on_floor": -3.0 if s.head_height < 0.08 else 0.0,
        "roll": -2.0 * abs(s.trunk_roll),
        "spin": -0.2 * math.sqrt(sum(w * w for w in s.base_ang_vel)),
        "drift": -math.sqrt(sum(v * v for v in s.base_lin_vel)),
    }
