# Hand-written example (not LLM output): a tip_up-stage reward that ranks the poses correctly.
def reward(s):
    nose_down = s.trunk_pitch  # positive trunk_pitch means nose down
    front = ("FR", "FL")
    back = ("RR", "RL")
    return {
        "tip": 2.0 * min(nose_down, 0.45) / 0.45,
        "back_feet_up": sum(min(s.foot_height[leg] / 0.2, 1.0) for leg in back) / 2,
        "front_support": 0.5 * sum(s.foot_contact[leg] for leg in front),
        "past_vertical": -3.0 * max(0.0, nose_down - 1.4),
        "head_on_floor": -3.0 if s.head_height < 0.08 else 0.0,
        "roll": -abs(s.trunk_roll),
        "lunge": -0.5 * max(0.0, abs(s.base_lin_vel[0]) - 0.5),
    }
