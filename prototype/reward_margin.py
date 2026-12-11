"""Standalone GUI candidate using the provisional two-absolute-angle contract."""
import math


def your_reward_function(cart_pos, angle1, angle2, cart_linear_vel, angle1_vel, angle2_vel, action):
    limit = math.pi / 18
    worst_angle = max(abs(angle1), abs(angle2))
    angle_bonus = 0.2 * math.exp(-0.5 * (worst_angle / limit) ** 2)
    return float(worst_angle < limit) - 0.2 * cart_pos**2 - 0.05 * action**2 + angle_bonus
