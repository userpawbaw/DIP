import math


def your_reward_function(cart_pos, pole_angle, cart_linear_vel, pole_angle_vel, action):
    height = (1 + math.cos(pole_angle)) / 2
    upright = float(abs(pole_angle) < math.pi / 18)
    return upright + 0.5 * height - 0.2 * cart_pos**2 - 0.05 * action**2
