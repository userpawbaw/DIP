import math


def your_reward_function(cart_pos, pole_angle, cart_linear_vel, pole_angle_vel, action):
    return math.exp(-((pole_angle / 3)**2 + cart_pos**2))
