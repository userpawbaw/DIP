import math


def your_reward_function(cart_pos, pole_angle, cart_linear_vel, pole_angle_vel, action):
    height = (1 + math.cos(pole_angle)) / 2
    # Rotational kinetic energy divided by the bottom-to-top potential rise.
    inertia = 0.64042427
    mass = 5.01859164
    energy = height + inertia * pole_angle_vel**2 / (4 * mass * 9.81 * 0.3)
    near_target = max(0.0, 1 - abs(energy - 1))
    upright = float(abs(pole_angle) < math.pi / 18)
    return upright + 0.5 * near_target - 0.2 * cart_pos**2 - 0.05 * action**2
