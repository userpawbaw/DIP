import math

def your_reward_function(cart_pos, angle1, angle2, cart_linear_vel, angle1_vel, angle2_vel, action):
    alive = float(abs(angle1) < math.pi/18 and abs(angle2) < math.pi/18)
    return alive - 0.6*cart_pos**2 - 0.05*action**2

