import math

def your_reward_function(cart_pos, angle1, angle2, cart_linear_vel, angle1_vel, angle2_vel, action):
    sigma = math.radians(12)
    angle_reward = math.exp(-(angle1**2 + angle2**2)/(2*sigma**2))
    alive = float(abs(angle1) < math.pi/18 and abs(angle2) < math.pi/18)
    return (angle_reward + 0.2*alive - 0.2*cart_pos**2
            - 0.02*cart_linear_vel**2 - 0.01*(angle1_vel**2+angle2_vel**2)
            - 0.05*action**2)
