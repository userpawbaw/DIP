import math

def your_reward_function(cart_pos, angle1, angle2, cart_linear_vel, angle1_vel, angle2_vel, action):
    # Requires confirmation that angle velocities are absolute-angle derivatives.
    sigma, tau = math.radians(15), 0.10
    pred1, pred2 = angle1+tau*angle1_vel, angle2+tau*angle2_vel
    current = math.exp(-(angle1**2+angle2**2)/(2*sigma**2))
    future = math.exp(-(pred1**2+pred2**2)/(2*sigma**2))
    relative = math.atan2(math.sin(angle2-angle1), math.cos(angle2-angle1))
    stability = current*future
    predicted_x = cart_pos+0.15*cart_linear_vel
    return (0.6*current+0.6*future-(0.03+0.17*stability)*cart_pos**2
            -(0.01+0.04*stability)*action**2-0.05*relative**2
            -0.005*(angle1_vel**2+angle2_vel**2)-2*max(0.,abs(predicted_x)-0.7)**2)
