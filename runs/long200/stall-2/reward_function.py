"""Experimental bounded stall cost for the seven-argument reward callback."""
import math


def your_reward_function(cart_pos, angle1, angle2, cart_linear_vel, angle1_vel, angle2_vel, action):
    limit = math.pi / 18
    worst = max(abs(angle1), abs(angle2))
    base = float(worst < limit) - 0.6 * cart_pos**2 - 0.05 * action**2
    upright = math.exp(-0.5 * (worst / limit)**2)
    excess = max(0., abs(cart_pos) - 0.02)
    inward = -math.copysign(1., cart_pos) * cart_linear_vel
    progress = min(1., max(0., inward / 0.05))
    return base - 0.004 * upright * min(1., excess / 0.08) * (1. - progress)
