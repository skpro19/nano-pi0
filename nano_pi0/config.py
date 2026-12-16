ROBOT_STATE_DIM = 10

# 7-dim raw action input for LIBERO's OSC_POSE controller.
# The stored values are unscaled; robosuite's controller clips and scales them:
# | 0:3 | Position delta, scaled to +/-0.05 m per component |
# | 3:6 | World-frame axis-angle rotation delta, scaled to +/-0.5 rad per component |
# | 6   | Gripper command (-1 open, +1 close) |
ACTION_DIM = 7

ACTION_CHUNK_SIZE = 50 

# action expert params
DECODER_LAYERS = 10 
D_MODEL = 128 

# constants
EPS = 1e-8