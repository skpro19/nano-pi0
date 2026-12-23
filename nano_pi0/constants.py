# data.py constants

# 9-dim raw robot state recorded in LIBERO demos.
# | 0:2 | Gripper finger joint positions |
# | 2:5 | End-effector world position (x, y, z), in meters |
# | 5:9 | End-effector orientation quaternion (x, y, z, w) |
ROBOT_STATE_DIM: int = 9

# 7-dim raw action input for LIBERO's OSC_POSE controller.
# The stored values are unscaled; robosuite's controller clips and scales them:
# | 0:3 | Position delta, scaled to +/-0.05 m per component |
# | 3:6 | World-frame axis-angle rotation delta, scaled to +/-0.5 rad per component |
# | 6   | Gripper command (-1 open, +1 close) |
ACTION_DIM: int = 7



ACTION_CHUNK_SIZE: int = 50

# LIBERO HDF5 observation keys
CAMERA_OBS_KEYS: tuple[str, str] = ("agentview_rgb", "eye_in_hand_rgb")
ROBOT_STATE_OBS_KEY: str = "robot_states"

# action expert params
DECODER_NHEAD: int = 4
DECODER_LAYERS: int = 10
D_MODEL: int = 128
D_VLM: int = 960

# constants
EPS: float = 1e-8 # for numerical stability

# VLM constants
MAX_NEW_TOKENS: int = 64