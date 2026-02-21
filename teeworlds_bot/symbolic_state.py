# symbolic_state.py
import numpy as np

def get_symbolic_state(masks, player_pos, direction, action_history=None, history_len=5):
    h, w = masks['solid'].shape[:2]
    px, py = player_pos

    distances = [30, 60, 90]
    angles = 8
    angle_step = 2 * np.pi / angles
    base_angles = np.arange(angles) * angle_step

    state_grid = np.zeros((4, angles, len(distances)), dtype=np.float32)

    for i_dist, dist in enumerate(distances):
        for i_angle, angle in enumerate(base_angles):
            tx = int(px + dist * np.cos(angle))
            ty = int(py + dist * np.sin(angle))

            if 0 <= tx < w and 0 <= ty < h:
                if masks['freeze_blocks'][ty, tx] > 0:
                    block_type = 3
                elif masks['unhookable_walls'][ty, tx] > 0:
                    block_type = 2
                elif masks['hookable_walls'][ty, tx] > 0:
                    block_type = 1
                else:
                    block_type = 0
            else:
                block_type = 0

            state_grid[block_type, i_angle, i_dist] = 1.0

    main_part = state_grid.flatten()

    dir_one_hot = {
        'up':    [1,0,0,0],
        'down':  [0,1,0,0],
        'left':  [0,0,1,0],
        'right': [0,0,0,1]
    }
    direction_vector = dir_one_hot.get(direction, [0,0,0,0])

    if action_history is None:
        action_history = []
    padded_history = list(action_history)[-history_len:]
    while len(padded_history) < history_len:
        padded_history.insert(0, [0,0,0])
    history_vector = np.array(padded_history).flatten()

    wall_ahead = 0
    if direction == 'right':
        check_x = px + 20
        check_y = py
    elif direction == 'left':
        check_x = px - 20
        check_y = py
    elif direction == 'up':
        check_x = px
        check_y = py - 20
    elif direction == 'down':
        check_x = px
        check_y = py + 20
    else:
        check_x, check_y = px, py
    if 0 <= check_x < w and 0 <= check_y < h:
        if masks['solid'][check_y, check_x] > 0:
            wall_ahead = 1

    freeze_below = 0
    check_y_below = py + 10
    if 0 <= px < w and 0 <= check_y_below < h:
        if masks['freeze_blocks'][check_y_below, px] > 0:
            freeze_below = 1

    freeze_ahead = 0
    if direction == 'right':
        check_x = px + 20
        check_y = py + 10
    elif direction == 'left':
        check_x = px - 20
        check_y = py + 10
    elif direction == 'up':
        check_x = px
        check_y = py - 10
    elif direction == 'down':
        check_x = px
        check_y = py + 30
    else:
        check_x, check_y = px, py+10
    if 0 <= check_x < w and 0 <= check_y < h:
        if masks['freeze_blocks'][check_y, check_x] > 0:
            freeze_ahead = 1

    flags = np.array([wall_ahead, freeze_below, freeze_ahead], dtype=np.float32)

    full_state = np.concatenate([main_part, direction_vector, history_vector, flags])
    return full_state.astype(np.float32)