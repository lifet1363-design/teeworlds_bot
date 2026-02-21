# tile_state.py
import numpy as np
import cv2

# ---------- Параметры ----------
TILE_SIZE = 32
VIEW_RADIUS = 12
NUM_TYPES = 4

TYPE_EMPTY = 0
TYPE_HOOKABLE = 1
TYPE_UNHOOKABLE = 2
TYPE_FREEZE = 3

def pixel_to_tile(px, py, tile_size=TILE_SIZE):
    return px // tile_size, py // tile_size

def get_tile_votes(masks, player_pos, tile_size=TILE_SIZE, radius=VIEW_RADIUS):
    """
    Возвращает карту голосов (количество точек каждого типа) для каждого тайла.
    Использует медианную фильтрацию и 25 точек внутри тайла.
    """
    h, w = masks['hookable_walls'].shape[:2]
    px, py = player_pos

    # Медианная фильтрация (ядро 3)
    masks_filtered = {}
    for key in ['hookable_walls', 'unhookable_walls', 'freeze_blocks']:
        mask_uint8 = masks[key].astype(np.uint8)
        masks_filtered[key] = cv2.medianBlur(mask_uint8, 3)

    center_tile_x, center_tile_y = pixel_to_tile(px, py, tile_size)

    min_tile_x = center_tile_x - radius
    max_tile_x = center_tile_x + radius
    min_tile_y = center_tile_y - radius
    max_tile_y = center_tile_y + radius

    votes_map = np.zeros((2*radius+1, 2*radius+1, NUM_TYPES), dtype=np.float32)

    # 5x5 точек внутри тайла (равномерно)
    sample_offsets = []
    for i in range(5):
        for j in range(5):
            sample_offsets.append(((i + 0.5) / 5, (j + 0.5) / 5))

    for tile_x in range(min_tile_x, max_tile_x+1):
        for tile_y in range(min_tile_y, max_tile_y+1):
            x1 = tile_x * tile_size
            y1 = tile_y * tile_size
            x2 = min(x1 + tile_size, w)
            y2 = min(y1 + tile_size, h)
            if x1 >= w or y1 >= h:
                continue

            votes = [0, 0, 0, 0]

            for fx, fy in sample_offsets:
                px_sample = int(x1 + fx * (x2 - x1 - 1))
                py_sample = int(y1 + fy * (y2 - y1 - 1))
                if px_sample >= w or py_sample >= h:
                    continue

                if masks_filtered['freeze_blocks'][py_sample, px_sample] > 0:
                    votes[TYPE_FREEZE] += 1
                elif masks_filtered['unhookable_walls'][py_sample, px_sample] > 0:
                    votes[TYPE_UNHOOKABLE] += 1
                elif masks_filtered['hookable_walls'][py_sample, px_sample] > 0:
                    votes[TYPE_HOOKABLE] += 1
                else:
                    votes[TYPE_EMPTY] += 1

            local_x = tile_x - min_tile_x
            local_y = tile_y - min_tile_y
            votes_map[local_y, local_x] = votes

    return votes_map

def votes_to_tile_map(votes_map):
    """Преобразует карту голосов в one-hot карту по большинству."""
    tile_map = np.zeros_like(votes_map)
    max_indices = np.argmax(votes_map, axis=2)
    for i in range(votes_map.shape[0]):
        for j in range(votes_map.shape[1]):
            tile_map[i, j, max_indices[i, j]] = 1.0
    return tile_map

def tile_map_to_vector(tile_map, direction, action_history, history_len=5):
    flat_tile = tile_map.flatten()

    dir_one_hot = {
        'up':    [1, 0, 0, 0],
        'down':  [0, 1, 0, 0],
        'left':  [0, 0, 1, 0],
        'right': [0, 0, 0, 1]
    }
    direction_vector = dir_one_hot.get(direction, [0, 0, 0, 0])

    if action_history is None:
        action_history = []
    padded_history = list(action_history)[-history_len:]
    while len(padded_history) < history_len:
        padded_history.insert(0, [0, 0, 0])
    history_vector = np.array(padded_history).flatten()

    return np.concatenate([flat_tile, direction_vector, history_vector]).astype(np.float32)