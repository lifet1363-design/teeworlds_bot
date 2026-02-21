# bot.py
import cv2
import numpy as np
import pydirectinput
import time
import torch
import os
from collections import deque
from data_collector import DataCollector
from model import ImitationModel
import tile_state

collector = DataCollector()
model = None
ai_mode = False

HISTORY_LEN = 5
TILE_MAP_SIZE = (2*tile_state.VIEW_RADIUS+1)**2 * tile_state.NUM_TYPES
STATE_SIZE = TILE_MAP_SIZE + 4 + HISTORY_LEN * 3

ACTION_NAMES = ['влево', 'вправо', 'прыжок']
action_history = deque(maxlen=HISTORY_LEN)

# Временное сглаживание голосов
prev_votes = None
SMOOTHING_ALPHA = 0.7   # вес предыдущего кадра (0.0 - нет сглаживания, 1.0 - полная заморозка)

def load_model(model_path="models/imitation_model.pth"):
    global model, ai_mode
    if not os.path.exists(model_path):
        print(f"⚠️ Файл модели {model_path} не найден.")
        return False
    model = ImitationModel(input_size=STATE_SIZE)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    ai_mode = True
    print(f"✅ Модель загружена из {model_path}, режим ИИ включён")
    return True

def action_mask_to_keys(action_mask):
    pydirectinput.keyUp('a')
    pydirectinput.keyUp('d')
    pydirectinput.keyUp('space')
    if action_mask[0]:
        pydirectinput.keyDown('a')
    if action_mask[1]:
        pydirectinput.keyDown('d')
    if action_mask[2]:
        pydirectinput.keyDown('space')

def restart():
    print("💀 Фриз! Нажимаю R для рестарта.")
    pydirectinput.keyDown('r')
    time.sleep(0.1)
    pydirectinput.keyUp('r')
    time.sleep(0.5)
    action_history.clear()
    global prev_votes
    prev_votes = None

def is_on_freeze(masks, center):
    cx, cy = center
    h, w = masks['freeze_blocks'].shape[:2]
    if 0 <= cx < w and 0 <= cy < h:
        return masks['freeze_blocks'][cy, cx] > 0
    return False

def visualize_state(masks, center, direction, action_history):
    h, w = masks['hookable_walls'].shape[:2]
    vis = np.zeros((h, w, 3), dtype=np.uint8)

    current_votes = tile_state.get_tile_votes(masks, center)
    global prev_votes
    if prev_votes is None:
        smoothed_votes = current_votes
    else:
        smoothed_votes = SMOOTHING_ALPHA * prev_votes + (1 - SMOOTHING_ALPHA) * current_votes
    # Не сохраняем prev_votes здесь, так как это только для визуализации

    tile_map = tile_state.votes_to_tile_map(smoothed_votes)

    radius = tile_state.VIEW_RADIUS
    tile_size = tile_state.TILE_SIZE
    center_tile_x, center_tile_y = tile_state.pixel_to_tile(center[0], center[1], tile_size)

    color_map = {
        tile_state.TYPE_EMPTY: (128, 128, 128),
        tile_state.TYPE_HOOKABLE: (255, 255, 255),
        tile_state.TYPE_UNHOOKABLE: (255, 255, 0),
        tile_state.TYPE_FREEZE: (64, 64, 64),
    }

    for local_y in range(2*radius+1):
        for local_x in range(2*radius+1):
            tile_type = np.argmax(tile_map[local_y, local_x])
            color = color_map[tile_type]
            tile_x = center_tile_x - radius + local_x
            tile_y = center_tile_y - radius + local_y
            x1 = tile_x * tile_size
            y1 = tile_y * tile_size
            x2 = min(x1 + tile_size, w)
            y2 = min(y1 + tile_size, h)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 1)

    cv2.circle(vis, center, 5, (0, 255, 0), -1)
    return vis

def decide_action(masks, image_shape, direction='right', visualize=False):
    global action_history, prev_votes

    h, w = image_shape[:2]
    center = (w // 2, h // 2)

    masks['solid'] = cv2.bitwise_or(masks['hookable_walls'], masks['unhookable_walls'])

    if is_on_freeze(masks, center):
        restart()
        if visualize:
            vis = visualize_state(masks, center, direction, action_history)
            return vis
        return None

    if not ai_mode or model is None:
        if visualize:
            vis = visualize_state(masks, center, direction, action_history)
            return vis
        return None

    # Получаем голоса текущего кадра
    current_votes = tile_state.get_tile_votes(masks, center)

    # Временное сглаживание
    if prev_votes is None:
        smoothed_votes = current_votes
    else:
        smoothed_votes = SMOOTHING_ALPHA * prev_votes + (1 - SMOOTHING_ALPHA) * current_votes
    prev_votes = smoothed_votes

    # Преобразуем в one-hot карту
    tile_map = tile_state.votes_to_tile_map(smoothed_votes)

    # Формируем вектор состояния
    state = tile_state.tile_map_to_vector(tile_map, direction, list(action_history), HISTORY_LEN)
    action_mask = model.predict_action(state)

    pressed = [ACTION_NAMES[i] for i, v in enumerate(action_mask) if v]
    print(f"🤖 Действие: {pressed}")

    action_mask_to_keys(action_mask)
    action_history.append(action_mask)

    if visualize:
        vis = visualize_state(masks, center, direction, action_history)
        return vis
    return None