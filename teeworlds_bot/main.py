# main.py
import cv2
import time
import threading
import keyboard
import screen
import detector
import bot
import symbolic_state
import win32api
import numpy as np
from collections import deque

SCALE = 0.5
SHOW_WINDOWS = True

running = True
paused = False
recording = False
ai_mode = False

frame_count = 0
last_fps_time = time.time()

user_action_history = deque(maxlen=bot.HISTORY_LEN)

def get_key_state(key_code):
    return 1 if (win32api.GetAsyncKeyState(key_code) & 0x8000) != 0 else 0

def hotkey_listener():
    global running, paused, recording, ai_mode
    print("Управление:")
    print("  F6 - выход")
    print("  F7 - пауза")
    print("  F8 - начать/остановить запись данных")
    print("  F9 - переключить режим ИИ (вкл/выкл)")

    while running:
        if keyboard.is_pressed('F6'):
            running = False
            print("Выход по F6")
            break
        if keyboard.is_pressed('F7'):
            paused = not paused
            print(f"Пауза: {'вкл' if paused else 'выкл'}")
            time.sleep(0.3)
        if keyboard.is_pressed('F8'):
            if not bot.ai_mode:
                if not recording:
                    user_action_history.clear()
                    bot.collector.start_recording()
                    recording = True
                else:
                    bot.collector.stop_recording()
                    bot.collector.save_to_file("training_data.h5")
                    recording = False
            else:
                print("Запись невозможна в режиме ИИ")
            time.sleep(0.3)
        if keyboard.is_pressed('F9'):
            if not bot.ai_mode:
                bot.load_model("models/imitation_model.pth")
            else:
                bot.ai_mode = False
                print("Режим ИИ ВЫКЛЮЧЕН")
            time.sleep(0.3)
        time.sleep(0.1)

def main():
    global running, paused, recording, ai_mode, frame_count, last_fps_time

    print("Запуск программы анализа DDNet...")
    segmenter = detector.ColorSegmenter()
    print("Сегментатор загружен.")

    listener_thread = threading.Thread(target=hotkey_listener, daemon=True)
    listener_thread.start()

    current_direction = 'right'

    while running:
        if paused:
            time.sleep(0.1)
            continue

        t0 = time.time()

        img = screen.capture_window("DDNet Client")
        t1 = time.time()
        if img is None:
            print("Окно DDNet не найдено.")
            time.sleep(2)
            continue

        small_img = cv2.resize(img, (0, 0), fx=SCALE, fy=SCALE)
        t1b = time.time()

        masks_small = segmenter.get_masks(small_img)
        t2 = time.time()

        if SHOW_WINDOWS and (not recording or bot.ai_mode):
            masks = {}
            for k, v in masks_small.items():
                masks[k] = cv2.resize(v, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

            overlay = img.copy()
            overlay[:, :, 2] = cv2.addWeighted(overlay[:, :, 2], 1.0, masks['hookable_walls'], 0.5, 0)
            overlay[:, :, 0] = cv2.addWeighted(overlay[:, :, 0], 1.0, masks['unhookable_walls'], 0.5, 0)
            overlay[:, :, 2] = cv2.addWeighted(overlay[:, :, 2], 1.0, masks['freeze_blocks'], 0.5, 0)
            overlay[:, :, 0] = cv2.addWeighted(overlay[:, :, 0], 1.0, masks['freeze_blocks'], 0.5, 0)
            cv2.imshow("DDNet Segmentation", overlay)

            analysis_img = bot.decide_action(masks, img.shape, direction=current_direction, visualize=True)
            if analysis_img is not None:
                cv2.imshow("Analysis", analysis_img)

        t3 = time.time()

        if recording and not bot.ai_mode:
            left = get_key_state(0x41)
            right = get_key_state(0x44)
            jump = get_key_state(0x20)
            action_mask = [left, right, jump]

            user_action_history.append(action_mask)

            center_small = (int(img.shape[1] // 2 * SCALE), int(img.shape[0] // 2 * SCALE))
            solid_small = cv2.bitwise_or(masks_small['hookable_walls'], masks_small['unhookable_walls'])
            masks_small['solid'] = solid_small

            state = symbolic_state.get_symbolic_state(masks_small, center_small, current_direction,
                                                      action_history=list(user_action_history),
                                                      history_len=bot.HISTORY_LEN)
            bot.collector.add_frame(state, action_mask)

        t4 = time.time()

        # (комментарий для отладки)
        # frame_count += 1
        # if time.time() - last_fps_time >= 1.0:
        #     print(f"FPS: {frame_count}")
        #     frame_count = 0
        #     last_fps_time = time.time()

        if cv2.waitKey(1) & 0xFF == 27:
            running = False
            break

        time.sleep(0.001)

    cv2.destroyAllWindows()
    if recording:
        bot.collector.stop_recording()
        bot.collector.save_to_file()
    print("Программа завершена.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nВыход по Ctrl+C")
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"Ошибка: {e}")
        cv2.destroyAllWindows()