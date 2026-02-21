# screen.py
import cv2
import numpy as np
import pygetwindow as gw
import win32gui
import mss
import time

_cached_hwnd = None
_cached_rect = None
_last_check_time = 0
_CHECK_INTERVAL = 1.0

def capture_window(window_title_substring):
    global _cached_hwnd, _cached_rect, _last_check_time

    current_time = time.time()
    if current_time - _last_check_time > _CHECK_INTERVAL or _cached_hwnd is None:
        _last_check_time = current_time
        _cached_hwnd = None
        for window in gw.getWindowsWithTitle(''):
            if window_title_substring.lower() in window.title.lower():
                _cached_hwnd = window._hWnd
                rect = win32gui.GetWindowRect(_cached_hwnd)
                _cached_rect = rect
                break
        if _cached_hwnd is None:
            return None
    else:
        rect = win32gui.GetWindowRect(_cached_hwnd)
        _cached_rect = rect

    left, top, right, bottom = _cached_rect
    width = right - left
    height = bottom - top

    with mss.mss() as sct:
        monitor = {"top": top, "left": left, "width": width, "height": height}
        sct_img = sct.grab(monitor)
        img = np.array(sct_img)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img