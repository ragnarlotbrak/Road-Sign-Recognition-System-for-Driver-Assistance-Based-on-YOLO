"""Synthetic smoke-test video: one drawn sign comes closer and leaves the frame. It is not evaluation data.

Usage: python poc/make_demo_video.py out.mp4 [STOP or a speed limit, for example 40] [frames per second, default 30]
"""
import sys

import cv2
import numpy as np

W, H = 1280, 720
FPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30


def background():
    img = np.zeros((H, W, 3), np.uint8)
    img[:400] = np.linspace((235, 190, 150), (245, 230, 215), 400)[:, None]
    img[400:] = (70, 120, 80)
    cv2.fillPoly(img, [np.array([[600, 400], [680, 400], [1150, H], [130, H]])], (85, 85, 85))
    cv2.line(img, (640, 420), (640, H), (240, 240, 240), 6)
    return img


def draw_stop(img, x, y, r):
    cv2.rectangle(img, (x - r // 12 - 1, y), (x + r // 12 + 1, y + 5 * r), (150, 150, 150), -1)
    for scale, colour in ((1.0, (255, 255, 255)), (0.92, (30, 30, 190))):
        a = np.pi / 8 + np.arange(8) * np.pi / 4
        pts = np.stack([x + r * scale * np.cos(a), y + r * scale * np.sin(a)], 1).astype(np.int32)
        cv2.fillPoly(img, [pts], colour, cv2.LINE_AA)
    font, size, thick = cv2.FONT_HERSHEY_SIMPLEX, r / 38, max(1, r // 9)
    (tw, th), _ = cv2.getTextSize("STOP", font, size, thick)
    cv2.putText(img, "STOP", (x - tw // 2, y + th // 2), font, size, (255, 255, 255), thick, cv2.LINE_AA)


def draw_limit(img, x, y, r, number):
    cv2.rectangle(img, (x - r // 12 - 1, y), (x + r // 12 + 1, y + 5 * r), (150, 150, 150), -1)
    cv2.circle(img, (x, y), r, (30, 30, 200), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), int(r * 0.78), (255, 255, 255), -1, cv2.LINE_AA)
    font, size, thick = cv2.FONT_HERSHEY_SIMPLEX, r / 26, max(1, r // 6)
    (tw, th), _ = cv2.getTextSize(number, font, size, thick)
    cv2.putText(img, number, (x - tw // 2, y + th // 2), font, size, (20, 20, 20), thick, cv2.LINE_AA)


sign = sys.argv[2] if len(sys.argv) > 2 else "STOP"
out = cv2.VideoWriter(sys.argv[1], cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(8 * FPS):
    frame = background()
    t = i / FPS
    if 2 <= t < 6:  # visible from second 2 to second 6
        k = 1 / (4.6 - (t - 2))
        place = int(700 + 330 * k), int(380 - 110 * k), int(14 + 60 * k)
        draw_stop(frame, *place) if sign == "STOP" else draw_limit(frame, *place, sign)
    out.write(frame)
out.release()
