"""Compare DeskForge resolutions on a synthetic screen. Never sends input or captures the desktop."""
from dataclasses import replace
from statistics import median
import threading

from PIL import Image, ImageDraw, ImageFont

from app.desktop_perception import DESKFORGE_VISION_PROFILE, ScreenCapturer
from backends.deskforge import DeskForgePolicy
from cua_protocol import AgentObservation


def main():
    screen = Image.new("RGB", (1920, 1080), "#f5f6fa")
    draw = ImageDraw.Draw(screen)
    labels = ["Overview", "Projects", "Settings", "Reports", "Archive", "Members"]
    boxes = {}
    for i, name in enumerate(labels):
        x, y = 150 + (i % 3) * 590, 235 + (i // 3) * 445
        boxes[name] = (x, y, x+200, y+56)
        draw.rounded_rectangle(boxes[name], radius=6, fill="#163ca7")
        draw.text((x+100, y+28), name, font=ImageFont.truetype("segoeui.ttf", 22),
                  anchor="mm", fill="white")
    policy = DeskForgePolicy()
    stop = threading.Event()
    try:
        policy.warm(stop)
        print("CPU vision:", policy.no_mmproj_offload)
        for pixels in (1327104, 589824, 921600):
            profile = replace(DESKFORGE_VISION_PROFILE, max_pixels=pixels)
            cap = ScreenCapturer(profile=profile, grab_fn=lambda _: screen)
            frame = cap.capture((0, 0, *screen.size), dpi_scale=1)
            times, hits = [], 0
            for name in labels:
                obs = AgentObservation("bench", 1, 1, 10, f"Click {name}", "test.exe",
                                       "Dashboard", (500, 500), frame)
                action, = policy.decide(obs, stop)
                left, top, right, bottom = boxes[name]
                hits += int(action.op == "click" and left <= action.x*1.92 <= right
                            and top <= action.y*1.08 <= bottom)
                times.append(policy.last_stats["total_ms"])
            print(frame.width, frame.height, "median ms", median(times), "hits", hits, "/", len(labels))
            cap.close()
    finally:
        policy.close()


if __name__ == "__main__":
    main()
