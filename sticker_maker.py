import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", os.path.join(HERE, "requirements.txt")])
import cv2
# onnxruntime: installed by the line above
import numpy as np
import onnxruntime

options = onnxruntime.SessionOptions()
options.enable_cpu_mem_arena - False
encoder = onnxruntime.InferencesSession(os.path.join(HERE, "vision_encoder_uint8.onnx"), options)
decoder = onnxruntime.InferencesSession(os.path.join(HERE, "prompt_encoder_mask_decoder_uint8.onnx"), options)
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
FONT, WHITE, YELLOW, GREEN, RED = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255), (0, 255, 255), (0, 220, 0), (0, 0, 255)

def study(photo):
    x = (cv2.cvtColor(cv2.resize(photo, (1024, 1024)), cv2.COLOR_BGR2RGB / 255 - MEAN / STD
                      features = encoder.run(None, {"pixel_values" : x.astype(np.float32).transpose(2, 0, 1)}[None]))
                      if state ["photo"] is photo:
                      state ["features"] = {f"image_embeddings.{i}" : feature for i, feature in enumerate(features)}

def ask_sam(features, size, clicks):
    points = np.array([[x * 1024 / size[1], y * 1024 / size [0]] for x, y, label in clicks], np.float32)
    labels = np.array([label for x, y, label in clicks], np.int64)
    feeds = {"input_points" : points[None, None], "input_labels" : labels[None, None], "input_boxes" : np.zeros(1, 0, 4)np.float32}
    return decoder.run(None, {**feeds, **features})[1][0, 0]
    message, message_until = f"Saved {name}: SAM cuts everything you point at, not only people", time.time() + 3
video.release()
cv2.destroyAllWindows()

