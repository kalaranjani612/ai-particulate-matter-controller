"""Camera-based road and pothole classification with Raspberry Pi OLED output.

This script is the vision/display component shared for the particulate-matter
controller prototype. It does not itself control the suction blower or motors.
"""

import time
import cv2
import numpy as np
import tflite_runtime.interpreter as tflite
import board
import busio
import adafruit_ssd1306
from PIL import Image, ImageDraw


# ----------------------------- Configuration -----------------------------
CAMERA_INDEX = 0
MODEL_DIR = "models"
POTHOLE_MODEL = f"{MODEL_DIR}/pothole_classifier.tflite"
ROAD_MODEL = f"{MODEL_DIR}/road_type_classifier.tflite"
ROAD_LABELS = ["Smooth", "Dusty", "Rough"]
POTHOLE_THRESHOLD = 0.5
WINDOW_NAME = "Road Classification System"


# ------------------------------- OLED setup -------------------------------
i2c = busio.I2C(board.SCL, board.SDA)
oled = adafruit_ssd1306.SSD1306_I2C(128, 64, i2c)
oled.fill(0)
oled.show()


def load_interpreter(model_path):
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details()[0], interpreter.get_output_details()[0]


def prepare_input(frame, input_detail):
    """Resize and convert a BGR camera frame to the model's input tensor."""
    shape = input_detail["shape"]
    if len(shape) != 4:
        raise ValueError(f"Expected a 4D image input, got shape {shape}")

    height, width = int(shape[1]), int(shape[2])
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height))
    dtype = input_detail["dtype"]

    if np.issubdtype(dtype, np.floating):
        tensor = resized.astype(dtype) / 255.0
    else:
        scale, zero_point = input_detail.get("quantization", (0.0, 0))
        if scale:
            tensor = resized.astype(np.float32) / 255.0
            tensor = np.round(tensor / scale + zero_point)
        else:
            tensor = resized
        limits = np.iinfo(dtype)
        tensor = np.clip(tensor, limits.min, limits.max).astype(dtype)

    return np.expand_dims(tensor, axis=0)


def run_model(interpreter, input_detail, output_detail, frame):
    tensor = prepare_input(frame, input_detail)
    interpreter.set_tensor(input_detail["index"], tensor)
    interpreter.invoke()
    return interpreter.get_tensor(output_detail["index"])


def decode_pothole(output):
    """Decode a binary sigmoid output or a two-class output.

    Assumption based on the originally shared implementation: for a single
    output value, values above 0.5 indicate a pothole. For two values, the
    higher-scoring class is treated as index 1 = pothole.
    """
    scores = np.asarray(output).reshape(-1)
    if scores.size == 1:
        confidence = float(scores[0])
        return confidence >= POTHOLE_THRESHOLD, confidence
    if scores.size == 2:
        index = int(np.argmax(scores))
        return index == 1, float(scores[index])
    raise ValueError(f"Unexpected pothole model output shape: {np.asarray(output).shape}")


def decode_road(output):
    scores = np.asarray(output).reshape(-1)
    if scores.size != len(ROAD_LABELS):
        raise ValueError(
            f"Road model returned {scores.size} values; expected {len(ROAD_LABELS)} "
            f"for labels {ROAD_LABELS}. Check the model's class order/output."
        )
    return ROAD_LABELS[int(np.argmax(scores))]


def show_on_oled(pothole_result, road_result):
    image = Image.new("1", (128, 64))
    draw = ImageDraw.Draw(image)
    draw.text((0, 8), f"Pothole: {pothole_result}", fill=255)
    draw.text((0, 30), f"Road: {road_result}", fill=255)
    oled.image(image)
    oled.show()


def main():
    pothole_interpreter, p_input, p_output = load_interpreter(POTHOLE_MODEL)
    road_interpreter, r_input, r_output = load_interpreter(ROAD_MODEL)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera frame could not be read; stopping.")
                break

            pothole_output = run_model(
                pothole_interpreter, p_input, p_output, frame
            )
            has_pothole, pothole_confidence = decode_pothole(pothole_output)
            pothole_result = "YES" if has_pothole else "NO"

            road_output = run_model(road_interpreter, r_input, r_output, frame)
            road_result = decode_road(road_output)

            # Apply the pothole override after road classification so it is not
            # overwritten by the road model result.
            if has_pothole:
                road_result = "Rough"

            cv2.putText(
                frame, f"Pothole: {pothole_result} ({pothole_confidence:.2f})",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            cv2.putText(
                frame, f"Road: {road_result}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2
            )
            cv2.imshow(WINDOW_NAME, frame)
            show_on_oled(pothole_result, road_result)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        oled.fill(0)
        oled.show()


if __name__ == "__main__":
    main()
