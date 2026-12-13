# AI-Controlled Rubberized Particulate Matter Controller

A Raspberry Pi-based, four-wheeled prototype exploring road-condition recognition and pothole detection as part of a mobile road-dust and particulate-matter control concept.

The repository contains the camera-based AI inference and OLED display code, the two TensorFlow Lite models used by that code, and photographs of the physical chassis prototype.

## Prototype

<table>
  <tr>
    <td align="center">
      <img src="assets/prototype-side.webp" alt="Side view of the four-wheeled prototype showing two large white wheel faces" width="100%">
      <br><strong>Side View</strong>
    </td>
    <td align="center">
      <img src="assets/prototype-front.webp" alt="Front view of the four-wheeled prototype showing the metal chassis and motors" width="100%">
      <br><strong>Front View</strong>
    </td>
  </tr>
</table>

*Original photographs of the physical four-wheel prototype.*

## What this code does

- Reads live frames from a camera connected to the Raspberry Pi.
- Runs a TensorFlow Lite pothole classifier.
- Runs a TensorFlow Lite road-type classifier with the labels `Smooth`, `Dusty`, and `Rough`.
- Displays the predictions on the camera window and a 128×64 SSD1306 OLED.
- Applies a simple rule: when the pothole classifier reports a pothole, the displayed road category is set to `Rough`.

> **Scope note:** This code covers the computer-vision inference and OLED display portion of the prototype. It does not currently implement motor control, blower control, particulate sensor acquisition, filtration control, or a measured PM2.5/PM10 reduction evaluation. Those functions should only be documented as implemented once their corresponding code and test evidence are added.

## Repository structure

```text
ai-particulate-matter-controller/
├── assets/
│   ├── prototype-front.webp
│   └── prototype-side.png
├── models/
│   ├── pothole_classifier.tflite
│   └── road_type_classifier.tflite
├── main.py
├── requirements.txt
└── README.md
```

## Hardware used by this code

- Raspberry Pi with Raspberry Pi OS
- Camera supported by OpenCV (the script defaults to camera index `0`)
- SSD1306 128×64 OLED connected over I²C
- Four-wheel prototype chassis (shown in the photographs)

The chassis photographs do not establish the exact motor driver, fan, sensor, or power configuration. Add those part numbers and wiring details after confirming the final hardware build.

## Software

- Python
- OpenCV
- NumPy
- TensorFlow Lite Runtime
- Adafruit Blinka and CircuitPython SSD1306 driver
- Pillow

## Setup

1. Clone this repository:

   ```bash
   git clone https://github.com/kalaranjani612/ai-particulate-matter-controller.git
   cd ai-particulate-matter-controller
   ```

2. Create and activate a virtual environment (use a Python version supported by the TensorFlow Lite Runtime package available for your Raspberry Pi OS):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies. On Raspberry Pi, `tflite-runtime` and hardware libraries may need to be installed using Raspberry Pi OS-compatible packages or instructions rather than a generic pip install:

   ```bash
   pip install -r requirements.txt
   ```

4. Enable I²C on the Raspberry Pi and connect the SSD1306 OLED using the correct pins for your board.

5. Connect the camera and check that it is available at camera index `0`.

6. Run:

   ```bash
   python main.py
   ```

Press `q` in the camera window to exit.

## Model and preprocessing assumptions

The original shared code used 224×224 RGB images, scaled to the range 0–1, and treated the pothole model's first output value as a binary confidence score with a threshold of `0.5`. This implementation reads the input tensor dimensions and data type from each TFLite model, then resizes and prepares the image accordingly.

The pothole decoder supports either a single sigmoid-style output or a two-value output where class index `1` represents pothole. The road classifier is expected to return three scores in the order `Smooth`, `Dusty`, `Rough`.

**Please verify these assumptions against the models' training code and test samples before relying on the predictions.** The model files are included as supplied; their accuracy and class mapping have not been independently validated here.

## Current limitations

- No automated evaluation report or verified accuracy metrics are included.
- The road labels and pothole class mapping should be checked against the original training pipeline.
- Camera calibration, lighting variation, motion blur, and real-road testing may affect predictions.
- The OLED and camera setup must match the Raspberry Pi wiring and software environment.
- This repository does not yet contain the mechanical control or particulate filtration control software.

## Future improvements

- Add the verified training scripts, dataset references, and evaluation metrics.
- Add wiring diagrams and a bill of materials for the complete prototype.
- Integrate and document motor, blower, and sensor-control modules.
- Log model predictions and environmental sensor readings for field testing.
- Evaluate road classification and pothole detection on a held-out dataset and real-road footage.

## Author

**Kala Ranjani R.R.**

- GitHub: [@kalaranjani612](https://github.com/kalaranjani612)
- Portfolio: [kalaranjani612.github.io](https://kalaranjani612.github.io)
- LinkedIn: [Kala Ranjani](https://www.linkedin.com/in/kala-ranjani-r-r-bb331924b/)

---

*Built as an academic prototype exploring AI-assisted road-condition awareness and particulate-matter control.*
