# License Plate Detector

A desktop computer-vision application that highlights likely license-plate regions in vehicle images. It uses OpenCV contour detection and a Tkinter interface with image previews and annotated-result export.

This project performs **detection, not optical character recognition (OCR)**. It does not read license-plate characters or identify vehicle owners.

## Features

- Open JPG, PNG, BMP, and TIFF images
- Generate and load a synthetic sample vehicle image
- Convert images to grayscale and reduce noise with bilateral filtering
- Detect edges and rectangular contours
- Filter candidates by aspect ratio, image area, size, and rectangularity
- Remove overlapping duplicate candidates
- Highlight and number likely plate regions
- Save annotated results as PNG or JPEG
- Handle unreadable images and invalid inputs

## Technologies

- Python 3.9+
- OpenCV (`opencv-python-headless`)
- NumPy
- Pillow
- Tkinter

## Setup

Create a virtual environment and install the pinned dependencies:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The standard Python installer for Windows includes Tkinter. Tkinter may need to be installed separately on some Linux distributions.

## Run the application

```bash
python main.py
```

Select **Load Sample** to try the included image, or **Open Image** to choose your own vehicle photo. Select **Detect Plates**, review the highlighted candidates, and use **Save Result** to export the annotated image.

To recreate the sample image:

```bash
python generate_sample.py
```

## How detection works

1. Convert the image to grayscale.
2. Apply bilateral filtering to reduce noise while preserving edges.
3. Use Canny edge detection and find external and internal contours.
4. Approximate each contour and keep four-cornered candidates.
5. Filter by dimensions, width-to-height ratio, area ratio, and rectangularity.
6. Remove candidates that substantially overlap an accepted region.
7. Draw boxes and labels on a copy of the original image.

The detector uses geometric rules rather than a trained neural network. Parameters in `plate_detection/detector.py` can be adjusted for different image sizes and plate formats.

## Project structure

```text
license-plate-detector/
├── plate_detection/
│   ├── __init__.py
│   ├── app.py          # Tkinter interface, preview, and file actions
│   └── detector.py     # OpenCV detection and image I/O
├── samples/
│   └── car.jpg         # Generated synthetic vehicle image
├── generate_sample.py  # Sample-image generator
├── main.py             # Application entry point
├── requirements.txt
└── README.md
```

## Limitations and possible improvements

- Tilted, blurry, occluded, very small, or irregular plates may be missed.
- Other rectangular objects can produce false positives.
- The included sample demonstrates the workflow but is not a benchmark for real-world accuracy.
- Test with a diverse, legally obtained dataset and measure precision and recall.
- Add perspective correction and OCR with an appropriate OCR engine.
- Consider a trained object-detection model for more robust results.
- Add automated tests and application screenshots before publishing a polished portfolio release.

Only process images you have permission to use. Avoid publishing identifiable personal or vehicle information without authorization.
