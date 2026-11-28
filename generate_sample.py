import argparse
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent


def create_sample(output_path: Path) -> None:
    image = np.full((540, 900, 3), (225, 230, 235), dtype=np.uint8)
    cv2.rectangle(image, (0, 390), (900, 540), (80, 85, 90), -1)
    cv2.line(image, (0, 465), (900, 465), (240, 240, 240), 5)

    cv2.polylines(
        image,
        [np.array([(140, 360), (205, 235), (315, 175), (585, 175), (695, 240), (760, 360)])],
        True,
        (170, 75, 35),
        8,
    )
    cv2.fillPoly(
        image,
        [np.array([(140, 360), (205, 235), (315, 175), (585, 175), (695, 240), (760, 360)])],
        (170, 75, 35),
    )
    cv2.fillPoly(image, [np.array([(290, 225), (350, 190), (440, 190), (440, 250)])], (220, 220, 215))
    cv2.fillPoly(image, [np.array([(460, 190), (550, 190), (610, 225), (610, 250), (460, 250)])], (220, 220, 215))
    cv2.circle(image, (260, 360), 62, (35, 35, 35), -1)
    cv2.circle(image, (650, 360), 62, (35, 35, 35), -1)
    cv2.circle(image, (260, 360), 30, (160, 165, 170), -1)
    cv2.circle(image, (650, 360), 30, (160, 165, 170), -1)

    cv2.rectangle(image, (300, 300), (610, 390), (20, 20, 20), -1)
    cv2.rectangle(image, (306, 306), (604, 384), (245, 245, 245), -1)
    cv2.putText(
        image,
        "DL 01 AB 1234",
        (320, 356),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (25, 25, 25),
        2,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not create sample image at {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a synthetic car image with a license plate.")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "samples" / "car.jpg")
    args = parser.parse_args()
    create_sample(args.output)
    print(f"Sample image created at {args.output}")


if __name__ == "__main__":
    main()
