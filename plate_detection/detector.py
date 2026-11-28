from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np


@dataclass(frozen=True)
class PlateRegion:
    x: int
    y: int
    width: int
    height: int
    aspect_ratio: float

    @property
    def bounds(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.width, self.y + self.height


@dataclass(frozen=True)
class DetectionResult:
    annotated_image: np.ndarray
    regions: List[PlateRegion]


def load_image(image_path: Union[str, Path]) -> np.ndarray:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise ValueError(f"Image not found: {image_path}")
    try:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error) as error:
        raise ValueError(f"Could not read image: {image_path}") from error
    if image is None:
        raise ValueError(f"Unsupported or damaged image: {image_path}")
    return image


def save_image(image_path: Union[str, Path], image: np.ndarray) -> None:
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    extension = image_path.suffix or ".png"
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise ValueError(f"Could not encode image as {extension}")
    encoded.tofile(str(image_path))


def _overlaps_existing(region: PlateRegion, accepted: List[PlateRegion]) -> bool:
    left1, top1, right1, bottom1 = region.bounds
    area = region.width * region.height
    for other in accepted:
        left2, top2, right2, bottom2 = other.bounds
        intersection_width = max(0, min(right1, right2) - max(left1, left2))
        intersection_height = max(0, min(bottom1, bottom2) - max(top1, top2))
        intersection = intersection_width * intersection_height
        smaller_area = min(area, other.width * other.height)
        if smaller_area and intersection / smaller_area > 0.75:
            return True
    return False


def detect_license_plates(image: np.ndarray) -> DetectionResult:
    if image is None or image.size == 0 or len(image.shape) != 3:
        raise ValueError("A valid color image is required.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(filtered, 30, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    image_area = image.shape[0] * image.shape[1]
    regions = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approximation) != 4:
            continue

        x, y, width, height = cv2.boundingRect(approximation)
        if height == 0 or width < 60 or height < 18:
            continue
        aspect_ratio = width / height
        area_ratio = (width * height) / image_area
        contour_area = cv2.contourArea(approximation)
        rectangularity = contour_area / (width * height)
        if not 2.2 <= aspect_ratio <= 6.5:
            continue
        if not 0.0005 <= area_ratio <= 0.2 or rectangularity < 0.45:
            continue

        region = PlateRegion(x, y, width, height, round(aspect_ratio, 2))
        if not _overlaps_existing(region, regions):
            regions.append(region)
        if len(regions) == 10:
            break

    regions.sort(key=lambda region: (region.y, region.x))
    annotated = image.copy()
    for index, region in enumerate(regions, start=1):
        cv2.rectangle(
            annotated,
            (region.x, region.y),
            (region.x + region.width, region.y + region.height),
            (0, 220, 0),
            3,
        )
        cv2.putText(
            annotated,
            f"Plate {index}",
            (region.x, max(25, region.y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 180, 0),
            2,
        )
    return DetectionResult(annotated_image=annotated, regions=regions)
