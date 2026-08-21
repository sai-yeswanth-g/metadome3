"""
arrow_detector.py
==================

Dimensional arrow-head detection AND dimension-line inference for CAD
drawing images.

Implements the arrow-head detection pipeline described in:
    Intwala, A. M., Kharade, K., Chaugule, R., & Magikar, A. (2016).
    "Dimensional Arrow Detection from CAD Drawings."
    Indian Journal of Science and Technology, 9(21).

...and extends it with:
    - Interactive pruning stage: displays preliminary detections on screen
      so you can drag exclusion boxes around false positives.
    - Heuristic dimension line inference handling inward, outward, 
      drawn, and inferred pairs.
"""

from __future__ import annotations

import sys
import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from preprocessor import preprocess_image
import numpy as np
import cv2

from diskcache import Cache


Box = Tuple[int, int, int, int]        # x, y, w, h
Point = Tuple[float, float]            # x, y

cache = Cache('./cache')

@dataclass
class Arrow:
    """A single detected arrow head."""
    box: Box
    kind: str                # "solid" or "line"
    centroid: Point
    tip: Point                # contour point farthest from centroid
    direction: Point          # unit vector, centroid -> tip

    @property
    def base(self) -> Point:
        """Point reflected through the centroid, opposite the tip --
        an approximation of the arrowhead's tail/base."""
        return (2 * self.centroid[0] - self.tip[0], 2 * self.centroid[1] - self.tip[1])


@dataclass
class DimensionPair:
    """A candidate dimension line between two arrows."""
    arrow_a: int              # index into DetectionResult.arrows
    arrow_b: int
    has_line: bool            # whether a real connecting line was found
    line_pts: Tuple[Point, Point]
    coverage: float           # fraction of the segment that was drawn line
    ocr_idx : int


@dataclass
class DetectionResult:
    """Container for detection output."""
    image: np.ndarray
    annotated: np.ndarray
    solid_boxes: List[Box] = field(default_factory=list)
    line_boxes: List[Box] = field(default_factory=list)
    arrows: List[Arrow] = field(default_factory=list)
    dimension_pairs: List[DimensionPair] = field(default_factory=list)
    excluded_boxes: List[Box] = field(default_factory=list)

    @property
    def all_boxes(self) -> List[Box]:
        return self.solid_boxes + self.line_boxes

    def save(self, path: str) -> None:
        cv2.imwrite(path, self.annotated)

    def summary(self) -> str:
        n_line = sum(p.has_line for p in self.dimension_pairs)
        n_inferred = len(self.dimension_pairs) - n_line
        return (
            f"{len(self.solid_boxes)} solid arrow(s), "
            f"{len(self.line_boxes)} line arrow(s); "
            f"{len(self.excluded_boxes)} false positive area(s) excluded; "
            f"{len(self.dimension_pairs)} dimension pair(s) found "
            f"({n_line} with a visible line, {n_inferred} inferred / no line)"
        )


def draw_dashed_line(
    img: np.ndarray,
    pt1: Point,
    pt2: Point,
    color,
    thickness: int = 1,
    dash_len: float = 6.0,
    gap_len: float = 4.0,
) -> None:
    """cv2 has no native dashed line -- draw one as short segments."""
    pt1 = np.array(pt1, dtype=float)
    pt2 = np.array(pt2, dtype=float)
    dist = float(np.linalg.norm(pt2 - pt1))
    if dist < 1e-3:
        return
    direction = (pt2 - pt1) / dist
    step = dash_len + gap_len
    s = 0.0
    while s < dist:
        e = min(s + dash_len, dist)
        p1 = pt1 + direction * s
        p2 = pt1 + direction * e
        cv2.line(img, tuple(p1.astype(int)), tuple(p2.astype(int)), color, thickness)
        s += step

def associate_cv_rects_to_segments(cv_rects, segments):
  associations = []

  for ocr_idx, rect in enumerate(cv_rects):
    x, y, w, h = rect

    # 1. Get the center (cx, cy) of the OpenCV rectangle
    cx = x + w / 2.0
    cy = y + h / 2.0
    p = np.array([cx, cy])

    best_seg_idx = None
    min_perp_dist = float("inf")

    for seg_idx, (p1, p2) in enumerate(segments):
      a = np.array(p1)
      b = np.array(p2)

      ab = b - a
      ab_len_sq = np.dot(ab, ab)
      if ab_len_sq == 0:
        continue

      # 2. Project center 'p' onto the line segment AB
      ap = p - a
      t = np.dot(ap, ab) / ab_len_sq

      # 3. Check if projection falls within the segment span (0 to 1)
      if 0.0 <= t <= 1.0:
        projection = a + t * ab
        perp_dist = np.linalg.norm(p - projection)

        if perp_dist < min_perp_dist:
          min_perp_dist = perp_dist
          best_seg_idx = seg_idx

    associations.append(
        {
            "ocr_index": ocr_idx,
            "segment_index": best_seg_idx,
            "distance": min_perp_dist,
        }
    )

  return associations

class ArrowDetector:
    """
    Detects dimensional arrow heads (solid and line/open style) in a
    CAD drawing image, filters out false positives via excluded bboxes,
    and infers dimension lines connecting valid arrows.
    """

    def __init__(
        self,
        min_area: float = 3,
        max_area: float = 70,
        blackhat_kernel: int = 2,
        whitehat_kernel: int = 5,
        refine_kernel: int = 3,
        dimension_angle_tolerance_deg: float = 25.0,
        dimension_min_line_coverage: float = 0.55,
        dimension_max_distance: Optional[float] = None,
    ):
        self.min_area = min_area
        self.max_area = max_area
        self.blackhat_kernel = np.ones((blackhat_kernel, blackhat_kernel), np.uint8)
        self.whitehat_kernel = np.ones((whitehat_kernel, whitehat_kernel), np.uint8)
        self.refine_kernel = np.ones((refine_kernel, refine_kernel), np.uint8)
        self.dimension_angle_tolerance_deg = dimension_angle_tolerance_deg
        self.dimension_min_line_coverage = dimension_min_line_coverage
        self.dimension_max_distance = dimension_max_distance

    # ------------------------------------------------------------------
    # Arrow-head detection pipeline steps
    # ------------------------------------------------------------------

    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        b, g, r = cv2.split(image.astype(np.float32))
        gray = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return np.clip(gray, 0, 255).astype(np.uint8)

    @staticmethod
    def threshold(gray: np.ndarray) -> np.ndarray:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    def solid_arrow_map(self, binary: np.ndarray) -> np.ndarray:
        black_hat = cv2.morphologyEx(binary, cv2.MORPH_BLACKHAT, self.blackhat_kernel)
        inverted = cv2.bitwise_not(binary)
        return cv2.subtract(inverted, black_hat)

    def line_arrow_map(self, binary: np.ndarray) -> np.ndarray:
        white_hat = cv2.morphologyEx(binary, cv2.MORPH_TOPHAT, self.whitehat_kernel)
        inverted = cv2.bitwise_not(binary)
        return cv2.subtract(inverted, white_hat)

    def refine(self, arrow_map: np.ndarray) -> np.ndarray:
        eroded = cv2.erode(arrow_map, self.refine_kernel)
        return cv2.dilate(eroded, self.refine_kernel)

    @staticmethod
    def _estimate_tip(pts: np.ndarray, centroid: np.ndarray) -> np.ndarray:
        if len(pts) < 3:
            dists = np.linalg.norm(pts - centroid, axis=1)
            return pts[int(np.argmax(dists))]

        centered = pts - pts.mean(axis=0)
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        norm = np.linalg.norm(principal)
        if norm < 1e-9:
            dists = np.linalg.norm(pts - centroid, axis=1)
            return pts[int(np.argmax(dists))]
        principal = principal / norm

        t = centered @ principal
        perp = centered - np.outer(t, principal)
        perp_dist = np.linalg.norm(perp, axis=1)

        t_med = np.median(t)
        pos_mask = t >= t_med
        neg_mask = ~pos_mask
        spread_pos = perp_dist[pos_mask].mean() if pos_mask.any() else np.inf
        spread_neg = perp_dist[neg_mask].mean() if neg_mask.any() else np.inf

        idx = int(np.argmax(t)) if spread_pos <= spread_neg else int(np.argmin(t))
        return pts[idx]

    def _extract_arrows(
        self, arrow_map: np.ndarray, kind: str, line_mask: np.ndarray
    ) -> List[Arrow]:
        contours, _ = cv2.findContours(
            arrow_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        h_img, w_img = line_mask.shape[:2]
        pad = 2
        arrows: List[Arrow] = []
        for c in contours:
            area = cv2.contourArea(c)
            if not (self.min_area < area < self.max_area):
                continue
            box = cv2.boundingRect(c)
            x, y, w, h = box
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
            crop = line_mask[y0:y1, x0:x1]
            crop_contours, _ = cv2.findContours(
                crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            if crop_contours:
                shape_c = max(crop_contours, key=cv2.contourArea)
                offset = np.array([x0, y0], dtype=float)
            else:
                shape_c = c
                offset = np.array([0.0, 0.0])

            M = cv2.moments(shape_c)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"] + offset[0]
            cy = M["m01"] / M["m00"] + offset[1]
            pts = shape_c.reshape(-1, 2).astype(float) + offset
            tip = tuple(self._estimate_tip(pts, np.array([cx, cy])))
            direction_vec = np.array(tip) - np.array([cx, cy])
            norm = np.linalg.norm(direction_vec)
            direction = tuple(direction_vec / norm) if norm > 1e-6 else (0.0, 0.0)
            arrows.append(
                Arrow(box=box, kind=kind, centroid=(cx, cy), tip=tip, direction=direction)
            )
        return arrows

    @staticmethod
    def _box_iou(b1: Box, b2: Box) -> float:
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        ix1, iy1 = max(x1, x2), max(y1, y2)
        ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        union = w1 * h1 + w2 * h2 - inter
        return inter / union if union > 0 else 0.0

    def _deduplicate_arrows(self, arrows: List[Arrow], iou_thresh: float = 0.3) -> List[Arrow]:
        used = [False] * len(arrows)
        kept: List[Arrow] = []
        for i, a in enumerate(arrows):
            if used[i]:
                continue
            group = [a]
            used[i] = True
            for j in range(i + 1, len(arrows)):
                if used[j]:
                    continue
                if self._box_iou(a.box, arrows[j].box) > iou_thresh:
                    group.append(arrows[j])
                    used[j] = True
            solids = [g for g in group if g.kind == "solid"]
            kept.append(solids[0] if solids else group[0])
        return kept

    def raw_detect_arrows(self, image: np.ndarray) -> List[Arrow]:
        """Runs the arrow extraction pipeline without dimension inference."""
        gray = self.to_grayscale(image)
        binary = self.threshold(gray)
        line_mask = cv2.bitwise_not(binary)

        solid_map = self.refine(self.solid_arrow_map(binary))
        line_map = self.refine(self.line_arrow_map(binary))

        solid_arrows = self._extract_arrows(solid_map, "solid", line_mask)
        line_arrows = self._extract_arrows(line_map, "line", line_mask)
        return self._deduplicate_arrows(solid_arrows + line_arrows)

    # ------------------------------------------------------------------
    # Stage: False Positive Exclusion
    # ------------------------------------------------------------------

    @staticmethod
    def _is_inside_exclude_box(arrow: Arrow, exclude_box: Box) -> bool:
        ex, ey, ew, eh = exclude_box
        ax, ay, aw, ah = arrow.box
        cx, cy = arrow.centroid

        if ex <= cx <= ex + ew and ey <= cy <= ey + eh:
            return True

        ix1, iy1 = max(ax, ex), max(ay, ey)
        ix2, iy2 = min(ax + aw, ex + ew), min(ay + ah, ey + eh)
        if max(0, ix2 - ix1) * max(0, iy2 - iy1) > 0:
            return True

        return False

    def filter_false_positives(
        self, arrows: List[Arrow], exclude_boxes: Optional[List[Box]] = None
    ) -> List[Arrow]:
        if not exclude_boxes:
            return arrows

        valid_arrows = []
        for arrow in arrows:
            if not any(self._is_inside_exclude_box(arrow, ebox) for ebox in exclude_boxes):
                valid_arrows.append(arrow)
        return valid_arrows

    # ------------------------------------------------------------------
    # Dimension-line inference
    # ------------------------------------------------------------------

    @staticmethod
    def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 90.0
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        return float(np.degrees(np.arccos(cos_a)))

    @staticmethod
    def _near_point(arrow: Arrow, dir_to_other: np.ndarray) -> Point:
        angle = ArrowDetector._angle_between(np.array(arrow.direction), dir_to_other)
        return arrow.tip if angle <= 90 else arrow.base

    @staticmethod
    def _line_coverage(
        line_mask: np.ndarray, pt1: Point, pt2: Point, samples: int = 40, band: int = 1
    ) -> float:
        h, w = line_mask.shape[:2]
        p1 = np.array(pt1, dtype=float)
        p2 = np.array(pt2, dtype=float)
        hits = 0
        for t in np.linspace(0.0, 1.0, samples):
            x, y = p1 + (p2 - p1) * t
            found = False
            for dx in range(-band, band + 1):
                for dy in range(-band, band + 1):
                    xi, yi = int(round(x + dx)), int(round(y + dy))
                    if 0 <= xi < w and 0 <= yi < h and line_mask[yi, xi] > 0:
                        found = True
                        break
                if found:
                    break
            if found:
                hits += 1
        return hits / samples if samples else 0.0

    # def find_dimension_pairs(
    #     self, arrows: List[Arrow], line_mask: np.ndarray
    # ) -> List[DimensionPair]:
    #     n = len(arrows)
    #     candidates = []
    #     for i in range(n):
    #         for j in range(i + 1, n):
    #             a, b = arrows[i], arrows[j]
    #             va, vb = np.array(a.centroid), np.array(b.centroid)
    #             delta = vb - va
    #             dist = float(np.linalg.norm(delta))
    #             if dist < 1e-3:
    #                 continue
    #             if self.dimension_max_distance is not None and dist > self.dimension_max_distance:
    #                 continue
    #             cdir = delta / dist
    #             angle_a = self._angle_between(np.array(a.direction), cdir)
    #             angle_b = self._angle_between(np.array(b.direction), -cdir)
    #             tol = self.dimension_angle_tolerance_deg
    #             aligned_a = angle_a <= tol or angle_a >= 180 - tol
    #             aligned_b = angle_b <= tol or angle_b >= 180 - tol
    #             if not (aligned_a and aligned_b):
    #                 continue
    #             near_a = self._near_point(a, cdir)
    #             near_b = self._near_point(b, -cdir)
    #             coverage = self._line_coverage(line_mask, near_a, near_b)
    #             has_line = coverage >= self.dimension_min_line_coverage
    #             candidates.append((not has_line, dist, i, j, near_a, near_b, coverage, has_line))

    #     candidates.sort(key=lambda t: (t[0], t[1]))

    #     used = set()
    #     pairs: List[DimensionPair] = []
    #     for _, dist, i, j, near_a, near_b, coverage, has_line in candidates:
    #         if i in used or j in used:
    #             continue
    #         used.add(i)
    #         used.add(j)
    #         pairs.append(
    #             DimensionPair(
    #                 arrow_a=i, arrow_b=j,
    #                 has_line=has_line,
    #                 line_pts=(near_a, near_b),
    #                 coverage=coverage,
    #             )
    #         )
    #     return pairs
    

    # def find_dimension_pairs(
    #     self,
    #     arrows: list,
    #     line_mask: np.ndarray,
    #     ocr_boxes: Optional[list] = None,
    #     allow_imaginary: bool = True,
    # ) -> list:
    #     n = len(arrows)
    #     candidates = []
    #     ocr_boxes = ocr_boxes or []

    #     thick_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    #     dilated_mask = cv2.dilate(line_mask, thick_kernel, iterations=1)
    #     _, labels = cv2.connectedComponents(dilated_mask)
    #     h, w = labels.shape[:2]

    #     def get_label(pt) -> int:
    #         px, py = int(round(pt[0])), int(round(pt[1]))
    #         return labels[py, px] if (0 <= px < w and 0 <= py < h) else 0

    #     def find_associated_ocr(near_a, near_b, boxes, max_dist=20.0):
    #         a = np.array(near_a)
    #         b = np.array(near_b)
    #         ab = b - a
    #         ab_len_sq = np.dot(ab, ab)
    #         if ab_len_sq == 0:
    #             return None

    #         best_idx = None
    #         min_perp_dist = float("inf")

    #         for idx, obox in enumerate(boxes):
    #             if hasattr(obox, "x"):
    #                 rx, ry, rw, rh = obox.x, obox.y, obox.w, obox.h
    #             elif isinstance(obox, (list, tuple, np.ndarray)) and len(obox) == 4:
    #                 rx, ry, rw, rh = obox
    #             else:
    #                 try:
    #                     rx, ry, rw, rh = obox["x"], obox["y"], obox["w"], obox["h"]
    #                 except (KeyError, TypeError):
    #                     continue

    #             cx = rx + rw / 2.0
    #             cy = ry + rh / 2.0
    #             p = np.array([cx, cy])

    #             ap = p - a
    #             t = np.dot(ap, ab) / ab_len_sq

    #             if 0.0 <= t <= 1.0:
    #                 projection = a + t * ab
    #                 perp_dist = np.linalg.norm(p - projection)
    #                 if perp_dist <= max_dist and perp_dist < min_perp_dist:
    #                     min_perp_dist = perp_dist
    #                     best_idx = idx

    #         return best_idx

    #     for i in range(n):
    #         for j in range(i + 1, n):
    #             a_arrow, b_arrow = arrows[i], arrows[j]
    #             va, vb = np.array(a_arrow.centroid), np.array(b_arrow.centroid)
    #             delta = vb - va
    #             dist = float(np.linalg.norm(delta))

    #             if dist < 8.0 or dist > (self.dimension_max_distance or 450.0):
    #                 continue

    #             cdir = delta / dist
    #             dir_a = np.array(a_arrow.direction)
    #             dir_b = np.array(b_arrow.direction)

    #             perp_offset_a = abs(np.cross(cdir, dir_a)) * dist
    #             perp_offset_b = abs(np.cross(-cdir, dir_b)) * dist
    #             max_perp_offset = max(perp_offset_a, perp_offset_b)
    #             if max_perp_offset > 8.0:
    #                 continue

    #             if abs(np.dot(dir_a, dir_b)) < 0.707:
    #                 continue

    #             angle_a = self._angle_between(dir_a, cdir)
    #             angle_b = self._angle_between(dir_b, -cdir)
    #             tol = max(self.dimension_angle_tolerance_deg, 25.0)

    #             aligned_a = angle_a <= tol or angle_a >= 180 - tol
    #             aligned_b = angle_b <= tol or angle_b >= 180 - tol
    #             if not (aligned_a and aligned_b):
    #                 continue

    #             near_a = self._near_point(a_arrow, cdir)
    #             near_b = self._near_point(b_arrow, -cdir)

    #             label_a = get_label(near_a) or get_label(a_arrow.centroid)
    #             label_b = get_label(near_b) or get_label(b_arrow.centroid)
    #             is_connected = (label_a > 0) and (label_a == label_b)

    #             coverage = self._line_coverage(line_mask, near_a, near_b)
    #             has_line = is_connected or (coverage >= self.dimension_min_line_coverage)

    #             matched_ocr_idx = find_associated_ocr(near_a, near_b, ocr_boxes)
    #             has_ocr_text = matched_ocr_idx is not None

    #             if not has_ocr_text:
    #                 continue

    #             tier = 0 if has_line else 1
    #             score = dist + (max_perp_offset * 40.0)
    #             candidates.append((tier, score, i, j, near_a, near_b, coverage, has_line))

    #     candidates.sort(key=lambda t: (t[0], t[1]))

    #     used = set()
    #     pairs: List[DimensionPair] = []
    #     for _, _, i, j, near_a, near_b, coverage, has_line in candidates:
    #         if i in used or j in used:
    #             continue
    #         used.add(i)
    #         used.add(j)
    #         pairs.append(
    #             DimensionPair(
    #                 arrow_a=i,
    #                 arrow_b=j,
    #                 has_line=has_line,
    #                 line_pts=(near_a, near_b),
    #                 coverage=coverage,
    #             )
    #         )
    #     return pairs

    # def find_dimension_pairs(
    #     self,
    #     arrows: list,
    #     line_mask: Optional[np.ndarray] = None,
    #     ocr_boxes: Optional[list] = None,
    #     allow_imaginary: bool = True,
    #     debug_img: Optional[np.ndarray] = None,
    # ) -> list:
    #     n = len(arrows)
    #     ocr_boxes = ocr_boxes or []
    #     box_centroids = [
    #         np.array([x + w / 2.0, y + h / 2.0], dtype=float)
    #         for (x, y, w, h) in ocr_boxes
    #     ]

    #     def find_valid_centroid_indices(
    #         a_pt: np.ndarray, 
    #         b_pt: np.ndarray, 
    #         max_dist: float = 25.0, 
    #         min_t: float = 0.25,  # Upper/lower bounds around midpoint 0.5
    #         max_t: float = 0.75
    #     ) -> list:
    #         if not box_centroids:
    #             return []

    #         ab = b_pt - a_pt
    #         ab_len_sq = float(np.dot(ab, ab))
    #         if ab_len_sq < 1e-6:
    #             return []

    #         valid_indices = []
    #         for idx, p in enumerate(box_centroids):
    #             ap = p - a_pt
                
    #             # Raw projection factor t (0.0 = at arrow A, 0.5 = midpoint, 1.0 = at arrow B)
    #             t = float(np.dot(ap, ab) / ab_len_sq)

    #             # 1. SPAN CHECK: Ensure OCR text box sits near the center span (~0.5)
    #             if min_t <= t <= max_t:
    #                 projection = a_pt + t * ab
    #                 dist = float(np.linalg.norm(p - projection))
                    
    #                 # 2. DISTANCE CHECK: Perpendicular offset to the segment
    #                 if dist <= max_dist:
    #                     # Store tuple of (box_index, distance, midpoint_deviation)
    #                     valid_indices.append((idx, dist, abs(t - 0.5)))

    #         # Sort candidates by proximity to exact midpoint (t = 0.5)
    #         valid_indices.sort(key=lambda x: x[2])
    #         return [item[0] for item in valid_indices]

    #     # Process line mask if available
    #     labels = None
    #     if line_mask is not None and isinstance(line_mask, np.ndarray):
    #         thick_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    #         dilated_mask = cv2.dilate(line_mask, thick_kernel, iterations=1)
    #         _, labels = cv2.connectedComponents(dilated_mask)

    #     def get_label(pt) -> int:
    #         if labels is None:
    #             return 0
    #         h_img, w_img = labels.shape[:2]
    #         x, y = int(round(pt[0])), int(round(pt[1]))
    #         return labels[y, x] if (0 <= x < w_img and 0 <= y < h_img) else 0

    #     candidates = []

    #     for i in range(n):
    #         for j in range(i + 1, n):
    #             A, B = arrows[i], arrows[j]
    #             a = np.array(A.centroid, dtype=float)
    #             b = np.array(B.centroid, dtype=float)

    #             dx = abs(b[0] - a[0])
    #             dy = abs(b[1] - a[1])
    #             dist = float(np.linalg.norm(b - a))

    #             # FIX 1: Lower min distance threshold to 3.0px for stacked vertical lines
    #             if dist < 3.0 or dist > (self.dimension_max_distance or 600.0):
    #                 continue

    #             # Determine dominant axis: Horizontal (dx > dy) or Vertical (dy >= dx)
    #             is_horizontal = dx > dy
    #             primary_dist = dx if is_horizontal else dy
    #             perp_offset = dy if is_horizontal else dx

    #             # FIX 2: Relaxed Orthogonal Offset
    #             # Allows vertical pairs to drift slightly horizontally (and vice versa)
    #             max_allowed_offset = max(15.0, primary_dist * 0.15)
    #             if perp_offset > max_allowed_offset:
    #                 continue

    #             cdir = (b - a) / dist
    #             near_a = self._near_point(A, cdir)
    #             near_b = self._near_point(B, -cdir)

    #             # Check Line Connectivity
    #             has_line = False
    #             if line_mask is not None and isinstance(line_mask, np.ndarray):
    #                 label_a = get_label(near_a) or get_label(a)
    #                 label_b = get_label(near_b) or get_label(b)
    #                 has_line = (label_a > 0 and label_a == label_b) or (
    #                     self._line_coverage(line_mask, near_a, near_b)
    #                     >= self.dimension_min_line_coverage
    #                 )

    #             # Check OCR Box Proximity
    #             associated_ocr = find_valid_centroid_indices(a, b, max_dist=25.0)
    #             has_ocr = len(associated_ocr) >= 1

    #             if not (has_line or has_ocr or allow_imaginary):
    #                 continue

    #             # Score prioritizing real lines & OCR associations
    #             tier = 0 if (has_line and has_ocr) else (1 if has_ocr else (2 if has_line else 3))
    #             ocr_idx = associated_ocr[0] if has_ocr else None
    #             score = dist + (perp_offset * 20.0)

    #             candidates.append((tier, score, i, j, has_line, (near_a, near_b), ocr_idx))

    #     # Greedy Non-Maximum Suppression / Pair Assignment
    #     candidates.sort(key=lambda x: (x[0], x[1]))
    #     used = set()
    #     pairs = []

    #     for _, _, i, j, has_line, line_pts, ocr_idx in candidates:
    #         if i in used or j in used:
    #             continue
    #         used.add(i)
    #         used.add(j)
    #         pairs.append(
    #             DimensionPair(
    #                 arrow_a=i,
    #                 arrow_b=j,
    #                 has_line=has_line,
    #                 line_pts=line_pts,
    #                 coverage=1.0 if has_line else 0.0,
    #                 ocr_idx=ocr_idx,
    #             )
    #         )

    #     return pairs
    
    
    def find_dimension_pairs(
        self,
        arrows: list,
        line_mask: Optional[np.ndarray] = None,
        ocr_boxes: Optional[list] = None,
        allow_imaginary: bool = False,
        max_unlined_dist: float = 120.0,  # Max allowed distance without a physical line
        debug_img: Optional[np.ndarray] = None,
    ) -> list:
        
        n = len(arrows)
        ocr_boxes = ocr_boxes or []
        box_centroids = [
            np.array([x + w / 2.0, y + h / 2.0], dtype=float)
            for (x, y, w, h) in ocr_boxes
        ]

        def find_valid_centroid_indices(
            a_pt: np.ndarray,
            b_pt: np.ndarray,
            max_dist: float = 25.0,
            min_t: float = 0.25,
            max_t: float = 0.75,
        ) -> list:
            if not box_centroids:
                return []

            ab = b_pt - a_pt
            ab_len_sq = float(np.dot(ab, ab))
            if ab_len_sq < 1e-6:
                return []

            valid_indices = []
            for idx, p in enumerate(box_centroids):
                ap = p - a_pt
                t = float(np.dot(ap, ab) / ab_len_sq)

                if min_t <= t <= max_t:
                    projection = a_pt + t * ab
                    dist = float(np.linalg.norm(p - projection))
                    if dist <= max_dist:
                        valid_indices.append((idx, dist, abs(t - 0.5)))

            valid_indices.sort(key=lambda x: x[2])
            return [item[0] for item in valid_indices]

        labels = None
        if line_mask is not None and isinstance(line_mask, np.ndarray):
            thick_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            dilated_mask = cv2.dilate(line_mask, thick_kernel, iterations=1)
            _, labels = cv2.connectedComponents(dilated_mask)

        def get_label(pt) -> int:
            if labels is None:
                return 0
            h_img, w_img = labels.shape[:2]
            x, y = int(round(pt[0])), int(round(pt[1]))
            return labels[y, x] if (0 <= x < w_img and 0 <= y < h_img) else 0

        candidates = []

        for i in range(n):
            for j in range(i + 1, n):
                A, B = arrows[i], arrows[j]
                a = np.array(A.centroid, dtype=float)
                b = np.array(B.centroid, dtype=float)

                dx = abs(b[0] - a[0])
                dy = abs(b[1] - a[1])
                dist = float(np.linalg.norm(b - a))

                if dist < 3.0 or dist > (self.dimension_max_distance or 600.0):
                    continue

                is_horizontal = dx > dy
                primary_dist = dx if is_horizontal else dy
                perp_offset = dy if is_horizontal else dx

                max_allowed_offset = max(15.0, primary_dist * 0.15)
                if perp_offset > max_allowed_offset:
                    continue

                cdir = (b - a) / dist
                near_a = self._near_point(A, cdir)
                near_b = self._near_point(B, -cdir)

                # --- LINE CONNECTIVITY CHECK ---
                has_line = False
                if line_mask is not None and isinstance(line_mask, np.ndarray):
                    label_a = get_label(near_a) or get_label(a)
                    label_b = get_label(near_b) or get_label(b)
                    has_line = (label_a > 0 and label_a == label_b) or (
                        self._line_coverage(line_mask, near_a, near_b)
                        >= self.dimension_min_line_coverage
                    )

                # Check OCR Box Proximity
                associated_ocr = find_valid_centroid_indices(a, b, max_dist=25.0)
                has_ocr = len(associated_ocr) >= 1

                # --- DISTANCE-BASED LINE REQUIREMENT RULE ---
                # 1. Short Distance (dist <= max_unlined_dist): Physical line not strictly required (imaginary / OCR permitted)
                # 2. Long Distance (dist > max_unlined_dist): Physical line IS STRICTLY REQUIRED
                if dist > max_unlined_dist and not has_line:
                    continue

                if not (has_line or has_ocr or allow_imaginary):
                    continue

                # Prioritize complete matches (Line + OCR) -> Line Only -> OCR Only -> Imaginary
                tier = 0 if (has_line and has_ocr) else (1 if has_line else (2 if has_ocr else 3))
                ocr_idx = associated_ocr[0] if has_ocr else None
                score = dist + (perp_offset * 20.0)

                candidates.append((tier, score, i, j, has_line, (near_a, near_b), ocr_idx))

        candidates.sort(key=lambda x: (x[0], x[1]))
        used = set()
        pairs = []

        for _, _, i, j, has_line, line_pts, ocr_idx in candidates:
            if i in used or j in used:
                continue
            used.add(i)
            used.add(j)
            pairs.append(
                DimensionPair(
                    arrow_a=i,
                    arrow_b=j,
                    has_line=has_line,
                    line_pts=line_pts,
                    coverage=1.0 if has_line else 0.0,
                    ocr_idx=ocr_idx,
                )
            )

        return pairs
    
    
    
    # ------------------------------------------------------------------
    # High-level entry point
    # ------------------------------------------------------------------

    def detect(
        self, image, exclude_boxes: Optional[List[Box]] = None,
        ocr_hint_boxes = None
    ) -> DetectionResult:
        """
        Run the full pipeline: detect arrow heads, filter false positives using
        exclude_boxes, infer dimension line pairings, and render an annotated image.
        """
        if isinstance(image, str):
            img = cv2.imread(image)
            if img is None:
                raise FileNotFoundError(f"Could not read image: {image}")
        else:
            img = image.copy()

        # gray = self.to_grayscale(img)
        # binary = self.threshold(gray)
        # line_mask = cv2.bitwise_not(binary)
        
        line_mask = preprocess_image(img,single_channel=True, win_name="preprocess to generate singel channel line mask")
        raw_arrows = self.raw_detect_arrows(img)

        # Filter out false positive arrows in excluded boxes
        filtered_arrows = self.filter_false_positives(raw_arrows, exclude_boxes)

        # Infer dimension pairs strictly on remaining valid arrows
        solid_only_arrows = [a for a in filtered_arrows if a.kind == "solid"]
        
        pairs = self.find_dimension_pairs(solid_only_arrows, line_mask, ocr_boxes= ocr_hint_boxes)
        # pairs = self.find_dimension_pairs(solid_only_arrows,ocr_hint_boxes)
                
        annotated = img.copy()
        
        OCR_COLOR = (255, 255, 0)  # Cyan
        THICKNESS = 1

        if ocr_hint_boxes:
            for box in ocr_hint_boxes:
                x, y, w, h = map(int, box)
                # Draw bounding rectangle around detected OCR text
                cv2.rectangle(annotated, (x, y), (x + w, y + h), OCR_COLOR, THICKNESS)

        # Render exclusion regions
        if exclude_boxes:
            for ebox in exclude_boxes:
                x, y, w, h = ebox
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # Render detected arrows
        for a in filtered_arrows:
            color = (255, 0, 0) if a.kind == "solid" else (0, 255, 0)
            x, y, w, h = a.box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 1)

        # Render inferred dimension lines
        for p in pairs:
            p1 = tuple(int(v) for v in p.line_pts[0])
            p2 = tuple(int(v) for v in p.line_pts[1])
            if p.has_line:
                cv2.line(annotated, p1, p2, (0, 215, 255), 1)
            else:
                draw_dashed_line(annotated, p1, p2, (0, 140, 255), 1)

        return DetectionResult(
            image=img,
            annotated=annotated,
            solid_boxes=[a.box for a in filtered_arrows if a.kind == "solid"],
            line_boxes=[a.box for a in filtered_arrows if a.kind == "line"],
            arrows=filtered_arrows,
            dimension_pairs=pairs,
            excluded_boxes=exclude_boxes or [],
        )


# ----------------------------------------------------------------------
# Selection and calibration helpers
# ----------------------------------------------------------------------

def select_boxes_interactive(image: np.ndarray, title: str) -> List[Box]:
    """Helper window allowing users to drag multiple bounding boxes."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RectangleSelector

    boxes: List[Box] = []
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(rgb)
    ax.set_title(title)
    ax.axis("off")

    def onselect(eclick, erelease):
        x1, y1 = eclick.xdata, eclick.ydata
        x2, y2 = erelease.xdata, erelease.ydata
        if None in (x1, y1, x2, y2):
            return
        x, y = int(min(x1, x2)), int(min(y1, y2))
        w, h = int(abs(x2 - x1)), int(abs(y2 - y1))
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
            rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor="red", linewidth=1.5)
            ax.add_patch(rect)
            fig.canvas.draw_idle()

    fig._selector = RectangleSelector(
        ax, onselect, useblit=True, button=[1],
        minspanx=2, minspany=2, spancoords="pixels", interactive=False,
    )
    plt.tight_layout()
    plt.show()
    return boxes


def select_sample_boxes(image: np.ndarray) -> List[Box]:
    return select_boxes_interactive(
        image,
        "Drag a box around 1+ sample arrow heads for CALIBRATION.\nClose window when finished."
    )


def prune_false_positives_interactive(image: np.ndarray, initial_arrows: List[Arrow]) -> List[Box]:
    """
    Renders raw detections over the drawing image so the user can see 
    which detections are false positives and select boxes to prune them.
    """
    overlay = image.copy()
    for a in initial_arrows:
        color = (255, 0, 0) if a.kind == "solid" else (0, 255, 0)
        x, y, w, h = a.box
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 1)

    return select_boxes_interactive(
        overlay,
        "PRUNING: Drag boxes over FALSE POSITIVE detections (in blue/green) to exclude them.\nClose window when finished."
    )


def calibrate_area_range(
    image: np.ndarray,
    sample_boxes: List[Box],
    detector: Optional["ArrowDetector"] = None,
    margin: float = 0.5,
) -> Tuple[float, float, List[float]]:
    if detector is None:
        detector = ArrowDetector(min_area=0, max_area=float("inf"))

    gray = detector.to_grayscale(image)
    binary = detector.threshold(gray)
    solid_map = detector.refine(detector.solid_arrow_map(binary))
    line_map = detector.refine(detector.line_arrow_map(binary))
    combined = cv2.bitwise_or(solid_map, line_map)

    areas: List[float] = []
    for (x, y, w, h) in sample_boxes:
        crop = combined[y : y + h, x : x + w]
        contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            areas.append(max(cv2.contourArea(c) for c in contours))
        else:
            areas.append(float(w * h))

    if not areas:
        raise ValueError("No sample boxes provided for calibration.")

    lo, hi = min(areas), max(areas)
    min_area = max(0.0, lo * (1 - margin))
    max_area = hi * (1 + margin)
    return min_area, max_area, areas


# ----------------------------------------------------------------------
# GUI / Runner pipeline
# ----------------------------------------------------------------------

def _show_result(result: DetectionResult, image_path: str, min_area: float, max_area: float) -> None:
    import matplotlib.pyplot as plt

    print(result.summary())
    annotated_rgb = cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10, 8))
    plt.imshow(annotated_rgb)
    plt.title(
        f"{os.path.basename(image_path)} — area range ({min_area:.0f}-{max_area:.0f})\n"
        f"blue=solid  green=line  red=excluded bbox\n"
        f"yellow=dimension line  orange dashed=inferred (no line)"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.show()

@cache.memoize()
def interactive_detect(image_path: Optional[str] = None, ocr_hint_boxes = None , margin: float = 0.5):
    """
    Interactive workflow:
      1. Pick image.
      2. Drag sample box for scale calibration.
      3. Run preliminary detection & show candidates on screen.
      4. Drag exclusion boxes over false positive candidate detections to prune them.
      5. Infer final dimension lines using surviving arrows and render result.
    """
    if image_path is None:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        image_path = filedialog.askopenfilename(
            title="Select a CAD drawing image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )
        root.destroy()
        if not image_path:
            print("No file selected.")
            return None

    img = cv2.imread(image_path)
    img = preprocess_image(img, win_name= "preprocess for feature extraction")
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Stage 1: Calibration
    sample_boxes = select_sample_boxes(img)
    if not sample_boxes:
        print("No sample selected -- falling back to defaults (3-70).")
        min_area, max_area = 3, 70
    else:
        min_area, max_area, areas = calibrate_area_range(img, sample_boxes, margin=margin)
        print(f"Calibrated range=({min_area:.1f}, {max_area:.1f})")

    detector = ArrowDetector(min_area=min_area, max_area=max_area)

    # Stage 2: Preliminary Detection for visual pruning
    initial_arrows = detector.raw_detect_arrows(img)
    print(f"Found {len(initial_arrows)} preliminary arrow detections.")

    # Stage 3: Pruning GUI showing preliminary bounding boxes
    exclude_boxes = prune_false_positives_interactive(img, initial_arrows)

    # Stage 4: Final Inference and Visualization
    result = detector.detect(img, exclude_boxes=exclude_boxes, ocr_hint_boxes = ocr_hint_boxes)
    _show_result(result, image_path, min_area, max_area)
    return result, (min_area, max_area)


def run_gui(min_area: float = 3, max_area: float = 70, image_path: Optional[str] = None) -> None:
    if image_path is None:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        image_path = filedialog.askopenfilename(
            title="Select a CAD drawing image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )
        root.destroy()
        if not image_path:
            print("No file selected.")
            return

    img = cv2.imread(image_path)
    detector = ArrowDetector(min_area=min_area, max_area=max_area)
    initial_arrows = detector.raw_detect_arrows(img)
    
    exclude_boxes = prune_false_positives_interactive(img, initial_arrows)

    result = detector.detect(img, exclude_boxes=exclude_boxes)
    _show_result(result, image_path, min_area, max_area)


if __name__ == "__main__":
    args = sys.argv[1:]
    no_calibrate = "--no-calibrate" in args
    if no_calibrate:
        args.remove("--no-calibrate")
    path = args[0] if args else None

    if no_calibrate:
        run_gui(image_path=path)
    else:
        interactive_detect(image_path=path)