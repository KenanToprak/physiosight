"""
PhysioSight — BİM437 Bilgisayarlı Görü Destekli Evde Fizik Tedavi Takip Sistemi
Prototip (PoC) — Mimari Uyumlu Sürüm

Rapor Bölüm 4 & 5'te tanımlanan 6 çekirdek mühendislik katmanını uygular:
  1. LAB uzayında koşullu CLAHE (Adaptive Bypass, mean_L < 95)
  2. Hıza duyarlı 1€ Filtresi (Casiez, Roussel & Vogel, 2012)
  3. Görünürlük Kapısı (visibility >= 0.70) & 3B Gövde Uzunluğu Normalizasyonu
  4. 4 Fazlı Histerezisli Sonlu Durum Makinesi (FSM) + Alt-Sekans DTW Skorlayıcı
  5. KIMORE PO/CF Ayrımından Esinlenen Çift Katmanlı Kompansasyon Kural Motoru
     (9 kare / ~300 ms debounce + 3 sn TTS cooldown)
  6. Sıfır-Video Bellek İçi İşleme (Zero-Video Retention) & Seans Sonu JSON Telemetri

Kontroller:
  [1] Omuz Abdüksiyonu   [2] Dirsek Fleksiyonu   [3] Mini/Tam Squat
  [f] 1€ Filtresi Aç/Kapa  [c] CLAHE Aç/Kapa  [m] Sesli Uyarı (TTS) Aç/Kapa
  [r] Seansı Sıfırla       [q] Çık ve JSON Telemetri Özetini Yazdır

Komut satırı testi (kamerasız algoritma doğrulaması):
  python Poc_demo.py --selftest
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


# ---------------------------------------------------------------------------
# 1. LAB Uzayında Koşullu CLAHE (Zuiderveld, 1994)
# ---------------------------------------------------------------------------
class AdaptiveCLAHE:
    """Yalnızca ortalama parlaklık eşiğin altındayken L kanalına CLAHE uygular."""

    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8),
        luminance_threshold: float = 95.0,
    ) -> None:
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        self.luminance_threshold = luminance_threshold
        self.enabled = True
        self.last_mean_l = 255.0
        self.last_applied = False

    def process(self, bgr_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(enhanced_bgr, enhanced_rgb) döndürür."""
        lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        self.last_mean_l = float(np.mean(l_ch))
        if self.enabled and self.last_mean_l < self.luminance_threshold:
            l_ch = self.clahe.apply(l_ch)
            self.last_applied = True
            merged = cv2.merge((l_ch, a_ch, b_ch))
            return (
                cv2.cvtColor(merged, cv2.COLOR_LAB2BGR),
                cv2.cvtColor(merged, cv2.COLOR_LAB2RGB),
            )
        self.last_applied = False
        return bgr_frame, cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# 2. 1€ Filtresi (Casiez, Roussel & Vogel, 2012 — ACM CHI)
# ---------------------------------------------------------------------------
class OneEuroFilter:
    """Tek boyutlu hıza duyarlı birinci derece alçak geçiren filtre."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.5,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, x: float, t: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        dt = max(t - self._t_prev, 1e-4)
        a_d = self._alpha(self.d_cutoff, dt)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


class SkeletonOneEuroFilter:
    """33 MediaPipe ekleminin her (x, y, z) ekseni için bağımsız 1€ filtresi."""

    def __init__(
        self,
        num_landmarks: int = 33,
        min_cutoff: float = 1.2,
        beta: float = 0.5,
        d_cutoff: float = 1.0,
    ) -> None:
        self.num_landmarks = num_landmarks
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.enabled = True
        self.reset()

    def reset(self) -> None:
        self.filters = [
            [
                OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff)
                for _ in range(3)
            ]
            for _ in range(self.num_landmarks)
        ]

    def apply(self, coords: np.ndarray, t: float) -> np.ndarray:
        """coords: (N, 3) float dizisi."""
        if not self.enabled:
            return coords.copy()
        out = np.empty_like(coords, dtype=np.float64)
        for i in range(min(len(coords), self.num_landmarks)):
            out[i, 0] = self.filters[i][0].filter(float(coords[i, 0]), t)
            out[i, 1] = self.filters[i][1].filter(float(coords[i, 1]), t)
            out[i, 2] = self.filters[i][2].filter(float(coords[i, 2]), t)
        return out


# ---------------------------------------------------------------------------
# 3. 3B Gövde Normalizasyonu, Vektörel Açı & Alt-Sekans DTW
# ---------------------------------------------------------------------------
def normalize_torso(coords_3d: np.ndarray) -> Tuple[np.ndarray, float]:
    """Kalça orta noktasını orijin alıp koordinatları gövde uzunluğuna böler."""
    p_pelvis = 0.5 * (coords_3d[23] + coords_3d[24])
    p_neck = 0.5 * (coords_3d[11] + coords_3d[12])
    l_torso = float(np.linalg.norm(p_neck - p_pelvis))
    scale = max(l_torso, 1e-4)
    return (coords_3d - p_pelvis) / scale, l_torso


def vector_angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """B noktası merkezli 3B (A-B) ve (C-B) vektörleri arasındaki açı (derece)."""
    u = a - b
    v = c - b
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    if denom < 1e-8:
        return 0.0
    cos_val = float(np.clip(np.dot(u, v) / denom, -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def angle_to_vertical(p_top: np.ndarray, p_bottom: np.ndarray) -> float:
    """Bir segmentin düşey eksenden (yukarı = -Y) sapma açısını derece cinsinden döndürür."""
    vec = p_top - p_bottom
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return 0.0
    vertical_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    cos_val = float(np.clip(np.dot(vec, vertical_up) / norm, -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def dtw_similarity_score(
    patient_series: Sequence[float],
    reference_series: Sequence[float],
    alpha_scale: float = 2.5,
) -> float:
    """
    Dinamik Zaman Bükülmesi (DTW) ile hızdan bağımsız 0-100 yörünge benzerlik skoru.
    Ortalama hizalanmış açı sapmasını (derece) 0-100 ölçeğine dönüştürür.
    """
    n, m = len(patient_series), len(reference_series)
    if n < 3 or m < 3:
        return 0.0

    p = np.asarray(patient_series, dtype=np.float64)
    r = np.asarray(reference_series, dtype=np.float64)

    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(p[i - 1] - r[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    avg_path_error = dp[n, m] / (n + m)
    return round(max(0.0, min(100.0, 100.0 - alpha_scale * avg_path_error)), 1)


def build_ideal_template(start_deg: float, target_deg: float, hold_ratio: float = 0.25, length: int = 40) -> List[float]:
    """Bir tekrar için ideal Kaldırma -> Tepe Bekleme -> İndirme açı şablonu üretir."""
    hold_n = max(4, int(length * hold_ratio))
    move_n = max(4, (length - hold_n) // 2)
    asc = np.linspace(start_deg, target_deg, move_n)
    hold = np.full(hold_n, target_deg)
    desc = np.linspace(target_deg, start_deg, move_n)
    return np.concatenate([asc, hold, desc]).tolist()


# ---------------------------------------------------------------------------
# 4. Egzersiz Tanımları & KIMORE PO/CF Çift Katmanlı Kurallar
# ---------------------------------------------------------------------------
@dataclass
class CompensationViolation:
    code: str
    message: str
    deviation_deg: float


@dataclass
class ExerciseConfig:
    code: str
    name_tr: str
    direction: str  # "increasing" veya "decreasing"
    active_landmarks: List[int]
    primary_joints: Tuple[int, int, int]
    start_lower: float      # IDLE sınırı
    start_upper: float      # Histerezis çıkış eşiği (S0 -> S1)
    target_rom: float       # Hedef ROM (S1 -> S2)
    hold_hysteresis: float  # Bekleme bozulma sınırı (S2 -> S1)
    hold_duration_sec: float
    prescribed_reps: int
    check_compensations: Callable[[np.ndarray, Dict[str, float]], List[CompensationViolation]]
    reference_template: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.reference_template:
            self.reference_template = build_ideal_template(self.start_lower, self.target_rom)


def _check_shoulder_abduction_cf(
    p_norm: np.ndarray, baseline: Dict[str, float]
) -> List[CompensationViolation]:
    violations: List[CompensationViolation] = []
    # CF1: Dirsek bükülmesi (< 160°)
    elbow_ang = vector_angle_3d(p_norm[11], p_norm[13], p_norm[15])
    if elbow_ang < 160.0:
        violations.append(
            CompensationViolation(
                "ELBOW_FLEXION",
                "Dirseginizi bukmeden kolunuzu duz kaldirin",
                round(160.0 - elbow_ang, 1),
            )
        )
    # CF2: Gövde yana eğimi (> 8°)
    p_neck = 0.5 * (p_norm[11] + p_norm[12])
    p_pelvis = 0.5 * (p_norm[23] + p_norm[24])
    trunk_tilt = angle_to_vertical(p_neck, p_pelvis)
    if trunk_tilt > 8.0:
        violations.append(
            CompensationViolation(
                "TRUNK_LATERAL_LEAN",
                "Govdenizi yana yatirmayin, dik durun",
                round(trunk_tilt, 1),
            )
        )
    # CF3: Omuz silkme (Kulak-Omuz mesafesi başlangıca göre >%20 kısalma)
    ear_shoulder = float(np.linalg.norm(p_norm[7] - p_norm[11]))
    base_es = baseline.get("ear_shoulder_dist")
    if base_es and base_es > 1e-4:
        shrink_ratio = (base_es - ear_shoulder) / base_es
        if shrink_ratio > 0.20:
            violations.append(
                CompensationViolation(
                    "SHOULDER_SHRUG",
                    "Omzunuzu kulaginiza cekmeyin",
                    round(shrink_ratio * 100.0, 1),
                )
            )
    return violations


def _check_elbow_flexion_cf(
    p_norm: np.ndarray, _baseline: Dict[str, float]
) -> List[CompensationViolation]:
    violations: List[CompensationViolation] = []
    # CF1: Üst kolun (Omuz-Dirsek) gövdeden >15° açılması
    upper_arm_tilt = angle_to_vertical(p_norm[11], p_norm[13])
    if upper_arm_tilt > 15.0:
        violations.append(
            CompensationViolation(
                "ELBOW_DRIFT",
                "Dirseginizi govdenize yakin ve sabit tutun",
                round(upper_arm_tilt, 1),
            )
        )
    # CF2: Belden geriye/yana >10° kaykılma
    p_neck = 0.5 * (p_norm[11] + p_norm[12])
    p_pelvis = 0.5 * (p_norm[23] + p_norm[24])
    trunk_sway = angle_to_vertical(p_neck, p_pelvis)
    if trunk_sway > 10.0:
        violations.append(
            CompensationViolation(
                "TRUNK_SWAY",
                "Belinizi oynatmadan sadece on kolunuzu bukun",
                round(trunk_sway, 1),
            )
        )
    return violations


def _check_squat_cf(
    p_norm: np.ndarray, _baseline: Dict[str, float]
) -> List[CompensationViolation]:
    violations: List[CompensationViolation] = []
    # CF1: Knee Valgus — Diz X açıklığı < %85 Ayak Bileği X açıklığı
    knee_x_dist = abs(float(p_norm[25, 0] - p_norm[26, 0]))
    ankle_x_dist = abs(float(p_norm[27, 0] - p_norm[28, 0]))
    if ankle_x_dist > 1e-3 and knee_x_dist < 0.85 * ankle_x_dist:
        violations.append(
            CompensationViolation(
                "KNEE_VALGUS",
                "Dizlerinizi ice kapatmayin, ayak uclariyla hizalayin",
                round((1.0 - knee_x_dist / ankle_x_dist) * 100.0, 1),
            )
        )
    # CF2: Aşırı öne eğilme (> 35°)
    p_neck = 0.5 * (p_norm[11] + p_norm[12])
    p_pelvis = 0.5 * (p_norm[23] + p_norm[24])
    lean = angle_to_vertical(p_neck, p_pelvis)
    if lean > 35.0:
        violations.append(
            CompensationViolation(
                "EXCESSIVE_TRUNK_LEAN",
                "Gogsunuzu dik tutun, one cok egilmeyin",
                round(lean, 1),
            )
        )
    # CF3: Sağ-sol diz asimetrisi (> 12°)
    left_knee = vector_angle_3d(p_norm[23], p_norm[25], p_norm[27])
    right_knee = vector_angle_3d(p_norm[24], p_norm[26], p_norm[28])
    asym = abs(left_knee - right_knee)
    if asym > 12.0:
        violations.append(
            CompensationViolation(
                "KNEE_ASYMMETRY",
                "Agirliginizi iki bacaginiza esit dagitin",
                round(asym, 1),
            )
        )
    return violations


EXERCISES: Dict[str, ExerciseConfig] = {
    "1": ExerciseConfig(
        code="SHOULDER_ABDUCTION_L",
        name_tr="1. Omuz Abduksiyonu (Yana Kol Acma)",
        direction="increasing",
        active_landmarks=[7, 11, 12, 13, 15, 23, 24],
        primary_joints=(23, 11, 13),
        start_lower=20.0,
        start_upper=30.0,
        target_rom=85.0,
        hold_hysteresis=80.0,
        hold_duration_sec=2.0,
        prescribed_reps=10,
        check_compensations=_check_shoulder_abduction_cf,
    ),
    "2": ExerciseConfig(
        code="ELBOW_FLEXION_L",
        name_tr="2. Dirsek Fleksiyonu (Dirsek Bukme)",
        direction="decreasing",
        active_landmarks=[11, 12, 13, 15, 23, 24],
        primary_joints=(11, 13, 15),
        start_lower=160.0,
        start_upper=150.0,
        target_rom=45.0,
        hold_hysteresis=52.0,
        hold_duration_sec=1.5,
        prescribed_reps=10,
        check_compensations=_check_elbow_flexion_cf,
    ),
    "3": ExerciseConfig(
        code="MINI_FULL_SQUAT",
        name_tr="3. Mini/Tam Squat (Comelme)",
        direction="decreasing",
        active_landmarks=[11, 12, 23, 24, 25, 26, 27, 28],
        primary_joints=(23, 25, 27),
        start_lower=165.0,
        start_upper=155.0,
        target_rom=115.0,
        hold_hysteresis=122.0,
        hold_duration_sec=2.0,
        prescribed_reps=10,
        check_compensations=_check_squat_cf,
    ),
}


# ---------------------------------------------------------------------------
# 5. 4 Fazlı Histerezisli Sonlu Durum Makinesi (FSM)
# ---------------------------------------------------------------------------
class HysteresisRepFSM:
    """S0_IDLE -> S1_CONCENTRIC -> S2_PEAK_HOLD -> S3_ECCENTRIC -> (Tekrar +1)."""

    def __init__(self, cfg: ExerciseConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.state = "S0_IDLE"
        self.valid_reps = 0
        self.incomplete_reps = 0
        self.hold_start_t: Optional[float] = None
        self.hold_elapsed = 0.0
        self.current_rep_angles: List[float] = []
        self.current_peak: Optional[float] = None
        self.peak_roms: List[float] = []
        self.dtw_scores: List[float] = []
        self.last_dtw_score = 0.0
        self.last_event_msg = "Hazir: Baslangic pozisyonunda bekleyin"

    def _is_idle(self, angle: float) -> bool:
        return angle <= self.cfg.start_lower if self.cfg.direction == "increasing" else angle >= self.cfg.start_lower

    def _left_idle(self, angle: float) -> bool:
        return angle > self.cfg.start_upper if self.cfg.direction == "increasing" else angle < self.cfg.start_upper

    def _reached_target(self, angle: float) -> bool:
        return angle >= self.cfg.target_rom if self.cfg.direction == "increasing" else angle <= self.cfg.target_rom

    def _broke_hold(self, angle: float) -> bool:
        return angle < self.cfg.hold_hysteresis if self.cfg.direction == "increasing" else angle > self.cfg.hold_hysteresis

    def _update_peak(self, angle: float) -> None:
        if self.current_peak is None:
            self.current_peak = angle
        elif self.cfg.direction == "increasing":
            self.current_peak = max(self.current_peak, angle)
        else:
            self.current_peak = min(self.current_peak, angle)

    def update(self, angle: float, t: float) -> Optional[str]:
        """Durumu günceller; sesli uyarı gerekiyorsa mesaj döndürür."""
        alert: Optional[str] = None

        if self.state == "S0_IDLE":
            if self._left_idle(angle):
                self.state = "S1_CONCENTRIC"
                self.current_rep_angles = [angle]
                self.current_peak = angle
                self.hold_start_t = None
                self.hold_elapsed = 0.0
                self.last_event_msg = "Hareket basladi (Concentric)"

        elif self.state == "S1_CONCENTRIC":
            self.current_rep_angles.append(angle)
            self._update_peak(angle)
            if self._reached_target(angle):
                self.state = "S2_PEAK_HOLD"
                self.hold_start_t = t
                self.hold_elapsed = 0.0
                self.last_event_msg = f"Tepe noktasinda {self.cfg.hold_duration_sec:.1f} sn bekleyin"
            elif self._is_idle(angle):
                # Hedefe ulaşmadan geri dönüldü -> yarım tekrar!
                self.incomplete_reps += 1
                self.state = "S0_IDLE"
                self.current_rep_angles = []
                self.current_peak = None
                alert = "Eksik hareket! Hedef aciya kadar tam yapin"
                self.last_event_msg = alert

        elif self.state == "S2_PEAK_HOLD":
            self.current_rep_angles.append(angle)
            self._update_peak(angle)
            if self._broke_hold(angle):
                self.state = "S1_CONCENTRIC"
                self.hold_start_t = None
                self.hold_elapsed = 0.0
                alert = "Tepe noktasinda bekleyin"
                self.last_event_msg = alert
            else:
                self.hold_elapsed = t - (self.hold_start_t or t)
                if self.hold_elapsed >= self.cfg.hold_duration_sec:
                    self.state = "S3_ECCENTRIC"
                    self.last_event_msg = "Harika! Kontrollu sekilde baslangica donun"

        elif self.state == "S3_ECCENTRIC":
            self.current_rep_angles.append(angle)
            self._update_peak(angle)
            if self._is_idle(angle):
                self.valid_reps += 1
                if self.current_peak is not None:
                    self.peak_roms.append(round(self.current_peak, 1))
                score = dtw_similarity_score(self.current_rep_angles, self.cfg.reference_template)
                self.last_dtw_score = score
                self.dtw_scores.append(score)
                self.state = "S0_IDLE"
                self.current_rep_angles = []
                self.current_peak = None
                self.hold_start_t = None
                self.hold_elapsed = 0.0
                self.last_event_msg = f"Tekrar #{self.valid_reps} tamamlandi! DTW Skor: {score:.1f}"

        return alert


# ---------------------------------------------------------------------------
# 6. Kompansasyon Debounce (9 kare / ~300 ms) + Asenkron TTS (3 sn Cooldown)
# ---------------------------------------------------------------------------
class CompensationDebouncer:
    """Ardışık N kare boyunca sürmeyen anlık sarsıntıları filtreler."""

    def __init__(self, required_frames: int = 9) -> None:
        self.required_frames = required_frames
        self.streaks: Dict[str, int] = {}
        self.active_flags: Dict[str, bool] = {}
        self.stats: Dict[str, Dict[str, float]] = {}

    def reset(self) -> None:
        self.streaks.clear()
        self.active_flags.clear()
        self.stats.clear()

    def update(self, raw_violations: List[CompensationViolation]) -> List[CompensationViolation]:
        current_map = {v.code: v for v in raw_violations}
        # Kaybolan ihlallerin sayacını sıfırla
        for code in list(self.streaks.keys()):
            if code not in current_map:
                self.streaks[code] = 0
                self.active_flags[code] = False

        confirmed: List[CompensationViolation] = []
        for code, v in current_map.items():
            self.streaks[code] = self.streaks.get(code, 0) + 1
            if self.streaks[code] >= self.required_frames:
                confirmed.append(v)
                entry = self.stats.setdefault(code, {"occurrences": 0, "max_deviation_deg": 0.0})
                if not self.active_flags.get(code, False):
                    entry["occurrences"] += 1
                    self.active_flags[code] = True
                entry["max_deviation_deg"] = max(entry["max_deviation_deg"], v.deviation_deg)
        return confirmed

    def summary_list(self) -> List[Dict[str, object]]:
        return [
            {
                "type": code,
                "occurrences": int(data["occurrences"]),
                "max_deviation_deg": round(float(data["max_deviation_deg"]), 1),
            }
            for code, data in self.stats.items()
            if data["occurrences"] > 0
        ]


class AsyncVoiceCoach:
    """Video akışını dondurmadan arka plan iş parçacığında TTS okur (3 sn cooldown)."""

    def __init__(self, cooldown_sec: float = 3.0) -> None:
        self.cooldown_sec = cooldown_sec
        self.enabled = pyttsx3 is not None
        self._last_spoken_t = 0.0
        self._q: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=2)
        self._worker: Optional[threading.Thread] = None
        if self.enabled:
            self._worker = threading.Thread(target=self._loop, daemon=True)
            self._worker.start()

    def _loop(self) -> None:
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
        except Exception:
            self.enabled = False
            return
        while True:
            text = self._q.get()
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass

    def speak(self, text: str, t: float) -> None:
        if not self.enabled or not text:
            return
        if (t - self._last_spoken_t) < self.cooldown_sec:
            return
        self._last_spoken_t = t
        try:
            self._q.put_nowait(text)
        except queue.Full:
            pass

    def close(self) -> None:
        if self._worker and self._worker.is_alive():
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass


# ---------------------------------------------------------------------------
# 7. Seans Telemetri Özeti (Zero-Video Retention — Yalnızca JSON)
# ---------------------------------------------------------------------------
def build_session_telemetry(
    cfg: ExerciseConfig,
    fsm: HysteresisRepFSM,
    debouncer: CompensationDebouncer,
    fps_samples: List[float],
    vis_samples: List[float],
    clahe_ever_active: bool,
    patient_anon_id: str = "pt_demo_01",
) -> Dict[str, object]:
    mean_peak = round(float(np.mean(fsm.peak_roms)), 1) if fsm.peak_roms else 0.0
    best_peak = (
        round(float(max(fsm.peak_roms) if cfg.direction == "increasing" else min(fsm.peak_roms)), 1)
        if fsm.peak_roms
        else 0.0
    )
    mean_dtw = round(float(np.mean(fsm.dtw_scores)), 1) if fsm.dtw_scores else 0.0
    return {
        "session_id": f"sess_{uuid.uuid4().hex[:8]}",
        "patient_anon_id": patient_anon_id,
        "exercise_code": cfg.code,
        "prescribed_target_rom_deg": cfg.target_rom,
        "prescribed_reps": cfg.prescribed_reps,
        "completed_valid_reps": fsm.valid_reps,
        "incomplete_reps": fsm.incomplete_reps,
        "mean_peak_rom_deg": mean_peak,
        "max_peak_rom_deg": best_peak,
        "dtw_trajectory_similarity_score": mean_dtw,
        "detected_compensations": debouncer.summary_list(),
        "avg_fps": round(float(np.mean(fps_samples)), 1) if fps_samples else 0.0,
        "clahe_active": clahe_ever_active,
        "mean_landmark_visibility": round(float(np.mean(vis_samples)), 2) if vis_samples else 0.0,
    }


# ---------------------------------------------------------------------------
# 8. Canlı Kamera Döngüsü
# ---------------------------------------------------------------------------
def run_live_demo(camera_index: int = 0) -> None:
    if mp is None:
        raise RuntimeError("mediapipe kurulu degil. `pip install mediapipe` calistirin.")

    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils

    ex_key = "1"
    cfg = EXERCISES[ex_key]
    clahe = AdaptiveCLAHE(clip_limit=2.0, tile_grid_size=(8, 8), luminance_threshold=95.0)
    skel_filter = SkeletonOneEuroFilter(min_cutoff=1.2, beta=0.5, d_cutoff=1.0)
    fsm = HysteresisRepFSM(cfg)
    debouncer = CompensationDebouncer(required_frames=9)
    voice = AsyncVoiceCoach(cooldown_sec=3.0)

    baseline: Dict[str, float] = {}
    fps_samples: List[float] = []
    vis_samples: List[float] = []
    clahe_ever_active = False

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera ({camera_index}) acilamadi.")

    prev_t = time.perf_counter()

    with mp_pose.Pose(
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as pose:
        while cap.isOpened():
            ret, raw_bgr = cap.read()
            if not ret:
                break

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_t, 1e-4)
            prev_t = now
            fps_samples.append(fps)

            disp_bgr, proc_rgb = clahe.process(raw_bgr)
            if clahe.last_applied:
                clahe_ever_active = True

            results = pose.process(proc_rgb)
            active_violations: List[CompensationViolation] = []
            angle_deg: Optional[float] = None
            gate_ok = False

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    disp_bgr, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )
                lm_img = results.pose_landmarks.landmark
                vis_vals = [float(lm_img[idx].visibility) for idx in cfg.active_landmarks]
                min_vis = min(vis_vals)
                mean_vis = float(np.mean(vis_vals))
                vis_samples.append(mean_vis)

                # Görünürlük Kapısı (Visibility Gate >= 0.70)
                if min_vis >= 0.70:
                    gate_ok = True
                    # 3B world_landmarks varsa onu kullan, yoksa normalize 3B
                    src_lm = (
                        results.pose_world_landmarks.landmark
                        if results.pose_world_landmarks
                        else lm_img
                    )
                    raw_coords = np.array(
                        [[p.x, p.y, p.z] for p in src_lm], dtype=np.float64
                    )
                    smooth_coords = skel_filter.apply(raw_coords, now)
                    p_norm, _ = normalize_torso(smooth_coords)

                    # Başlangıç duruşunda kulak-omuz referansını kalibre et
                    if fsm.state == "S0_IDLE" and "ear_shoulder_dist" not in baseline:
                        baseline["ear_shoulder_dist"] = float(
                            np.linalg.norm(p_norm[7] - p_norm[11])
                        )

                    a_i, b_i, c_i = cfg.primary_joints
                    angle_deg = vector_angle_3d(p_norm[a_i], p_norm[b_i], p_norm[c_i])

                    fsm_alert = fsm.update(angle_deg, now)
                    if fsm_alert:
                        voice.speak(fsm_alert, now)

                    raw_cf = cfg.check_compensations(p_norm, baseline)
                    active_violations = debouncer.update(raw_cf)
                    if active_violations:
                        voice.speak(active_violations[0].message, now)

            # HUD Paneli
            cv2.rectangle(disp_bgr, (10, 10), (630, 165), (20, 24, 34), -1)
            cv2.putText(
                disp_bgr,
                f"{cfg.name_tr} | FPS: {fps:.1f}",
                (20, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
            )
            clahe_txt = f"CLAHE:{'AKTIF' if clahe.last_applied else 'BYPASS'}(L={clahe.last_mean_l:.0f})"
            f_txt = f"1E:{'ON' if skel_filter.enabled else 'OFF'}"
            m_txt = f"TTS:{'ON' if voice.enabled else 'OFF'}"
            cv2.putText(
                disp_bgr,
                f"{clahe_txt} | {f_txt} | {m_txt}",
                (20, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (180, 210, 240),
                1,
            )

            if not gate_ok:
                cv2.putText(
                    disp_bgr,
                    "GORUNURLUK KAPISI: Tum vucut kadraja girecek sekilde geri cekilin (vis>=0.70)",
                    (20, 92),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (0, 200, 255),
                    2,
                )
            else:
                ang_str = f"{angle_deg:.1f} deg" if angle_deg is not None else "--"
                hold_str = (
                    f" | Hold: {fsm.hold_elapsed:.1f}/{cfg.hold_duration_sec:.1f}s"
                    if fsm.state == "S2_PEAK_HOLD"
                    else ""
                )
                cv2.putText(
                    disp_bgr,
                    f"Aci: {ang_str} | Faz: {fsm.state}{hold_str}",
                    (20, 88),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (100, 255, 160),
                    2,
                )
                cv2.putText(
                    disp_bgr,
                    f"Gecerli: {fsm.valid_reps}/{cfg.prescribed_reps} | Yarim: {fsm.incomplete_reps} | Son DTW: {fsm.last_dtw_score:.1f}",
                    (20, 116),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    1,
                )
                if active_violations:
                    cv2.putText(
                        disp_bgr,
                        f"KOMPANSASYON: {active_violations[0].message}",
                        (20, 148),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (60, 80, 255),
                        2,
                    )
                else:
                    cv2.putText(
                        disp_bgr,
                        fsm.last_event_msg,
                        (20, 148),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (120, 240, 120),
                        1,
                    )

            cv2.imshow("PhysioSight - BIM437 PoC", disp_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif chr(key) in EXERCISES:
                ex_key = chr(key)
                cfg = EXERCISES[ex_key]
                fsm = HysteresisRepFSM(cfg)
                debouncer.reset()
                skel_filter.reset()
                baseline.clear()
            elif key == ord("f"):
                skel_filter.enabled = not skel_filter.enabled
            elif key == ord("c"):
                clahe.enabled = not clahe.enabled
            elif key == ord("m"):
                voice.enabled = not voice.enabled
            elif key == ord("r"):
                fsm.reset()
                debouncer.reset()
                baseline.clear()

    cap.release()
    cv2.destroyAllWindows()
    voice.close()

    telemetry = build_session_telemetry(
        cfg, fsm, debouncer, fps_samples, vis_samples, clahe_ever_active
    )
    print("\n=== SEANS SONU JSON TELEMETRI (ZERO-VIDEO RETENTION) ===")
    print(json.dumps(telemetry, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# 9. Kamerasız Algoritma Doğrulaması (--selftest)
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    print("PhysioSight PoC algoritmik self-test baslatiliyor...")

    # 1. Adaptive CLAHE testi (karanlık vs aydınlık kare)
    clahe = AdaptiveCLAHE(luminance_threshold=95.0)
    dark_img = np.full((120, 160, 3), 30, dtype=np.uint8)
    bright_img = np.full((120, 160, 3), 200, dtype=np.uint8)
    clahe.process(dark_img)
    assert clahe.last_applied is True, "Karanlik karede CLAHE devreye girmeliydi"
    clahe.process(bright_img)
    assert clahe.last_applied is False, "Aydinlik karede CLAHE bypass edilmeliydi"
    print("  [OK] Adaptive CLAHE (LAB L-kanali kosullu bypass)")

    # 2. 1-Euro Filtresi titreşim sönümleme testi
    rng = np.random.default_rng(42)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    noisy = 1.0 + rng.normal(0.0, 0.05, size=60)
    filtered = [f.filter(float(v), i / 30.0) for i, v in enumerate(noisy)]
    assert np.std(filtered[15:]) < np.std(noisy[15:]), "1E filtresi standart sapmayi dusurmeliydi"
    print(f"  [OK] 1-Euro Filter (std: {np.std(noisy[15:]):.4f} -> {np.std(filtered[15:]):.4f})")

    # 3. 3B Gövde Normalizasyonu ve Açı testi (90 derece dik açı)
    pts = np.zeros((33, 3), dtype=np.float64)
    pts[23] = [-0.1, 0.0, 0.0]
    pts[24] = [0.1, 0.0, 0.0]
    pts[11] = [-0.1, -0.5, 0.0]
    pts[12] = [0.1, -0.5, 0.0]
    pts[13] = [-0.6, -0.5, 0.0]  # Yatay uzatılmış kol -> 90 derece
    p_norm, l_torso = normalize_torso(pts)
    ang = vector_angle_3d(p_norm[23], p_norm[11], p_norm[13])
    assert abs(l_torso - 0.5) < 1e-6 and abs(ang - 90.0) < 0.5, f"Beklenen 90 deg, olculen {ang}"
    print(f"  [OK] 3B Govde Normalizasyonu (L_torso={l_torso:.2f}m) & Aci={ang:.1f} deg")

    # 4. 4 Fazlı Histerezisli FSM + DTW testi (1 yarım tekrar + 1 tam tekrar)
    cfg = EXERCISES["1"]
    fsm = HysteresisRepFSM(cfg)
    t = 0.0
    # Yarım tekrar: 15 -> 60 -> 15
    for a in [15, 35, 50, 60, 45, 18]:
        fsm.update(float(a), t)
        t += 0.1
    assert fsm.incomplete_reps == 1 and fsm.valid_reps == 0
    # Tam tekrar: 15 -> 90 (2.2 sn bekle) -> 15
    for a in [15, 35, 65, 90]:
        fsm.update(float(a), t)
        t += 0.1
    for _ in range(22):
        fsm.update(90.0, t)
        t += 0.1
    for a in [70, 40, 18]:
        fsm.update(float(a), t)
        t += 0.1
    assert fsm.valid_reps == 1 and fsm.last_dtw_score > 70.0
    print(f"  [OK] 4 Fazli FSM + DTW (Valid={fsm.valid_reps}, Incomplete={fsm.incomplete_reps}, DTW={fsm.last_dtw_score})")

    # 5. Kompansasyon Debounce testi (9 kare eşiği)
    deb = CompensationDebouncer(required_frames=9)
    viol = [CompensationViolation("TRUNK_LATERAL_LEAN", "Dik durun", 11.4)]
    for i in range(8):
        assert deb.update(viol) == [], "9 kareden once tetiklenmemeliydi"
    confirmed = deb.update(viol)
    assert len(confirmed) == 1 and deb.summary_list()[0]["occurrences"] == 1
    print("  [OK] Kompansasyon Debouncer (9 kare / ~300 ms)")

    # 6. JSON Telemetri çıktısı
    tel = build_session_telemetry(cfg, fsm, deb, [31.2, 30.8], [0.92, 0.90], True)
    assert tel["completed_valid_reps"] == 1 and tel["incomplete_reps"] == 1
    print("  [OK] JSON Telemetri semasi:\n" + json.dumps(tel, indent=2, ensure_ascii=False))
    print("Tum self-test kontrolleri basariyla gecti!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PhysioSight BIM437 PoC")
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi (varsayilan: 0)")
    parser.add_argument("--selftest", action="store_true", help="Kamerasiz algoritma dogrulamasi")
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
    else:
        run_live_demo(camera_index=args.camera)
