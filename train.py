#!/usr/bin/env python3
"""KickCoach v4.1 – Supervised-Learning- & Auto-Kalibrierungs-Pipeline (train.py).

Liest rekursiv alle 45-Spalten-Validierungs-CSVs unter data/**/*.csv ein,
ignoriert etwaige veraltete 'Chip'-Altzeilen defensiv, spiegelt Linksfuß-Schüsse
auf den Referenzfuß 'right', normiert Kraftwerte konsistent pro (player_id, foot),
schätzt orthogonale Feature-Gewichte über GroupKFold(player_id) + Permutation
Importance und aktualisiert model_params.json mit weichem Kaltstart-Blending
(alpha = min(1.0, n / 25.0)) für die 5 nativen Zieltechniken sowie dynamischer
Erkennung selbst erstellter Schusstechniken ab n >= 20 validen Schüssen.
"""

from __future__ import annotations

import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, KFold

SCHEMA_VERSION = "4.1.0"
COLD_START_TIMESTAMP = "2026-12-02T00:00:00Z"
MIN_SAMPLES_FULL_ML = 25
MIN_SAMPLES_BLEND_START = 5
MIN_CUSTOM_VALIDATION_SHOTS = 20
WEIGHT_FLOOR = 0.03

DEFAULT_POWER_REFERENCE: dict[str, float] = {
    "v_max_mps": 29.5,
    "v_treff_max_mps": 22.0,
    "a_peak_max_g": 72.0,
}

# Verbindliches 45-Spalten-CSV-Schema (100 % unverändert)
REQUIRED_CSV_COLUMNS: list[str] = [
    "shot_id",
    "timestamp_ms",
    "player_id",
    "foot",
    "goal_dist_m",
    "goal_width_m",
    "goal_height_m",
    "target_technique",
    "esp_shot_type",
    "height_level",
    "is_valid",
    "tech_score",
    "effet_score",
    "dip_score",
    "is_goal",
    "y_clicked_m",
    "z_clicked_m",
    "psi_n_deg",
    "alpha_n_deg",
    "T_stoss_ms",
    "a_peak_g",
    "dv_stoss_mps",
    "delta_max_cm",
    "dtheta_norm",
    "v_treff_mps",
    "v_normal_mps",
    "v_tan_mps",
    "E_tan",
    "Q_omega",
    "M_eff_kg",
    "k_ind",
    "v_ball_mps",
    "v_ball_kmh",
    "theta_pitch_deg",
    "phi_roll_deg",
    "alpha_rel_s1",
    "theta_ft_deg",
    "tau_half_ms",
    "y_goal_m",
    "z_goal_m",
    "on_target",
    "cal_e_Ball",
    "cal_pitch",
    "cal_yaw",
    "cal_gamma",
]

CORE_NUMERIC_COLUMNS: list[str] = [
    "tech_score",
    "psi_n_deg",
    "alpha_n_deg",
    "T_stoss_ms",
    "dtheta_norm",
    "v_treff_mps",
    "E_tan",
    "Q_omega",
    "v_ball_mps",
    "theta_pitch_deg",
    "phi_roll_deg",
    "alpha_rel_s1",
    "theta_ft_deg",
    "tau_half_ms",
]

CANONICAL_TECHNIQUES: list[str] = [
    "Vollspann",
    "Flatterball",
    "Innenseite-Effet",
    "Aussenrist",
    "Top-Spin",
]
BASE_TECHNIQUES: list[str] = CANONICAL_TECHNIQUES

# Entfallene Alt-Technik (defensiv beim CSV-Import ignorieren, niemals als Custom-Technik lernen)
DEPRECATED_TECHNIQUES: set[str] = {
    "chip",
    "heber",
    "lupfer",
}

TECHNIQUE_ALIASES: dict[str, str] = {
    "vollspann": "Vollspann",
    "power": "Vollspann",
    "flatterball": "Flatterball",
    "knuckleball": "Flatterball",
    "knuckle": "Flatterball",
    "innenseite-effet": "Innenseite-Effet",
    "innenseite_effet": "Innenseite-Effet",
    "innenseite": "Innenseite-Effet",
    "innenrist": "Innenseite-Effet",
    "finesse": "Innenseite-Effet",
    "schlenzer": "Innenseite-Effet",
    "aussenrist": "Aussenrist",
    "außenrist": "Aussenrist",
    "trivela": "Aussenrist",
    "top-spin": "Top-Spin",
    "topspin": "Top-Spin",
    "top_spin": "Top-Spin",
    "dip": "Top-Spin",
}

# 9 orthogonale Kern-Kennwerte für dynamische Custom-Techniken
CUSTOM_TECHNIQUE_FEATURES: list[str] = [
    "E_tan",
    "psi_n_deg",
    "phi_roll_deg",
    "Q_omega",
    "dtheta_norm",
    "theta_pitch_deg",
    "theta_ft_deg",
    "T_stoss_ms",
    "v_ball_rel",
]

CUSTOM_FEATURE_META: dict[str, dict[str, Any]] = {
    "E_tan": {
        "unit": "-",
        "label": "Tangentiales Scherverhältnis (Spin / Effet)",
        "default_tol": 0.16,
        "min_span": 0.04,
        "digits": 3,
    },
    "psi_n_deg": {
        "unit": "°",
        "label": "Horizontaler Treffwinkel",
        "default_tol": 25.0,
        "min_span": 6.0,
        "digits": 2,
    },
    "phi_roll_deg": {
        "unit": "°",
        "label": "Schuh-Kippwinkel (Roll)",
        "default_tol": 20.0,
        "min_span": 6.0,
        "digits": 2,
    },
    "Q_omega": {
        "unit": "-",
        "label": "Drehraten-Erhaltung (Steifigkeit)",
        "default_tol": 0.14,
        "min_span": 0.04,
        "digits": 3,
    },
    "dtheta_norm": {
        "unit": "°/(m/s)",
        "label": "Sprunggelenk-Stabilität (Wegknicken)",
        "default_tol": 0.18,
        "min_span": 0.04,
        "digits": 3,
    },
    "theta_pitch_deg": {
        "unit": "°",
        "label": "Schuh-Neigung (Pitch)",
        "default_tol": 18.0,
        "min_span": 6.0,
        "digits": 2,
    },
    "theta_ft_deg": {
        "unit": "°",
        "label": "Durchschwungwinkel",
        "default_tol": 24.0,
        "min_span": 6.0,
        "digits": 2,
    },
    "T_stoss_ms": {
        "unit": "ms",
        "label": "Stoßkontaktzeit",
        "default_tol": 2.5,
        "min_span": 0.8,
        "digits": 2,
    },
    "v_ball_rel": {
        "unit": "x Max",
        "label": "Relative Schusshärte",
        "default_tol": 0.28,
        "min_span": 0.06,
        "digits": 3,
    },
}


def build_cold_start_params() -> dict[str, Any]:
    """Erzeugt die 6660-Hz-MC-validierten Kaltstart-Parameter für die 5 Zieltechniken."""
    return {
        "schema_version": SCHEMA_VERSION,
        "trained_at": COLD_START_TIMESTAMP,
        "training_mode": "physics_cold_start",
        "min_samples_full_ml": MIN_SAMPLES_FULL_ML,
        "sample_counts_per_technique": {tech: 0 for tech in CANONICAL_TECHNIQUES},
        "default_power_reference": copy.deepcopy(DEFAULT_POWER_REFERENCE),
        "techniques": {
            "Vollspann": {
                "label": "Vollspann (Kraftstoß)",
                "blend_alpha": 0.0,
                "features": {
                    "v_ball_rel": {
                        "mode": "maximize",
                        "target_min": 0.85,
                        "target_max": 1.05,
                        "tolerance_outer": 0.35,
                        "weight": 0.24,
                        "unit": "x Max",
                        "label": "Relative Schusshärte",
                    },
                    "Q_omega": {
                        "mode": "sweet_spot",
                        "target_min": 0.75,
                        "target_max": 0.83,
                        "tolerance_outer": 0.14,
                        "weight": 0.20,
                        "unit": "-",
                        "label": "Drehraten-Erhaltung (Steifigkeit)",
                    },
                    "dtheta_norm": {
                        "mode": "minimize",
                        "target_min": 0.00,
                        "target_max": 0.23,
                        "tolerance_outer": 0.20,
                        "weight": 0.16,
                        "unit": "°/(m/s)",
                        "label": "Sprunggelenk-Stabilität (Wegknicken)",
                    },
                    "psi_n_deg": {
                        "mode": "sweet_spot",
                        "target_min": -10.0,
                        "target_max": 10.0,
                        "tolerance_outer": 25.0,
                        "weight": 0.14,
                        "unit": "°",
                        "label": "Frontaler Treffwinkel",
                    },
                    "theta_ft_deg": {
                        "mode": "sweet_spot",
                        "target_min": 56.0,
                        "target_max": 86.0,
                        "tolerance_outer": 28.0,
                        "weight": 0.14,
                        "unit": "°",
                        "label": "Durchschwungwinkel",
                    },
                    "tau_half_ms": {
                        "mode": "sweet_spot",
                        "target_min": 52.0,
                        "target_max": 74.0,
                        "tolerance_outer": 26.0,
                        "weight": 0.06,
                        "unit": "ms",
                        "label": "Brems-Halbwertszeit",
                    },
                    "alpha_rel_s1": {
                        "mode": "maximize",
                        "target_min": 1.10,
                        "target_max": 4.00,
                        "tolerance_outer": 1.40,
                        "weight": 0.06,
                        "unit": "1/s",
                        "label": "Beschleunigungszug im Treffpunkt",
                    },
                },
                "height_overrides": {
                    "low": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -64.0,
                            "target_max": -50.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -14.0,
                            "target_max": -4.0,
                            "tolerance_outer": 10.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "mid": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -52.0,
                            "target_max": -38.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -22.5,
                            "target_max": -10.0,
                            "tolerance_outer": 11.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "high": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -39.0,
                            "target_max": -25.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -32.0,
                            "target_max": -17.5,
                            "tolerance_outer": 12.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                },
                "cap_rules": [
                    {
                        "feature": "psi_n_deg",
                        "op": "abs_gt",
                        "threshold": 32.0,
                        "max_score": 60.0,
                        "reason": "Kein frontaler Vollspann-Kontakt (stark seitlicher Treffwinkel)",
                    },
                    {
                        "feature": "Q_omega",
                        "op": "lt",
                        "threshold": 0.62,
                        "max_score": 65.0,
                        "reason": "Sprunggelenk beim Kontakt zu weich nachgegeben",
                    },
                ],
            },
            "Flatterball": {
                "label": "Flatterball (Knuckleball)",
                "blend_alpha": 0.0,
                "features": {
                    "E_tan": {
                        "mode": "minimize",
                        "target_min": 0.00,
                        "target_max": 0.055,
                        "tolerance_outer": 0.12,
                        "weight": 0.26,
                        "unit": "-",
                        "label": "Minimales Effet-Scherverhältnis",
                    },
                    "Q_omega": {
                        "mode": "maximize",
                        "target_min": 0.81,
                        "target_max": 0.92,
                        "tolerance_outer": 0.12,
                        "weight": 0.18,
                        "unit": "-",
                        "label": "Maximale Gelenkverriegelung",
                    },
                    "dtheta_norm": {
                        "mode": "minimize",
                        "target_min": 0.00,
                        "target_max": 0.095,
                        "tolerance_outer": 0.14,
                        "weight": 0.16,
                        "unit": "°/(m/s)",
                        "label": "Minimales Gelenk-Wegknicken",
                    },
                    "theta_ft_deg": {
                        "mode": "sweet_spot",
                        "target_min": 20.0,
                        "target_max": 36.0,
                        "tolerance_outer": 18.0,
                        "weight": 0.16,
                        "unit": "°",
                        "label": "Kurzer Punch-Durchschwung",
                    },
                    "tau_half_ms": {
                        "mode": "sweet_spot",
                        "target_min": 19.0,
                        "target_max": 34.0,
                        "tolerance_outer": 20.0,
                        "weight": 0.10,
                        "unit": "ms",
                        "label": "Abruptes Abstoppen (Punch)",
                    },
                    "alpha_rel_s1": {
                        "mode": "maximize",
                        "target_min": 1.80,
                        "target_max": 4.50,
                        "tolerance_outer": 1.50,
                        "weight": 0.06,
                        "unit": "1/s",
                        "label": "Explosiver Zug in den Ball",
                    },
                    "v_ball_rel": {
                        "mode": "maximize",
                        "target_min": 0.83,
                        "target_max": 1.06,
                        "tolerance_outer": 0.30,
                        "weight": 0.08,
                        "unit": "x Max",
                        "label": "Relative Schusshärte",
                    },
                },
                "height_overrides": {
                    "low": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -63.0,
                            "target_max": -49.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -14.0,
                            "target_max": -4.0,
                            "tolerance_outer": 10.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "mid": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -51.0,
                            "target_max": -37.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -22.5,
                            "target_max": -10.0,
                            "tolerance_outer": 11.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "high": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -38.0,
                            "target_max": -24.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -32.0,
                            "target_max": -17.5,
                            "tolerance_outer": 12.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                },
                "cap_rules": [
                    {
                        "feature": "E_tan",
                        "op": "gt",
                        "threshold": 0.14,
                        "max_score": 55.0,
                        "reason": "Zu viel Effet/Brush – Ball rotiert statt zu flattern",
                    },
                    {
                        "feature": "theta_ft_deg",
                        "op": "gt",
                        "threshold": 44.0,
                        "max_score": 65.0,
                        "reason": "Durchschwung zu lang – kein trockener Knuckle-Stopp",
                    },
                ],
            },
            "Innenseite-Effet": {
                "label": "Innenseite-Effet (Schlenzer)",
                "blend_alpha": 0.0,
                "features": {
                    "E_tan": {
                        "mode": "sweet_spot",
                        "target_min": 0.22,
                        "target_max": 0.42,
                        "tolerance_outer": 0.18,
                        "weight": 0.26,
                        "unit": "-",
                        "label": "Effet-Scherverhältnis (Seitschnitt)",
                    },
                    "psi_n_deg": {
                        "mode": "sweet_spot",
                        "target_min": 48.0,
                        "target_max": 76.0,
                        "tolerance_outer": 26.0,
                        "weight": 0.20,
                        "unit": "°",
                        "label": "Geöffneter Innenrist-Winkel",
                    },
                    "phi_roll_deg": {
                        "mode": "sweet_spot",
                        "target_min": 21.0,
                        "target_max": 44.0,
                        "tolerance_outer": 22.0,
                        "weight": 0.16,
                        "unit": "°",
                        "label": "Schuh-Außenkanten-Öffnung (Roll)",
                    },
                    "Q_omega": {
                        "mode": "sweet_spot",
                        "target_min": 0.74,
                        "target_max": 0.83,
                        "tolerance_outer": 0.14,
                        "weight": 0.14,
                        "unit": "-",
                        "label": "Gelenkführung im Kontakt",
                    },
                    "theta_ft_deg": {
                        "mode": "sweet_spot",
                        "target_min": 41.0,
                        "target_max": 62.0,
                        "tolerance_outer": 24.0,
                        "weight": 0.12,
                        "unit": "°",
                        "label": "Geführter Schlenzer-Durchschwung",
                    },
                    "v_ball_rel": {
                        "mode": "sweet_spot",
                        "target_min": 0.53,
                        "target_max": 0.75,
                        "tolerance_outer": 0.25,
                        "weight": 0.12,
                        "unit": "x Max",
                        "label": "Kontrolliertes Schlenzer-Tempo",
                    },
                },
                "height_overrides": {
                    "low": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -39.0,
                            "target_max": -25.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -14.0,
                            "target_max": -4.0,
                            "tolerance_outer": 10.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "mid": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -27.0,
                            "target_max": -12.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -22.5,
                            "target_max": -10.0,
                            "tolerance_outer": 11.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "high": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -14.0,
                            "target_max": 1.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -32.0,
                            "target_max": -17.5,
                            "tolerance_outer": 12.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                },
                "cap_rules": [
                    {
                        "feature": "psi_n_deg",
                        "op": "lt",
                        "threshold": 22.0,
                        "max_score": 58.0,
                        "reason": "Fuß kaum geöffnet – zu frontal für einen Innenrist-Schlenzer",
                    },
                    {
                        "feature": "E_tan",
                        "op": "lt",
                        "threshold": 0.15,
                        "max_score": 60.0,
                        "reason": "Zu wenig Tangential-Effet am Ball erzeugt",
                    },
                ],
            },
            "Aussenrist": {
                "label": "Außenrist",
                "blend_alpha": 0.0,
                "features": {
                    "E_tan": {
                        "mode": "sweet_spot",
                        "target_min": 0.25,
                        "target_max": 0.45,
                        "tolerance_outer": 0.18,
                        "weight": 0.26,
                        "unit": "-",
                        "label": "Effet-Scherverhältnis (Außenschnitt)",
                    },
                    "psi_n_deg": {
                        "mode": "sweet_spot",
                        "target_min": -68.0,
                        "target_max": -38.0,
                        "tolerance_outer": 26.0,
                        "weight": 0.20,
                        "unit": "°",
                        "label": "Eingedrehter Außenrist-Winkel",
                    },
                    "phi_roll_deg": {
                        "mode": "sweet_spot",
                        "target_min": -41.0,
                        "target_max": -17.0,
                        "tolerance_outer": 20.0,
                        "weight": 0.16,
                        "unit": "°",
                        "label": "Schuh-Innenkanten-Neigung (Roll)",
                    },
                    "Q_omega": {
                        "mode": "sweet_spot",
                        "target_min": 0.68,
                        "target_max": 0.78,
                        "tolerance_outer": 0.15,
                        "weight": 0.14,
                        "unit": "-",
                        "label": "Sprunggelenk-Festigkeit",
                    },
                    "theta_ft_deg": {
                        "mode": "sweet_spot",
                        "target_min": 40.0,
                        "target_max": 63.0,
                        "tolerance_outer": 24.0,
                        "weight": 0.12,
                        "unit": "°",
                        "label": "Durchschwungwinkel",
                    },
                    "v_ball_rel": {
                        "mode": "sweet_spot",
                        "target_min": 0.59,
                        "target_max": 0.85,
                        "tolerance_outer": 0.26,
                        "weight": 0.12,
                        "unit": "x Max",
                        "label": "Relative Außenrist-Schusshärte",
                    },
                },
                "height_overrides": {
                    "low": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -56.0,
                            "target_max": -41.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -14.0,
                            "target_max": -4.0,
                            "tolerance_outer": 10.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "mid": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -43.0,
                            "target_max": -29.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -22.5,
                            "target_max": -10.0,
                            "tolerance_outer": 11.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "high": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -31.0,
                            "target_max": -17.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -32.0,
                            "target_max": -17.5,
                            "tolerance_outer": 12.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                },
                "cap_rules": [
                    {
                        "feature": "psi_n_deg",
                        "op": "gt",
                        "threshold": -15.0,
                        "max_score": 58.0,
                        "reason": "Kein Außenrist-Treffwinkel (Fuß nicht nach innen eingedreht)",
                    },
                    {
                        "feature": "E_tan",
                        "op": "lt",
                        "threshold": 0.15,
                        "max_score": 62.0,
                        "reason": "Zu wenig seitlicher Schnitt am Ball",
                    },
                ],
            },
            "Top-Spin": {
                "label": "Top-Spin (Fallender Dip-Stoß)",
                "blend_alpha": 0.0,
                "features": {
                    "E_tan": {
                        "mode": "sweet_spot",
                        "target_min": 0.17,
                        "target_max": 0.34,
                        "tolerance_outer": 0.15,
                        "weight": 0.24,
                        "unit": "-",
                        "label": "Aufwärts-Brush (Top-Spin-Übertragung)",
                    },
                    "alpha_rel_s1": {
                        "mode": "maximize",
                        "target_min": 1.80,
                        "target_max": 4.20,
                        "tolerance_outer": 1.50,
                        "weight": 0.16,
                        "unit": "1/s",
                        "label": "Aktiver Aufwärts-Peitschenzug",
                    },
                    "psi_n_deg": {
                        "mode": "sweet_spot",
                        "target_min": 6.0,
                        "target_max": 26.0,
                        "tolerance_outer": 20.0,
                        "weight": 0.16,
                        "unit": "°",
                        "label": "Halbfrontaler Innenspann-Treffwinkel",
                    },
                    "v_ball_rel": {
                        "mode": "sweet_spot",
                        "target_min": 0.75,
                        "target_max": 0.98,
                        "tolerance_outer": 0.28,
                        "weight": 0.14,
                        "unit": "x Max",
                        "label": "Hohe Freistoß-Schusshärte",
                    },
                    "Q_omega": {
                        "mode": "sweet_spot",
                        "target_min": 0.76,
                        "target_max": 0.84,
                        "tolerance_outer": 0.14,
                        "weight": 0.12,
                        "unit": "-",
                        "label": "Verriegeltes Sprunggelenk",
                    },
                    "theta_ft_deg": {
                        "mode": "sweet_spot",
                        "target_min": 48.0,
                        "target_max": 72.0,
                        "tolerance_outer": 24.0,
                        "weight": 0.10,
                        "unit": "°",
                        "label": "Hoher Peitschen-Durchschwung",
                    },
                    "phi_roll_deg": {
                        "mode": "sweet_spot",
                        "target_min": 1.0,
                        "target_max": 19.0,
                        "tolerance_outer": 18.0,
                        "weight": 0.08,
                        "unit": "°",
                        "label": "Leichte Innenspann-Schuhneigung",
                    },
                },
                "height_overrides": {
                    "low": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -58.0,
                            "target_max": -44.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -14.0,
                            "target_max": -4.0,
                            "tolerance_outer": 10.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "mid": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -46.0,
                            "target_max": -32.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -22.5,
                            "target_max": -10.0,
                            "tolerance_outer": 11.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                    "high": {
                        "theta_pitch_deg": {
                            "mode": "sweet_spot",
                            "target_min": -34.0,
                            "target_max": -20.0,
                            "tolerance_outer": 18.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Schuh-Pitchwinkel",
                        },
                        "alpha_n_deg": {
                            "mode": "sweet_spot",
                            "target_min": -32.0,
                            "target_max": -17.5,
                            "tolerance_outer": 12.0,
                            "weight": 0.10,
                            "unit": "°",
                            "label": "Vertikaler Stoßwinkel",
                        },
                    },
                },
                "cap_rules": [
                    {
                        "feature": "E_tan",
                        "op": "lt",
                        "threshold": 0.11,
                        "max_score": 60.0,
                        "reason": "Zu wenig Aufwärts-Brush am Ball – kaum Top-Spin-Dip erzeugt",
                    },
                    {
                        "feature": "psi_n_deg",
                        "op": "gt",
                        "threshold": 40.0,
                        "max_score": 62.0,
                        "reason": "Fuß zu weit geöffnet – eher weicher Innenrist-Schlenzer als Top-Spin",
                    },
                    {
                        "feature": "psi_n_deg",
                        "op": "lt",
                        "threshold": -12.0,
                        "max_score": 60.0,
                        "reason": "Außenrist-Treffpunkt statt halbfrontalem Innenspann-Top-Spin",
                    },
                ],
            },
        },
    }


def is_deprecated_technique(raw_name: Any) -> bool:
    """Prüft defensiv auf entfallene Alt-Techniken (z. B. 'Chip' / 'Heber' / 'Lupfer')."""
    if raw_name is None or (isinstance(raw_name, float) and np.isnan(raw_name)):
        return False
    return str(raw_name).strip().lower() in DEPRECATED_TECHNIQUES


def normalize_technique_name(raw_name: Any) -> str:
    """Normalisiert bekannte Tippvarianten auf die 5 Zieltechniken und erhält Custom-Namen."""
    if raw_name is None or (isinstance(raw_name, float) and np.isnan(raw_name)):
        return ""
    cleaned = str(raw_name).strip()
    if not cleaned:
        return ""
    key = cleaned.lower()
    if key in DEPRECATED_TECHNIQUES:
        return ""
    return TECHNIQUE_ALIASES.get(key, cleaned)


def normalize_foot(raw_foot: Any) -> str:
    """Normalisiert Fuß-Bezeichnungen auf 'left' oder 'right'."""
    if raw_foot is None or (isinstance(raw_foot, float) and np.isnan(raw_foot)):
        return "right"
    val = str(raw_foot).strip().lower()
    if val in {"left", "l", "links"}:
        return "left"
    return "right"


def normalize_weights_dict(weights: dict[str, float]) -> dict[str, float]:
    """Normiert Feature-Gewichte mit striktem Mindest-Floor (0.03) exakt auf Summe == 1.0000."""
    keys = list(weights.keys())
    if not keys:
        return {}
    n_k = len(keys)
    floor = min(WEIGHT_FLOOR, 1.0 / n_k)
    arr = np.array([max(0.0, float(weights[k])) for k in keys], dtype=float)
    if float(arr.sum()) <= 1e-9:
        arr = np.ones(n_k, dtype=float) / n_k
    else:
        arr = arr / float(arr.sum())

    # Iteratives Floor-Clipping + Renormierung der freien Gewichte, damit w_i >= floor UND sum(w_i) == 1.0 gilt
    fixed = np.zeros(n_k, dtype=bool)
    result = np.copy(arr)
    for _ in range(n_k):
        below = (~fixed) & (result < floor)
        if not np.any(below):
            break
        result[below] = floor
        fixed[below] = True
        free = ~fixed
        if not np.any(free):
            result[:] = 1.0 / n_k
            break
        remaining_mass = max(0.0, 1.0 - float(np.sum(result[fixed])))
        free_sum = float(np.sum(result[free]))
        if free_sum <= 1e-9:
            result[free] = remaining_mass / int(np.sum(free))
        else:
            result[free] = result[free] / free_sum * remaining_mass

    rounded = {k: round(float(val), 4) for k, val in zip(keys, result)}
    diff = round(1.0 - sum(rounded.values()), 4)
    if abs(diff) > 0:
        max_key = max(rounded, key=lambda k: rounded[k])
        rounded[max_key] = round(rounded[max_key] + diff, 4)
    return rounded


def load_and_prepare_dataset(data_dir: Path) -> pd.DataFrame:
    """Liest alle CSVs unter data/**/*.csv ein, validiert das 45-Spalten-Schema, spiegelt und normiert."""
    if not data_dir.exists():
        return pd.DataFrame()

    csv_files = sorted(data_dir.rglob("*.csv"))
    if not csv_files:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    required_set = set(REQUIRED_CSV_COLUMNS)

    for csv_path in csv_files:
        try:
            df_part = pd.read_csv(csv_path)
        except Exception as exc:
            print(f"[WARN] Konnte CSV '{csv_path}' nicht lesen: {exc}", file=sys.stderr)
            continue

        missing_cols = required_set - set(df_part.columns)
        if missing_cols:
            print(
                f"[WARN] Überspringe '{csv_path}': Fehlende Pflichtspalten aus 45er-Schema: {sorted(missing_cols)}",
                file=sys.stderr,
            )
            continue

        df_part = df_part[REQUIRED_CSV_COLUMNS].copy()
        df_part["_source_file"] = str(csv_path.as_posix())
        frames.append(df_part)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    # Deduplizierung über (_source_file, shot_id, timestamp_ms)
    df = df.drop_duplicates(subset=["_source_file", "shot_id", "timestamp_ms"], keep="last").copy()

    # Strikt auf is_valid == 1 filtern
    is_valid_num = pd.to_numeric(df["is_valid"], errors="coerce")
    df = df[is_valid_num == 1].copy()
    if df.empty:
        return pd.DataFrame()

    # Numerische Konvertierung & Endlichkeitsprüfung
    optional_numeric = [
        "effet_score",
        "dip_score",
        "is_goal",
        "y_clicked_m",
        "z_clicked_m",
        "y_goal_m",
        "z_goal_m",
        "a_peak_g",
        "dv_stoss_mps",
        "delta_max_cm",
        "v_normal_mps",
        "v_tan_mps",
        "M_eff_kg",
        "k_ind",
        "v_ball_kmh",
    ]
    for col in CORE_NUMERIC_COLUMNS + optional_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    finite_mask = np.ones(len(df), dtype=bool)
    for col in CORE_NUMERIC_COLUMNS:
        finite_mask &= np.isfinite(df[col].to_numpy(dtype=float))
    df = df[finite_mask].copy()
    if df.empty:
        return pd.DataFrame()

    # Normalisiere player_id, foot, target_technique, height_level
    df["player_id"] = (
        df["player_id"]
        .fillna("P01")
        .astype(str)
        .str.strip()
        .replace("", "P01")
    )
    df["foot"] = df["foot"].apply(normalize_foot)

    # Entfallene Alt-Zeilen (z. B. target_technique == 'Chip') defensiv ignorieren
    deprecated_mask = df["target_technique"].apply(is_deprecated_technique)
    n_deprecated = int(deprecated_mask.sum())
    if n_deprecated > 0:
        print(
            f"[INFO] Ignoriere {n_deprecated} veraltete 'Chip'-CSV-Zeilen defensiv (5-Klassen-System).",
            file=sys.stderr,
        )
        df = df[~deprecated_mask].copy()
        if df.empty:
            return pd.DataFrame()

    df["target_technique"] = df["target_technique"].apply(normalize_technique_name)
    df = df[df["target_technique"] != ""].copy()
    if df.empty:
        return pd.DataFrame()

    df["height_level"] = (
        df["height_level"]
        .fillna("mid")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Linksfuß-Spiegelung auf Referenzfuß 'right' (psi_n_deg *= -1, phi_roll_deg *= -1)
    left_mask = df["foot"] == "left"
    for mirror_col in ["psi_n_deg", "phi_roll_deg", "y_goal_m", "y_clicked_m"]:
        if mirror_col in df.columns:
            df.loc[left_mask, mirror_col] = -1.0 * df.loc[left_mask, mirror_col]

    # Konsistente Kraft-Normierung pro (player_id, foot) ohne Kalibrier-Sperre
    apply_power_normalization(df)
    return df


def apply_power_normalization(df: pd.DataFrame) -> None:
    """Berechnet v_ball_rel und v_treff_rel hierarchisch je (player_id, foot)."""
    vollspann_df = df[df["target_technique"] == "Vollspann"]
    default_v_max = float(DEFAULT_POWER_REFERENCE["v_max_mps"])
    default_vt_max = float(DEFAULT_POWER_REFERENCE["v_treff_max_mps"])

    v_max_refs = np.full(len(df), default_v_max, dtype=float)
    v_treff_refs = np.full(len(df), default_vt_max, dtype=float)

    for (pid, foot), group_idx in df.groupby(["player_id", "foot"]).groups.items():
        vs_pf = vollspann_df[(vollspann_df["player_id"] == pid) & (vollspann_df["foot"] == foot)]
        vs_p = vollspann_df[vollspann_df["player_id"] == pid]
        all_pf = df.loc[group_idx]

        if len(vs_pf) >= 3:
            v_ref = float(np.clip(np.percentile(vs_pf["v_ball_mps"], 95), 16.0, 42.0))
            vt_ref = float(np.clip(np.percentile(vs_pf["v_treff_mps"], 95), 12.0, 32.0))
        elif len(vs_p) >= 3:
            scale = 0.90 if foot == "left" else 1.00
            v_ref = float(np.clip(scale * np.percentile(vs_p["v_ball_mps"], 95), 16.0, 42.0))
            vt_ref = float(np.clip(scale * np.percentile(vs_p["v_treff_mps"], 95), 12.0, 32.0))
        elif len(all_pf) >= 5:
            v_ref = float(np.clip(np.percentile(all_pf["v_ball_mps"], 95), 16.0, 42.0))
            vt_ref = float(np.clip(np.percentile(all_pf["v_treff_mps"], 95), 12.0, 32.0))
        else:
            v_ref = default_v_max
            vt_ref = default_vt_max

        pos = df.index.get_indexer(group_idx)
        v_max_refs[pos] = v_ref
        v_treff_refs[pos] = vt_ref

    df["v_ball_rel"] = df["v_ball_mps"].to_numpy(dtype=float) / np.maximum(v_max_refs, 1e-6)
    df["v_treff_rel"] = df["v_treff_mps"].to_numpy(dtype=float) / np.maximum(v_treff_refs, 1e-6)


def compute_target_variable(df_tech: pd.DataFrame, technique_name: str) -> np.ndarray:
    """Berechnet y_target für die 5 Zieltechniken sowie Fallback für Custom-Techniken."""
    tech = df_tech["tech_score"].to_numpy(dtype=float)
    effet = df_tech["effet_score"].to_numpy(dtype=float)
    dip = df_tech["dip_score"].to_numpy(dtype=float)

    if technique_name == "Vollspann":
        return tech.copy()

    if technique_name in {"Innenseite-Effet", "Aussenrist"}:
        has_effet = np.isfinite(effet)
        return np.where(has_effet, 0.70 * tech + 0.30 * effet, tech)

    if technique_name in {"Flatterball", "Top-Spin"}:
        has_dip = np.isfinite(dip)
        return np.where(has_dip, 0.70 * tech + 0.30 * dip, tech)

    # Custom-Technik: Nutze effet_score und/oder dip_score falls vorhanden, sonst tech_score
    has_effet = np.isfinite(effet)
    has_dip = np.isfinite(dip)
    y = tech.copy()
    both = has_effet & has_dip
    only_effet = has_effet & (~has_dip)
    only_dip = (~has_effet) & has_dip
    y[both] = 0.70 * tech[both] + 0.15 * effet[both] + 0.15 * dip[both]
    y[only_effet] = 0.70 * tech[only_effet] + 0.30 * effet[only_effet]
    y[only_dip] = 0.70 * tech[only_dip] + 0.30 * dip[only_dip]
    return y


def estimate_permutation_weights(
    df_tech: pd.DataFrame,
    feature_names: list[str],
    y_target: np.ndarray,
    fallback_weights: dict[str, float],
) -> dict[str, float]:
    """Schätzt orthogonale Feature-Gewichte via GroupKFold(player_id) + Permutation Importance."""
    n_samples = len(df_tech)
    if n_samples < 6 or float(np.std(y_target)) <= 1e-6:
        return normalize_weights_dict(fallback_weights)

    X = df_tech[feature_names].to_numpy(dtype=float)
    groups = df_tech["player_id"].to_numpy(dtype=str)
    unique_players = np.unique(groups)
    n_unique_players = len(unique_players)

    if n_unique_players >= 2 and n_samples >= 10:
        n_splits = min(5, n_unique_players)
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, y_target, groups=groups))
    else:
        n_splits = min(5, max(2, n_samples // 4))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(splitter.split(X, y_target))

    fold_importances: list[np.ndarray] = []

    for train_idx, test_idx in splits:
        if len(train_idx) < 3 or len(test_idx) < 2:
            continue
        X_train, y_train = X[train_idx], y_target[train_idx]
        X_test, y_test = X[test_idx], y_target[test_idx]

        rf = RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=3,
            random_state=42,
        )
        rf.fit(X_train, y_train)
        perm = permutation_importance(
            rf,
            X_test,
            y_test,
            n_repeats=20,
            random_state=42,
            scoring="neg_mean_absolute_error",
        )
        fold_importances.append(np.maximum(0.0, perm.importances_mean))

    if not fold_importances:
        return normalize_weights_dict(fallback_weights)

    mean_imp = np.mean(np.vstack(fold_importances), axis=0)
    mean_imp = np.maximum(0.0, mean_imp)

    if float(mean_imp.sum()) <= 1e-9:
        return normalize_weights_dict(fallback_weights)

    raw_weights = {feat: float(val) for feat, val in zip(feature_names, mean_imp)}
    return normalize_weights_dict(raw_weights)


def select_top_executions(df_tech: pd.DataFrame, y_target: np.ndarray) -> pd.DataFrame:
    """Filtert Top-Ausführungen (y_target >= 8.0; falls < 5 vorhanden, obere 30 %)."""
    top_mask = y_target >= 8.0
    if int(np.sum(top_mask)) >= 5:
        return df_tech.iloc[np.where(top_mask)[0]]
    k = max(min(len(df_tech), 5), int(np.ceil(0.30 * len(df_tech))))
    order = np.argsort(y_target)[::-1][:k]
    return df_tech.iloc[order]


def estimate_feature_corridor_and_tolerance(
    all_vals: np.ndarray,
    top_vals: np.ndarray,
    weak_vals: np.ndarray,
    mode: str,
    phys_min: float,
    phys_max: float,
    phys_tol: float,
    min_span: float = 0.01,
) -> tuple[float, float, float]:
    """Berechnet datengetriebene [target_min_ml, target_max_ml] und tolerance_outer_ml."""
    if mode == "sweet_spot":
        t_min_ml = float(np.percentile(top_vals, 15))
        t_max_ml = float(np.percentile(top_vals, 85))
        if t_max_ml - t_min_ml < min_span:
            mid = 0.5 * (t_min_ml + t_max_ml)
            t_min_ml = mid - 0.5 * min_span
            t_max_ml = mid + 0.5 * min_span
    elif mode == "maximize":
        t_min_ml = float(np.percentile(top_vals, 25))
        t_max_ml = float(max(phys_max, np.percentile(top_vals, 90)))
        if t_max_ml <= t_min_ml:
            t_max_ml = t_min_ml + max(min_span, 0.10)
    elif mode == "minimize":
        t_min_ml = float(phys_min)
        t_max_ml = float(max(t_min_ml + min_span, np.percentile(top_vals, 75)))
    else:
        t_min_ml = float(np.percentile(top_vals, 15))
        t_max_ml = float(np.percentile(top_vals, 85))

    iqr_all = float(np.percentile(all_vals, 75) - np.percentile(all_vals, 25))
    iqr_based_tol = max(1.8 * iqr_all, 0.5 * phys_tol)

    if len(weak_vals) >= 3:
        w_p15 = float(np.percentile(weak_vals, 15))
        w_p85 = float(np.percentile(weak_vals, 85))
        dist_low = max(0.0, t_min_ml - w_p15)
        dist_high = max(0.0, w_p85 - t_max_ml)
        weak_dist = max(dist_low, dist_high)
        raw_tol_ml = max(weak_dist, iqr_based_tol)
    else:
        raw_tol_ml = iqr_based_tol

    tol_ml = float(np.clip(raw_tol_ml, 0.4 * phys_tol, 2.5 * phys_tol))
    return t_min_ml, t_max_ml, tol_ml


def update_base_technique(
    tech_name: str,
    phys_profile: dict[str, Any],
    df_tech: pd.DataFrame,
) -> dict[str, Any]:
    """Aktualisiert eine der 5 Zieltechniken inkl. Kaltstart-Blending."""
    updated = copy.deepcopy(phys_profile)
    n_valid = len(df_tech)
    if n_valid < MIN_SAMPLES_BLEND_START:
        updated["blend_alpha"] = 0.0
        return updated

    alpha = 1.0 if n_valid >= MIN_SAMPLES_FULL_ML else round(n_valid / float(MIN_SAMPLES_FULL_ML), 3)
    updated["blend_alpha"] = alpha

    feature_names = list(phys_profile["features"].keys())
    y_target = compute_target_variable(df_tech, tech_name)
    top_df = select_top_executions(df_tech, y_target)
    weak_df = df_tech.iloc[np.where(y_target <= 5.0)[0]]

    phys_weights = {k: float(v["weight"]) for k, v in phys_profile["features"].items()}
    ml_weights = estimate_permutation_weights(df_tech, feature_names, y_target, phys_weights)

    blended_weights_raw: dict[str, float] = {}
    for feat_name in feature_names:
        f_phys = phys_profile["features"][feat_name]
        mode = f_phys["mode"]
        p_min = float(f_phys["target_min"])
        p_max = float(f_phys["target_max"])
        p_tol = float(f_phys["tolerance_outer"])
        p_w = float(f_phys["weight"])

        all_vals = df_tech[feat_name].to_numpy(dtype=float)
        top_vals = top_df[feat_name].to_numpy(dtype=float)
        weak_vals = weak_df[feat_name].to_numpy(dtype=float) if not weak_df.empty else np.array([], dtype=float)

        min_span = 0.02 if f_phys["unit"] in {"-", "x Max", "°/(m/s)"} else 1.0
        ml_min, ml_max, ml_tol = estimate_feature_corridor_and_tolerance(
            all_vals=all_vals,
            top_vals=top_vals,
            weak_vals=weak_vals,
            mode=mode,
            phys_min=p_min,
            phys_max=p_max,
            phys_tol=p_tol,
            min_span=min_span,
        )

        digits = 3 if f_phys["unit"] in {"-", "x Max", "°/(m/s)"} else 2
        b_min = round((1.0 - alpha) * p_min + alpha * ml_min, digits)
        b_max = round((1.0 - alpha) * p_max + alpha * ml_max, digits)
        if b_max <= b_min:
            b_max = round(b_min + (0.01 if digits == 3 else 0.5), digits)
        b_tol = round((1.0 - alpha) * p_tol + alpha * ml_tol, digits)

        updated["features"][feat_name]["target_min"] = b_min
        updated["features"][feat_name]["target_max"] = b_max
        updated["features"][feat_name]["tolerance_outer"] = b_tol

        blended_weights_raw[feat_name] = (1.0 - alpha) * p_w + alpha * ml_weights[feat_name]

    final_weights = normalize_weights_dict(blended_weights_raw)
    for feat_name, w_val in final_weights.items():
        updated["features"][feat_name]["weight"] = w_val

    # Optionales Update von height_overrides ab n_h >= 8 Top-Schüssen je Höhenstufe
    if "height_overrides" in updated:
        for h_level in ("low", "mid", "high"):
            if h_level not in updated["height_overrides"]:
                continue
            top_h = top_df[top_df["height_level"] == h_level]
            n_h = len(top_h)
            if n_h < 8:
                continue
            alpha_h = min(1.0, n_h / 15.0)
            for h_feat in ("theta_pitch_deg", "alpha_n_deg"):
                if h_feat not in updated["height_overrides"][h_level]:
                    continue
                h_phys = phys_profile["height_overrides"][h_level][h_feat]
                vals_h = top_h[h_feat].to_numpy(dtype=float)
                ml_h_min = float(np.percentile(vals_h, 15))
                ml_h_max = float(np.percentile(vals_h, 85))
                if ml_h_max - ml_h_min < 2.0:
                    mid = 0.5 * (ml_h_min + ml_h_max)
                    ml_h_min, ml_h_max = mid - 1.0, mid + 1.0
                new_min = round((1.0 - alpha_h) * float(h_phys["target_min"]) + alpha_h * ml_h_min, 2)
                new_max = round((1.0 - alpha_h) * float(h_phys["target_max"]) + alpha_h * ml_h_max, 2)
                updated["height_overrides"][h_level][h_feat]["target_min"] = new_min
                updated["height_overrides"][h_level][h_feat]["target_max"] = new_max

    return updated


def build_custom_technique_profile(
    tech_name: str,
    df_tech: pd.DataFrame,
) -> dict[str, Any]:
    """Erstellt datengetrieben ein neues Custom-Technik-Profil ab n >= 20 validen Schüssen."""
    y_target = compute_target_variable(df_tech, tech_name)
    top_df = select_top_executions(df_tech, y_target)
    weak_df = df_tech.iloc[np.where(y_target <= 5.0)[0]]

    uniform_fallback = {feat: 1.0 / len(CUSTOM_TECHNIQUE_FEATURES) for feat in CUSTOM_TECHNIQUE_FEATURES}
    ml_weights = estimate_permutation_weights(
        df_tech=df_tech,
        feature_names=CUSTOM_TECHNIQUE_FEATURES,
        y_target=y_target,
        fallback_weights=uniform_fallback,
    )

    features_dict: dict[str, Any] = {}
    for feat_name in CUSTOM_TECHNIQUE_FEATURES:
        meta = CUSTOM_FEATURE_META[feat_name]
        default_tol = float(meta["default_tol"])
        min_span = float(meta["min_span"])
        digits = int(meta["digits"])

        all_vals = df_tech[feat_name].to_numpy(dtype=float)
        top_vals = top_df[feat_name].to_numpy(dtype=float)
        weak_vals = weak_df[feat_name].to_numpy(dtype=float) if not weak_df.empty else np.array([], dtype=float)

        t_min, t_max, tol_outer = estimate_feature_corridor_and_tolerance(
            all_vals=all_vals,
            top_vals=top_vals,
            weak_vals=weak_vals,
            mode="sweet_spot",
            phys_min=float(np.percentile(all_vals, 15)),
            phys_max=float(np.percentile(all_vals, 85)),
            phys_tol=default_tol,
            min_span=min_span,
        )

        t_min_r = round(t_min, digits)
        t_max_r = round(t_max, digits)
        if t_max_r <= t_min_r:
            t_max_r = round(t_min_r + min_span, digits)
        tol_r = round(tol_outer, digits)

        features_dict[feat_name] = {
            "mode": "sweet_spot",
            "target_min": t_min_r,
            "target_max": t_max_r,
            "tolerance_outer": tol_r,
            "weight": ml_weights[feat_name],
            "unit": meta["unit"],
            "label": meta["label"],
        }

    # Dynamische height_overrides für low / mid / high
    pitch_min_base = float(features_dict["theta_pitch_deg"]["target_min"])
    pitch_max_base = float(features_dict["theta_pitch_deg"]["target_max"])
    alpha_top = top_df["alpha_n_deg"].to_numpy(dtype=float)
    alpha_p15 = float(np.percentile(alpha_top, 15))
    alpha_p85 = float(np.percentile(alpha_top, 85))
    if alpha_p85 - alpha_p15 < 4.0:
        alpha_mid = 0.5 * (alpha_p15 + alpha_p85)
        alpha_p15, alpha_p85 = alpha_mid - 2.0, alpha_mid + 2.0

    height_overrides: dict[str, Any] = {}
    offsets = {
        "low": (-10.0, 5.0),
        "mid": (0.0, 0.0),
        "high": (10.0, -6.0),
    }
    for h_level, (p_off, a_off) in offsets.items():
        top_h = top_df[top_df["height_level"] == h_level]
        if len(top_h) >= 8:
            p_min_h = round(float(np.percentile(top_h["theta_pitch_deg"], 15)), 2)
            p_max_h = round(float(np.percentile(top_h["theta_pitch_deg"], 85)), 2)
            a_min_h = round(float(np.percentile(top_h["alpha_n_deg"], 15)), 2)
            a_max_h = round(float(np.percentile(top_h["alpha_n_deg"], 85)), 2)
        else:
            p_min_h = round(pitch_min_base + p_off, 2)
            p_max_h = round(pitch_max_base + p_off, 2)
            a_min_h = round(alpha_p15 + a_off, 2)
            a_max_h = round(alpha_p85 + a_off, 2)

        height_overrides[h_level] = {
            "theta_pitch_deg": {
                "mode": "sweet_spot",
                "target_min": p_min_h,
                "target_max": max(round(p_min_h + 2.0, 2), p_max_h),
                "tolerance_outer": 18.0,
                "weight": features_dict["theta_pitch_deg"]["weight"],
                "unit": "°",
                "label": "Schuh-Pitchwinkel",
            },
            "alpha_n_deg": {
                "mode": "sweet_spot",
                "target_min": a_min_h,
                "target_max": max(round(a_min_h + 2.0, 2), a_max_h),
                "tolerance_outer": 11.0,
                "weight": 0.10,
                "unit": "°",
                "label": "Vertikaler Stoßwinkel",
            },
        }

    return {
        "label": f"{tech_name} (Eigenes Technik-Profil)",
        "is_custom": True,
        "min_validation_shots": MIN_CUSTOM_VALIDATION_SHOTS,
        "blend_alpha": 1.0,
        "features": features_dict,
        "height_overrides": height_overrides,
        "cap_rules": [],
    }


def write_model_params(params: dict[str, Any], output_path: Path) -> None:
    """Schreibt model_params.json deterministisch (indent=2, ensure_ascii=False)."""
    if output_path.exists():
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            comp_new = copy.deepcopy(params)
            comp_old = copy.deepcopy(existing)
            comp_new.pop("trained_at", None)
            comp_old.pop("trained_at", None)
            if comp_new == comp_old and "trained_at" in existing:
                params["trained_at"] = existing["trained_at"]
        except Exception:
            pass

    serialized = json.dumps(params, indent=2, ensure_ascii=False) + "\n"
    output_path.write_text(serialized, encoding="utf-8")


def main() -> int:
    repo_root = Path(__file__).resolve().parent
    data_dir = repo_root / "data"
    output_path = repo_root / "model_params.json"

    params = build_cold_start_params()
    df = load_and_prepare_dataset(data_dir)

    if df.empty:
        write_model_params(params, output_path)
        print(
            "[INFO] Kaltstart-Modus (0 valide Schüsse in data/): "
            "model_params.json mit physics_cold_start generiert."
        )
        return 0

    any_ml_active = False

    # 1. Trainiere / aktualisiere die 5 nativen Zieltechniken
    for base_tech in CANONICAL_TECHNIQUES:
        df_tech = df[df["target_technique"] == base_tech]
        n_valid = int(len(df_tech))
        params["sample_counts_per_technique"][base_tech] = n_valid
        if n_valid >= MIN_SAMPLES_BLEND_START:
            any_ml_active = True
            params["techniques"][base_tech] = update_base_technique(
                tech_name=base_tech,
                phys_profile=params["techniques"][base_tech],
                df_tech=df_tech,
            )

    # 2. Erkenne und trainiere dynamisch neue Custom-Techniken ab n >= 20 validen Schüssen
    discovered_techniques = sorted(set(df["target_technique"].unique()) - set(CANONICAL_TECHNIQUES))
    for custom_tech in discovered_techniques:
        df_custom = df[df["target_technique"] == custom_tech]
        n_custom = int(len(df_custom))
        params["sample_counts_per_technique"][custom_tech] = n_custom

        if n_custom >= MIN_CUSTOM_VALIDATION_SHOTS:
            any_ml_active = True
            params["techniques"][custom_tech] = build_custom_technique_profile(
                tech_name=custom_tech,
                df_tech=df_custom,
            )
            print(
                f"[INFO] Custom-Technik '{custom_tech}' mit n={n_custom} (>= {MIN_CUSTOM_VALIDATION_SHOTS}) "
                "validen Schüssen gelernt und in model_params.json aufgenommen."
            )
        else:
            print(
                f"[INFO] Custom-Technik '{custom_tech}' gefunden (n={n_custom} < {MIN_CUSTOM_VALIDATION_SHOTS}) – "
                "warte auf weitere Validierungsschüsse."
            )

    params["training_mode"] = "hybrid_or_full_ml" if any_ml_active else "physics_cold_start"
    params["trained_at"] = (
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if any_ml_active
        else COLD_START_TIMESTAMP
    )

    write_model_params(params, output_path)
    print(
        f"[INFO] Training abgeschlossen (training_mode='{params['training_mode']}', "
        f"counts={params['sample_counts_per_technique']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
