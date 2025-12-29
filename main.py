from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
import os
import numpy as np
import cv2
from typing import Optional

app = FastAPI(title="Colorimetry MVP API")

# =========================================================
# HEALTH
# =========================================================
@app.get("/health")
def health():
    return {"status": "ok"}

# =========================================================
# HELPERS
# =========================================================
def _pil_to_bgr(img_pil: Image.Image) -> np.ndarray:
    rgb = np.array(img_pil.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))

_face_cascade = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
)

# =========================================================
# IMAGE QUALITY
# =========================================================
def _brightness_score(gray: np.ndarray) -> float:
    return float(np.mean(gray))

def _sharpness_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def _classify_brightness(b: float) -> str:
    if b < 70:
        return "too_dark"
    if b > 190:
        return "too_bright"
    return "ok"

def _classify_sharpness(s: float) -> str:
    if s < 8:
        return "too_blurry"
    return "ok"

# =========================================================
# FACE DETECTION (HARDENED)
# =========================================================
def _detect_face_box(img_bgr: np.ndarray):
    H, W = img_bgr.shape[:2]

    scale = 1.0
    small = img_bgr
    if W > 1200:
        scale = 1200 / float(W)
        small = cv2.resize(
            img_bgr,
            (int(W * scale), int(H * scale)),
            interpolation=cv2.INTER_AREA
        )

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = _face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=8,
        minSize=(90, 90)
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return (int(x / scale), int(y / scale), int(w / scale), int(h / scale))

# =========================================================
# CONTRAST (hair vs skin proxy)
# =========================================================
def _contrast_from_face_crop(face_bgr: np.ndarray):
    h, w = face_bgr.shape[:2]
    if h < 120 or w < 120:
        return 0.0, "unknown"

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

    top_y = int(0.22 * h)
    left_x = int(0.30 * w)
    right_x = int(0.70 * w)

    hair = np.concatenate([
        gray[0:top_y, 0:left_x].flatten(),
        gray[0:top_y, right_x:w].flatten()
    ])

    sx0, sx1 = int(0.25 * w), int(0.75 * w)
    sy0, sy1 = int(0.42 * h), int(0.82 * h)
    skin = gray[sy0:sy1, sx0:sx1].flatten()

    contrast = abs(float(np.median(skin)) - float(np.median(hair)))

    if contrast < 8:
        return contrast, "unknown"
    if contrast < 25:
        return contrast, "low"
    if contrast < 60:
        return contrast, "medium"
    return contrast, "high"

# =========================================================
# UNDERTONE (Lab b*)
# =========================================================
def _skin_lab_stats_from_face(face_bgr: np.ndarray):
    h, w = face_bgr.shape[:2]
    if h < 120 or w < 120:
        return None

    sx0, sx1 = int(0.25 * w), int(0.75 * w)
    sy0, sy1 = int(0.42 * h), int(0.82 * h)
    skin = face_bgr[sy0:sy1, sx0:sx1]

    lab = cv2.cvtColor(skin, cv2.COLOR_BGR2LAB)
    _, a, b = cv2.split(lab)

    return {
        "a": float(np.median(a)) - 128.0,
        "b": float(np.median(b)) - 128.0
    }

def _classify_undertone(stats):
    if not stats:
        return "unknown", 0.0
    score = float(stats["b"])
    if score > 6:
        return "warm", score
    if score < -6:
        return "cool", score
    return "neutral", score

# =========================================================
# RECOMMENDATIONS
# =========================================================
_COLOR_RECO = {
    "warm": {
        "best": ["olive", "camel", "terracotta", "mustard", "warm navy"],
        "neutrals": ["ivory", "beige", "warm gray"],
        "avoid": ["icy blue", "fuchsia", "pure white", "cool gray"],
        "note": "Privilégie les tons chauds et légèrement sourds."
    },
    "cool": {
        "best": ["cobalt", "emerald", "berry", "charcoal", "cool navy"],
        "neutrals": ["crisp white", "cool gray", "black"],
        "avoid": ["orange", "camel", "mustard", "warm brown"],
        "note": "Les tons froids et saturés te mettent le plus en valeur."
    },
    "neutral": {
        "best": ["teal", "soft navy", "rose", "forest green"],
        "neutrals": ["off-white", "mid gray", "taupe"],
        "avoid": ["neon colors", "extreme warm/cool"],
        "note": "Équilibre avant tout, évite les extrêmes."
    }
}

def _recommend_colors(undertone: str, confidence: float):
    if confidence < 0.5 or undertone not in _COLOR_RECO:
        return {
            "best_colors": [],
            "safe_neutrals": ["off-white", "mid gray", "navy"],
            "avoid_colors": [],
            "notes": "Photo perfectible. Reste sur des neutres sûrs."
        }
    d = _COLOR_RECO[undertone]
    return {
        "best_colors": d["best"],
        "safe_neutrals": d["neutrals"],
        "avoid_colors": d["avoid"],
        "notes": d["note"]
    }

# =========================================================
# CONFIDENCE + FINAL MESSAGE
# =========================================================
def _confidence(face_detected, b_flag, s_flag, contrast_level, undertone):
    if not face_detected or undertone == "unknown":
        return 0.0
    c = 0.70
    if b_flag != "ok":
        c -= 0.20
    if s_flag != "ok":
        c -= 0.20
    if contrast_level == "unknown":
        c -= 0.10
    return max(0.0, min(1.0, c))

def _final_message(undertone: str, confidence: float):
    if confidence >= 0.7:
        return {"summary": f"Undertone {undertone}. Analyse fiable.", "confidence_label": "high"}
    if confidence >= 0.5:
        return {"summary": f"Undertone {undertone}. Analyse correcte.", "confidence_label": "medium"}
    return {"summary": "Analyse à confirmer. Utilise une photo mieux éclairée.", "confidence_label": "low"}

# =========================================================
# QUALITY GATE (HARD for face only)
# =========================================================
_PHOTO_CHECKLIST = [
    "Lumière naturelle (face à une fenêtre), pas de lumière jaune.",
    "Pas de filtre / mode beauté.",
    "Fond neutre, éviter les couleurs vives derrière toi.",
    "Visage centré, à hauteur des yeux.",
    "Dégager le visage (cheveux hors du visage, pas de lunettes si possible).",
    "Distance: visage occupe ~20–40% de l’image.",
    "Photo œil (optionnel): gros plan net de l’iris, lumière naturelle, sans flash.",
    "Photo enfant (optionnel): pas bébé, plutôt enfant/ado, visage de face, lumière neutre."
]

def _quality_gate_hard(face_detected: bool, b_flag: str, s_flag: str, face_area_ratio: float):
    if not face_detected:
        return {
            "passed": False,
            "reasons": ["no_face_detected"],
            "hints": ["Aucun visage détecté. Cadre ton visage au centre (évite profil/masque)."],
            "next_action": "retake_required"
        }

    reasons, hints = [], []

    if face_area_ratio < 0.04:
        reasons.append("face_too_small")
        hints.append("Visage trop petit. Rapproche-toi (vise 20–40% de l'image).")
    elif face_area_ratio < 0.06:
        reasons.append("face_small")
        hints.append("Visage un peu petit. Rapproche-toi pour augmenter la fiabilité.")

    if b_flag != "ok":
        reasons.append(f"brightness_{b_flag}")
        hints.append("Éclairage à améliorer: face à une fenêtre, évite contre-jour/lumière jaune.")
    if s_flag != "ok":
        reasons.append(f"sharpness_{s_flag}")
        hints.append("Photo floue: stabilise le téléphone, nettoie l’objectif, évite le zoom.")

    passed = (len(reasons) == 0)
    return {
        "passed": passed,
        "reasons": reasons,
        "hints": hints,
        "next_action": "ok_to_continue" if passed else "retake_required"
    }

def _score_0_100(conf: float, gate_next_action: str, b_flag: str, s_flag: str, face_area_ratio: float, contrast_level: str) -> int:
    score = int(round(conf * 100))
    if b_flag != "ok": score -= 15
    if s_flag != "ok": score -= 20
    if face_area_ratio < 0.06: score -= 20
    if face_area_ratio < 0.04: score -= 35
    if contrast_level == "unknown": score -= 8
    if gate_next_action == "retake_required":
        score = min(score, 45)
    return max(0, min(100, score))

# =========================================================
# CORE ANALYSIS (single image)
# =========================================================
def _analyze_single(img_bgr: np.ndarray, tag: str = "current"):
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    b = _brightness_score(gray)
    s = _sharpness_score(gray)
    b_flag = _classify_brightness(b)
    s_flag = _classify_sharpness(s)

    face_detected = False
    face_box = None
    face_area_ratio = 0.0

    contrast_value, contrast_level = 0.0, "unknown"
    undertone, undertone_score = "unknown", 0.0

    box = _detect_face_box(img_bgr)
    if box:
        x, y, w, h = box
        margin = int(0.08 * max(w, h))
        x0 = _clamp(x - margin, 0, W)
        y0 = _clamp(y - margin, 0, H)
        x1 = _clamp(x + w + margin, 0, W)
        y1 = _clamp(y + h + margin, 0, H)

        face_crop = img_bgr[y0:y1, x0:x1]
        if face_crop.shape[0] >= 120 and face_crop.shape[1] >= 120:
            face_detected = True
            face_box = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
            face_area_ratio = float((x1 - x0) * (y1 - y0)) / float(W * H)

            os.makedirs("outputs", exist_ok=True)
            cv2.imwrite(f"outputs/face_crop_{tag}.jpg", face_crop)

            debug = img_bgr.copy()
            cv2.rectangle(debug, (x0, y0), (x1, y1), (0, 255, 0), 5)
            cv2.imwrite(f"outputs/debug_box_{tag}.jpg", debug)

            contrast_value, contrast_level = _contrast_from_face_crop(face_crop)
            stats = _skin_lab_stats_from_face(face_crop)
            undertone, undertone_score = _classify_undertone(stats)

    gate = _quality_gate_hard(face_detected, b_flag, s_flag, face_area_ratio)
    conf = _confidence(face_detected, b_flag, s_flag, contrast_level, undertone)
    score = _score_0_100(conf, gate["next_action"], b_flag, s_flag, face_area_ratio, contrast_level)

    # If retake required: keep output but mark low confidence
    if gate["next_action"] != "ok_to_continue":
        conf = 0.0
        score = min(score, 45)
        if undertone == "unknown":
            # keep it unknown
            pass

    reco = _recommend_colors(undertone, conf)
    final_msg = _final_message(undertone, conf)

    return {
        "tag": tag,
        "face_detected": face_detected,
        "face_box": face_box,
        "face_area_ratio": round(face_area_ratio, 3),

        "undertone": undertone,
        "undertone_score": round(float(undertone_score), 2),

        "confidence": round(float(conf), 2),
        "score_0_100": int(score),
        "final": final_msg,

        "quality": {
            "brightness": round(b, 2),
            "brightness_flag": b_flag,
            "sharpness": round(s, 2),
            "sharpness_flag": s_flag
        },

        "contrast_value": round(float(contrast_value), 2),
        "contrast_level": contrast_level,

        "recommendations": reco,

        "quality_gate": gate,
        "photo_checklist": _PHOTO_CHECKLIST,

        "debug": {
            "face_crop": f"outputs/face_crop_{tag}.jpg" if face_detected else None,
            "debug_box": f"outputs/debug_box_{tag}.jpg" if face_detected else None
        }
    }

# =========================================================
# API: Quick (1 photo)
# =========================================================
@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    img_pil = Image.open(io.BytesIO(await image.read())).convert("RGB")
    img_bgr = _pil_to_bgr(img_pil)
    core = _analyze_single(img_bgr, tag="current")

    # Keep response flat (legacy)
    return {
        "ok": True,
        "face_detected": core["face_detected"],
        "face_box": core["face_box"],
        "face_area_ratio": core["face_area_ratio"],

        "undertone": core["undertone"],
        "undertone_score": core["undertone_score"],

        "confidence": core["confidence"],
        "score_0_100": core["score_0_100"],
        "final": core["final"],

        "quality": core["quality"],
        "contrast_value": core["contrast_value"],
        "contrast_level": core["contrast_level"],

        "recommendations": core["recommendations"],
        "quality_gate": core["quality_gate"],
        "photo_checklist": core["photo_checklist"],

        "debug": core["debug"]
    }

# =========================================================
# API: Boosted (current required; eye/child optional)
# =========================================================
@app.post("/analyze3")
async def analyze3(
    current: UploadFile = File(...),
    eye: Optional[UploadFile] = File(None),
    child: Optional[UploadFile] = File(None),
):
    cur_pil = Image.open(io.BytesIO(await current.read())).convert("RGB")
    cur = _analyze_single(_pil_to_bgr(cur_pil), tag="current")

    eye_r = None
    child_r = None

    if eye is not None:
        eye_pil = Image.open(io.BytesIO(await eye.read())).convert("RGB")
        eye_r = _analyze_single(_pil_to_bgr(eye_pil), tag="eye")

    if child is not None:
        child_pil = Image.open(io.BytesIO(await child.read())).convert("RGB")
        child_r = _analyze_single(_pil_to_bgr(child_pil), tag="child")

    # Aggregation: current is baseline; eye/child can boost or slightly penalize if conflict.
    undertone = cur["undertone"]
    undertone_score = float(cur["undertone_score"])
    conf = float(cur["confidence"])
    score = int(cur["score_0_100"])

    boosts = []
    penalties = []

    boosters = [r for r in [eye_r, child_r] if r and r["quality_gate"]["next_action"] == "ok_to_continue" and r["undertone"] != "unknown"]

    for b in boosters:
        if undertone != "unknown" and b["undertone"] == undertone:
            conf = min(1.0, conf + 0.10)
            score = min(100, score + 8)
            boosts.append(b["tag"])
        elif undertone != "unknown" and b["undertone"] != undertone:
            conf = max(0.0, conf - 0.08)
            score = max(0, score - 6)
            penalties.append(b["tag"])
        elif undertone == "unknown" and b["undertone"] != "unknown":
            # If current fails to classify but booster can, adopt cautiously
            undertone = b["undertone"]
            undertone_score = float(b["undertone_score"])
            conf = max(conf, float(b["confidence"]) - 0.10)
            score = max(score, int(b["score_0_100"]) - 8)
            boosts.append(b["tag"])

    reco = _recommend_colors(undertone, conf)
    final_msg = _final_message(undertone, conf)

    return {
        "ok": True,
        "primary_source": "current",
        "result": {
            "undertone": undertone,
            "undertone_score": round(undertone_score, 2),
            "confidence": round(conf, 2),
            "score_0_100": int(score),
            "final": final_msg,
            "contrast_value": cur["contrast_value"],
            "contrast_level": cur["contrast_level"],
            "recommendations": reco,
            "quality_gate": cur["quality_gate"],
            "photo_checklist": cur["photo_checklist"],
            "boosts": boosts,
            "penalties": penalties
        },
        "inputs": {
            "current": cur,
            "eye": eye_r,
            "child": child_r
        }
    }