"""EcoSmart: one web application that runs the three agents as a single pipeline.

    Agent 2 (Linear Regression)  forecasts the fill level of every bin.
    Agent 1 (Decision Tree)      selects the bins to collect, using that forecast.
    Agent 3 (CNN)                reads each bin's photo and gives its waste type.
    Agent 1 (K-Means + 2-opt)    groups the selected bins into truck zones and orders each route.

The result of all four steps is one collection plan (see /api/plan).
"""
import ipaddress
import json
import os
import re
import socket
import threading
import webbrowser
from collections import Counter
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import requests
from PIL import Image
from flask import Flask, Response, abort, jsonify, render_template, request, send_file, stream_with_context
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "Dataset"
CACHE_DIR = BASE_DIR / "cache"
UPLOAD_DIR = CACHE_DIR / "uploads"
CACHE_FILE = CACHE_DIR / "waste_types.json"
CNN_PATH = MODEL_DIR / "model_Garbage_Classification.keras"
BUNDLE_PATH = MODEL_DIR / "model_Prediction_du_remplissage_et_Optimisation_des_circuits_de_collecte_des_poubelles.joblib"

# The CNN notebook uses image_dataset_from_directory(), whose class order is alphabetical.
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
FULL_LEVEL = 86.0        # in the dataset, every bin that needs collection is at 86% or more
REVIEW_BELOW = 0.60      # CNN answers below this confidence are flagged for a manual check
DEFAULT_HORIZON = 8
DEFAULT_TRUCKS = 4

# Chat assistant: a local Llama model served by Ollama (https://ollama.com). Both can be changed with
# environment variables, for example:  set OLLAMA_MODEL=llama3.2:3b
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "").strip()
CHAT_MAX_CHARS = 1000
CHAT_CONTEXT_CHARS = 9500

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

cnn_model = None
bundle = None
cnn_error = None
bundle_error = None
data_error = None
twin_data = event_data = gps_data = sensor_data = None
DATA_START = DATA_END = None
PHOTO_PATHS = {}          # bin_id -> {"path", "category", "status"}
photo_link_note = None

_waste_lock = threading.Lock()
_waste_cache = {}         # bin_id -> result for the bin's own dataset photo
_waste_override = {}      # bin_id -> result for a photo uploaded by the user


# --------------------------------------------------------------------------- loading
def load_models():
    """Agents 1 and 2 (joblib) do not need TensorFlow, so they are loaded on their own."""
    global cnn_model, bundle, cnn_error, bundle_error
    hint = " Keep the 'models' and 'Dataset' folders next to app.py."
    try:
        if not BUNDLE_PATH.exists():
            raise FileNotFoundError(f"Model file not found: models/{BUNDLE_PATH.name}.{hint}")
        bundle = joblib.load(BUNDLE_PATH)
        bundle_error = None
    except Exception as exc:
        bundle, bundle_error = None, str(exc)
        print("PREDICTION BUNDLE ERROR:", bundle_error)
    try:
        if not CNN_PATH.exists():
            raise FileNotFoundError(f"Model file not found: models/{CNN_PATH.name}.{hint}")
        from tensorflow import keras
        cnn_model = keras.models.load_model(CNN_PATH, compile=False)
        cnn_error = None
    except Exception as exc:
        cnn_model, cnn_error = None, str(exc)
        print("CNN LOADING ERROR:", cnn_error)


def load_datasets():
    global twin_data, event_data, gps_data, sensor_data, DATA_START, DATA_END, data_error
    try:
        if not DATA_DIR.is_dir():
            raise FileNotFoundError("Dataset folder not found. Keep the 'models' and 'Dataset' folders next to app.py.")
        twin_data = pd.read_csv(DATA_DIR / "digital_twin_time_series_dataset.csv")
        event_data = pd.read_csv(DATA_DIR / "event_dataset_overflow_alerts.csv")
        gps_data = pd.read_csv(DATA_DIR / "gps_routing_emission_dataset.csv")
        twin_data["timestamp"] = pd.to_datetime(twin_data["timestamp"], dayfirst=True)
        event_data["timestamp"] = pd.to_datetime(event_data["timestamp"], dayfirst=True)
        twin_data = twin_data.sort_values(["bin_id", "timestamp"])
        event_data = event_data.sort_values(["bin_id", "timestamp"])
        DATA_START, DATA_END = twin_data["timestamp"].min(), twin_data["timestamp"].max()
        data_error = None
    except Exception as exc:
        data_error = str(exc)
        print("DATA LOADING ERROR:", data_error)
        return
    try:
        sensor_data = pd.read_csv(DATA_DIR / "sensor_dataset.csv")
        _link_photos()
    except Exception as exc:
        globals()["photo_link_note"] = f"Bin photos are not linked: {exc}"
        print(photo_link_note)


def _link_photos():
    """Row i of sensor_dataset.csv describes the i-th bin and names its photo.

    This is checked, not assumed: the 08:00 fill level and weight of every row must equal the
    first reading of the matching bin in the digital-twin file. If any row differs, no photo is linked.
    """
    global PHOTO_PATHS, photo_link_note
    PHOTO_PATHS = {}
    first = twin_data.drop_duplicates("bin_id", keep="first").sort_values("bin_id").reset_index(drop=True)
    s = sensor_data.reset_index(drop=True)
    if len(s) != len(first):
        photo_link_note = "sensor_dataset.csv and the bin list have different sizes; photos are not linked."
        return
    same = np.isclose(s["fill_level"], first["fill_level"]) & np.isclose(s["weight"], first["weight"])
    if not bool(same.all()):
        photo_link_note = "sensor_dataset.csv rows do not match the bins; photos are not linked."
        return
    missing = 0
    for bin_id, row in zip(first["bin_id"], s.itertuples()):
        path = DATA_DIR / str(row.status) / str(row.category) / str(row.image_name)
        if path.exists():
            PHOTO_PATHS[bin_id] = {"path": path, "category": str(row.category), "status": str(row.status)}
        else:
            missing += 1
    photo_link_note = None if not missing else f"{missing} bin photo(s) are missing from Dataset/."


load_models()
load_datasets()


# --------------------------------------------------------------------------- helpers
def _models_ready():
    return bundle is not None and twin_data is not None and event_data is not None and gps_data is not None


def _not_ready():
    reason = bundle_error or data_error or "Prediction models or project datasets are not loaded."
    return jsonify({"error": reason}), 503


def _valid_bin(bin_id):
    bin_id = str(bin_id).upper()
    if bundle is None or bin_id not in bundle["agent2_models"]:
        abort(404)
    return bin_id


def _read_horizon(raw):
    horizon = float(raw if raw not in (None, "") else DEFAULT_HORIZON)
    if not np.isfinite(horizon) or horizon < 0 or horizon > 1440:
        raise ValueError("Prediction horizon must be between 0 and 1440 minutes.")
    return round(horizon, 3)


def _read_trucks(raw):
    trucks = int(raw if raw not in (None, "") else DEFAULT_TRUCKS)
    if trucks < 1 or trucks > 8:
        raise ValueError("Number of trucks must be between 1 and 8.")
    return trucks


@app.errorhandler(404)
def _not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found."}), 404
    return error


@app.errorhandler(413)
def _too_large(error):
    return jsonify({"error": "Image is larger than 8 MB."}), 413


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/health")
def health():
    problems = [e for e in (bundle_error, cnn_error, data_error, photo_link_note) if e]
    return jsonify({
        "status": "ok" if cnn_model is not None and _models_ready() and not photo_link_note else "degraded",
        "cnn_loaded": cnn_model is not None,
        "bin_models_loaded": bundle is not None,
        "bin_count": len(bundle.get("agent2_models", {})) if bundle else 0,
        "dataset_loaded": twin_data is not None and event_data is not None,
        "photos_linked": len(PHOTO_PATHS),
        "waste_types_ready": len(_waste_cache) + len(_waste_override),
        "dataset_start": DATA_START.isoformat() if DATA_START is not None else None,
        "dataset_end": DATA_END.isoformat() if DATA_END is not None else None,
        "error": " | ".join(problems) if problems else None,
    })


@app.get("/api/bins")
def list_bins():
    if bundle is None:
        return _not_ready()
    return jsonify({"bins": sorted(bundle["agent2_models"].keys())})


# --------------------------------------------------------------------------- Agent 2
def _latest_bin_record(bin_id):
    rows = twin_data[twin_data["bin_id"] == bin_id]
    if rows.empty:
        raise KeyError(f"No dataset readings found for {bin_id}.")
    latest = rows.iloc[-1]
    events = event_data[(event_data["bin_id"] == bin_id) & (event_data["timestamp"] == latest["timestamp"])]
    if events.empty:
        events = event_data[event_data["bin_id"] == bin_id].tail(1)
    event = events.iloc[-1] if not events.empty else None
    slope = float(np.asarray(bundle["agent2_models"][bin_id].coef_).reshape(-1)[0])
    fill_now = float(latest["fill_level"])
    return {
        "bin_id": bin_id,
        "timestamp": latest["timestamp"],
        "fill_now": fill_now,
        "slope_per_min": slope,
        "weight": float(latest["weight"]),
        "hazard_detected": int(event["hazard_detected"]) if event is not None else 0,
        "collection_required": int(event["collection_required"]) if event is not None else 0,
        # the time to full is only estimated for bins that are really filling (as in the notebook)
        "minutes_to_full": round((100.0 - fill_now) / slope, 1) if slope > 0.05 else None,
    }


@lru_cache(maxsize=1)
def _all_records():
    return {b: _latest_bin_record(b) for b in sorted(bundle["agent2_models"].keys())}


@lru_cache(maxsize=1)
def _base_frame():
    d = pd.DataFrame(list(_all_records().values()))
    d["minutes_to_full"] = pd.to_numeric(d["minutes_to_full"], errors="coerce")
    return d.set_index("bin_id", drop=False)


def _forecast(frame, horizon):
    """Agent 2 forecast, anchored on the latest reading: fill_now + slope * horizon, capped at 100."""
    return (frame["fill_now"] + frame["slope_per_min"] * float(horizon)).clip(0.0, 100.0)


# --------------------------------------------------------------------------- Agent 1 (selection)
@lru_cache(maxsize=64)
def _controller_tree(horizon):
    """Trained for the chosen horizon, like run_system() in the notebook.

    Target: forecast fill >= 86% OR the dataset's collection_required flag. (The tree saved in the
    bundle was trained at 8 minutes and only splits on fill_now, so it would ignore the horizon.)
    """
    d = _base_frame().copy()
    d["predicted_fill"] = _forecast(d, horizon)
    y = ((d["predicted_fill"] >= FULL_LEVEL) | (d["collection_required"] == 1)).astype(int)
    return DecisionTreeClassifier(max_depth=3, random_state=42).fit(d[bundle["controller_features"]], y)


@lru_cache(maxsize=64)
def _decide_all(horizon):
    """Agent 2 forecast and Agent 1 decisions for every bin."""
    d = _base_frame().copy()
    d["predicted_fill"] = _forecast(d, horizon)
    d["controller_decision"] = _controller_tree(horizon).predict(d[bundle["controller_features"]]).astype(int)
    now = d.assign(minutes_to_full=d["minutes_to_full"].fillna(0.0))
    d["agent1_decision"] = bundle["agent1_classifier"].predict(now[bundle["agent1_features"]]).astype(int)
    return d


# --------------------------------------------------------------------------- Agent 1 (routing)
def _haversine(a, b):
    lat1, lon1, lat2, lon2 = np.radians([a[0], a[1], b[0], b[1]])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(h))


def _distance_matrix(points):
    return np.asarray([[_haversine(p, q) for q in points] for p in points], dtype=float)


def _route_length(route, distances):
    return float(sum(distances[route[i], route[i + 1]] for i in range(len(route) - 1)))


def _nearest_neighbor(distances):
    if len(distances) <= 1:
        return list(range(len(distances)))
    remaining = list(range(1, len(distances)))
    route = [0]
    while remaining:
        nxt = min(remaining, key=lambda j: distances[route[-1], j])
        route.append(nxt)
        remaining.remove(nxt)
    return route


def _two_opt(route, distances):
    """2-opt: reverse a section of the route whenever that makes the route shorter.

    Same rule as the notebook; the change in length is computed directly (4 distances) instead of
    re-measuring the whole route, so large zones stay fast.
    """
    best = list(route)
    n = len(best)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b, c = best[i - 1], best[i], best[j]
                delta = distances[a, c] - distances[a, b]
                if j + 1 < n:
                    d = best[j + 1]
                    delta += distances[b, d] - distances[c, d]
                if delta < -1e-9:
                    best[i:j + 1] = best[i:j + 1][::-1]
                    improved = True
    return best


@lru_cache(maxsize=1)
def _coordinates():
    """One fixed simulated position per bin (the dataset only has truck GPS points).

    Uniform in a square of about 2.6 km around the mean truck GPS point, seed 42, bins in sorted order.
    """
    ids = sorted(bundle["agent2_models"].keys())
    rng = np.random.default_rng(42)
    center_lat, center_lon = float(gps_data["latitude"].mean()), float(gps_data["longitude"].mean())
    return pd.DataFrame({
        "lat": center_lat + rng.uniform(-0.012, 0.012, len(ids)),
        "lon": center_lon + rng.uniform(-0.012, 0.012, len(ids)),
    }, index=pd.Index(ids, name="bin_id"))


@lru_cache(maxsize=64)
def _route_plan(horizon, trucks):
    d = _decide_all(horizon)
    sel = d[d["controller_decision"] == 1].join(_coordinates())
    plan = {"horizon": horizon, "bins_total": int(len(d)), "selected_count": int(len(sel)),
            "forecast_extra": int((sel["fill_now"] < FULL_LEVEL).sum()),
            "trucks": [], "nearest_total_km": 0.0, "optimized_total_km": 0.0}
    if sel.empty:
        return plan
    k = min(int(trucks), len(sel))
    sel = sel.copy()
    sel["zone"] = 0 if k == 1 else KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(sel[["lat", "lon"]].values)
    nearest_total = optimized_total = 0.0
    for zone_id in sorted(sel["zone"].unique()):
        zone = sel[sel["zone"] == zone_id].reset_index(drop=True)
        distances = _distance_matrix(zone[["lat", "lon"]].values)
        nn_route = _nearest_neighbor(distances)
        best_route = _two_opt(nn_route, distances)
        nearest_km, optimized_km = _route_length(nn_route, distances), _route_length(best_route, distances)
        nearest_total += nearest_km
        optimized_total += optimized_km
        plan["trucks"].append({
            "truck": int(zone_id) + 1,
            "bin_count": int(len(zone)),
            "nearest_km": round(nearest_km, 2),
            "optimized_km": round(optimized_km, 2),
            "stops": [{
                "order": n + 1,
                "bin_id": r["bin_id"],
                "fill_now": round(float(r["fill_now"]), 2),
                "predicted_fill": round(float(r["predicted_fill"]), 2),
                "slope_per_min": round(float(r["slope_per_min"]), 3),
                "weight": round(float(r["weight"]), 2),
                "hazard_detected": int(r["hazard_detected"]),
                "early": bool(r["fill_now"] < FULL_LEVEL),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
            } for n, (_, r) in enumerate(zone.iloc[best_route].iterrows())],
        })
    plan["nearest_total_km"], plan["optimized_total_km"] = round(nearest_total, 2), round(optimized_total, 2)
    return plan


# --------------------------------------------------------------------------- Agent 3
def _prepare(image):
    """RGB, 224x224, pixel values 0-255: the saved model rescales them itself."""
    return np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)


def _predict(arrays):
    scores = []
    for i in range(0, len(arrays), 32):
        scores.extend(np.asarray(cnn_model.predict(np.stack(arrays[i:i + 32]), verbose=0), dtype=float))
    for p in scores:
        if len(p) != len(CLASS_NAMES):
            raise RuntimeError(f"CNN returned {len(p)} scores; expected {len(CLASS_NAMES)}.")
    return scores


def _result(probabilities, source):
    i = int(np.argmax(probabilities))
    return {"class_name": CLASS_NAMES[i], "confidence": round(float(probabilities[i]), 4), "source": source}


def _model_signature():
    try:
        st = CNN_PATH.stat()
        return f"{st.st_size}-{int(st.st_mtime)}"
    except OSError:
        return "unknown"


def _load_waste_cache():
    try:
        saved = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if saved.get("model_signature") == _model_signature():
            _waste_cache.update(saved.get("bins", {}))
            _waste_override.update(saved.get("overrides", {}))
    except (OSError, ValueError):
        pass


def _save_waste_cache():
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        CACHE_FILE.write_text(json.dumps({"model_signature": _model_signature(), "bins": _waste_cache,
                                          "overrides": _waste_override}), encoding="utf-8")
    except OSError as exc:
        print("Could not save the waste-type cache:", exc)


if cnn_model is not None:
    _load_waste_cache()


def _classify_bins(bin_ids):
    """Agent 3 reads the photo of every listed bin that has not been read yet (results are kept)."""
    if cnn_model is None:
        return
    with _waste_lock:
        todo = [b for b in bin_ids if b not in _waste_override and b not in _waste_cache and b in PHOTO_PATHS]
        if not todo:
            return
        arrays, ready = [], []
        for b in todo:
            try:
                with Image.open(PHOTO_PATHS[b]["path"]) as img:
                    arrays.append(_prepare(img))
                ready.append(b)
            except Exception as exc:
                print(f"Could not read the photo of {b}: {exc}")
        if arrays:
            for b, p in zip(ready, _predict(arrays)):
                _waste_cache[b] = _result(p, "bin photo")
            _save_waste_cache()


def _waste_payload(bin_id):
    found = _waste_override.get(bin_id) or _waste_cache.get(bin_id)
    info = PHOTO_PATHS.get(bin_id)
    return {
        "waste_type": found["class_name"] if found else None,
        "confidence": found["confidence"] if found else None,
        "waste_source": found["source"] if found else None,
        "dataset_category": info["category"] if info else None,
        "needs_review": bool(found and found["confidence"] < REVIEW_BELOW),
        "has_photo": bool(info) or bin_id in _waste_override,
    }


def _set_override(bin_id, image, probabilities):
    with _waste_lock:
        _waste_override[bin_id] = _result(probabilities, "uploaded photo")
        try:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            thumb = image.convert("RGB")
            thumb.thumbnail((480, 480))
            thumb.save(UPLOAD_DIR / f"{bin_id}.jpg", "JPEG", quality=85)
        except OSError as exc:
            print("Could not save the uploaded photo:", exc)
        _save_waste_cache()


def _image_bytes_from_url(image_url):
    parsed = urlparse(image_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Please enter a valid public http:// or https:// image URL.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing login credentials are not accepted.")
    try:
        for item in socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)):
            if not ipaddress.ip_address(item[4][0]).is_global:
                raise ValueError("This URL does not point to a public image server.")
    except socket.gaierror:
        raise ValueError("The image URL host could not be found.")
    response = requests.get(image_url, stream=True, timeout=10, allow_redirects=False,
                            headers={"User-Agent": "EcoSmart-Waste-Classifier/1.0"})
    if 300 <= response.status_code < 400:
        raise ValueError("Redirected image URLs are not accepted. Use the direct image URL.")
    response.raise_for_status()
    if not response.headers.get("Content-Type", "").lower().startswith("image/"):
        raise ValueError("The URL does not point directly to an image.")
    content = bytearray()
    for chunk in response.iter_content(chunk_size=64 * 1024):
        content.extend(chunk)
        if len(content) > 8 * 1024 * 1024:
            raise ValueError("Image is larger than 8 MB.")
    if not content:
        raise ValueError("The image URL returned an empty file.")
    return BytesIO(content)


@app.post("/api/classify")
def classify_waste():
    """Classify any photo. With a bin_id, the result is also assigned to that bin and used by the plan."""
    if cnn_model is None:
        return jsonify({"error": "The CNN is not loaded. " + (cnn_error or "Check the server terminal.")}), 503
    try:
        bin_id = (request.form.get("bin_id") or "").strip()
        if bin_id:
            bin_id = _valid_bin(bin_id)
        if request.files.get("image") and request.files["image"].filename:
            source = request.files["image"].stream
        else:
            image_url = (request.form.get("image_url") or "").strip()
            if not image_url:
                return jsonify({"error": "Choose an image or paste an image URL."}), 400
            source = _image_bytes_from_url(image_url)
        image = Image.open(source)
        with _waste_lock:
            probabilities = _predict([_prepare(image)])[0]
        top = int(np.argmax(probabilities))
        if bin_id:
            _set_override(bin_id, image, probabilities)
        return jsonify({
            "class_name": CLASS_NAMES[top], "class_index": top, "confidence": float(probabilities[top]),
            "assigned_to": bin_id or None,
            "probabilities": [{"class_name": CLASS_NAMES[i], "probability": float(p)} for i, p in enumerate(probabilities)],
        })
    except requests.RequestException as exc:
        return jsonify({"error": f"Could not download the image URL: {exc}"}), 400
    except Exception as exc:
        if getattr(exc, "code", None) in (404, 413):
            raise
        return jsonify({"error": f"Could not process image: {exc}"}), 400


@app.delete("/api/bin/<bin_id>/photo")
def remove_bin_photo(bin_id):
    """Go back to the bin's own dataset photo."""
    bin_id = _valid_bin(bin_id)
    with _waste_lock:
        _waste_override.pop(bin_id, None)
        try:
            (UPLOAD_DIR / f"{bin_id}.jpg").unlink(missing_ok=True)
        except OSError:
            pass
        _save_waste_cache()
    return jsonify({"bin_id": bin_id, **_waste_payload(bin_id)})


@app.get("/api/photo/<bin_id>")
def bin_photo(bin_id):
    bin_id = _valid_bin(bin_id)
    uploaded = UPLOAD_DIR / f"{bin_id}.jpg"
    if bin_id in _waste_override and uploaded.exists():
        return send_file(uploaded, mimetype="image/jpeg")
    info = PHOTO_PATHS.get(bin_id)
    if not info:
        abort(404)
    return send_file(info["path"])


# --------------------------------------------------------------------------- the pipeline
def _reason(fill_now, predicted_fill, controller_decision):
    if controller_decision != 1:
        return "Not needed at this horizon: the bin is not forecast to be full."
    if fill_now >= FULL_LEVEL:
        return "Already full: collect it."
    if predicted_fill >= FULL_LEVEL:
        return "Not full yet, but Agent 2 forecasts it will be full when the truck arrives."
    return "Selected by the controller tree."


@app.get("/api/plan")
def collection_plan():
    """All three agents in one call: forecast, selection, waste types, routes."""
    if not _models_ready():
        return _not_ready()
    try:
        horizon = _read_horizon(request.args.get("horizon"))
        trucks = _read_trucks(request.args.get("trucks"))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    try:
        plan = _route_plan(horizon, trucks)
        stop_ids = [s["bin_id"] for t in plan["trucks"] for s in t["stops"]]
        waste_error = None
        if cnn_model is None:
            waste_error = "The CNN is not loaded, so waste types are unavailable. " + (cnn_error or "")
        else:
            try:
                _classify_bins(stop_ids)
            except Exception as exc:
                waste_error = f"Agent 3 could not read the photos: {exc}"
        out_trucks, mix_total, review_total = [], Counter(), 0
        for t in plan["trucks"]:
            stops, load, review = [], Counter(), 0
            for s in t["stops"]:
                w = _waste_payload(s["bin_id"])
                stops.append({**s, **w})
                load[w["waste_type"] or "not classified"] += 1
                review += int(w["needs_review"])
            mix_total.update(load)
            review_total += review
            out_trucks.append({**t, "stops": stops, "waste_load": dict(load.most_common()), "review_count": review})
        saving = plan["nearest_total_km"] - plan["optimized_total_km"]
        return jsonify({
            "horizon_minutes": horizon,
            "trucks_requested": trucks,
            "bins_total": plan["bins_total"],
            "selected_count": plan["selected_count"],
            "forecast_extra": plan["forecast_extra"],
            "nearest_total_km": plan["nearest_total_km"],
            "optimized_total_km": plan["optimized_total_km"],
            "saved_km": round(saving, 2),
            "saved_percent": round(100.0 * saving / plan["nearest_total_km"], 1) if plan["nearest_total_km"] else 0.0,
            "waste_mix": dict(mix_total.most_common()),
            "review_count": review_total,
            "waste_error": waste_error,
            "trucks": out_trucks,
            "dataset_end": DATA_END.strftime("%Y-%m-%d %H:%M"),
            "routing_note": "Bin positions are simulated (the dataset has truck GPS points, not bin locations) "
                            "and distances are straight lines, so they are illustrations, not road distances.",
            "waste_note": "Waste types come from the CNN reading each bin's photo. The CNN was trained on photos "
                          "of single items, while bin photos show whole containers, so check the answers marked for review.",
        })
    except Exception as exc:
        return jsonify({"error": f"Plan failed: {exc}"}), 500


def _bin_payload(bin_id, horizon, trucks):
    d = _decide_all(horizon).loc[bin_id]
    if cnn_model is not None:
        try:
            _classify_bins([bin_id])
        except Exception as exc:
            print("Agent 3 failed on", bin_id, exc)
    record = _all_records()[bin_id]
    route = None
    for t in _route_plan(horizon, trucks)["trucks"]:
        for s in t["stops"]:
            if s["bin_id"] == bin_id:
                route = {"truck": t["truck"], "stop": s["order"], "of": t["bin_count"]}
    return {
        "bin_id": bin_id,
        "timestamp": record["timestamp"].strftime("%Y-%m-%d %H:%M"),
        "horizon_minutes": horizon,
        "fill_now": round(float(d["fill_now"]), 2),
        "slope_per_min": round(float(d["slope_per_min"]), 3),
        "minutes_to_full": record["minutes_to_full"],
        "weight": round(float(d["weight"]), 2),
        "hazard_detected": int(d["hazard_detected"]),
        "collection_required": int(d["collection_required"]),
        "predicted_fill": round(float(d["predicted_fill"]), 2),
        "agent1_decision": int(d["agent1_decision"]),
        "controller_decision": int(d["controller_decision"]),
        "agent1_label": "Collect" if d["agent1_decision"] == 1 else "Do not collect",
        "controller_label": "Collect" if d["controller_decision"] == 1 else "Do not collect",
        "reason": _reason(float(d["fill_now"]), float(d["predicted_fill"]), int(d["controller_decision"])),
        "route": route,
        "photo_url": f"/api/photo/{bin_id}" if (bin_id in PHOTO_PATHS or bin_id in _waste_override) else None,
        **_waste_payload(bin_id),
    }


@app.get("/api/bin/<bin_id>")
def bin_detail(bin_id):
    if not _models_ready():
        return _not_ready()
    bin_id = _valid_bin(bin_id)
    try:
        return jsonify(_bin_payload(bin_id, _read_horizon(request.args.get("horizon")), _read_trucks(request.args.get("trucks"))))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


# --------------------------------------------------------------------------- chat assistant (Llama via Ollama)
PROJECT_FACTS = """ABOUT THE PROJECT
EcoSmart is a university data-mining project (Project 16: intelligent management of urban waste collection). Three agents work in one pipeline:
- Agent 2 (Linear Regression, one model per bin): gives each bin's filling speed in % per minute and forecasts its fill level = current fill + speed x horizon, capped at 100. In the project notebook its test error (MAE) on the next reading is 0.906 percentage points.
- Agent 1 (Decision Tree): selects the bins to collect. The controller tree is trained for the chosen horizon on: forecast fill >= 86% OR the dataset's collection_required flag. Then K-Means groups the selected bins into truck zones, and each truck route is ordered with nearest-neighbor followed by 2-opt (reverse a section of the route when it makes it shorter).
- Agent 3 (CNN, MobileNetV2): reads each bin's photo and gives a waste type (cardboard, glass, metal, paper, plastic, trash) with a confidence. Answers below 60% confidence are flagged "check by hand".
The prediction horizon is how many minutes ahead Agent 2 forecasts. At 0 to 5 minutes only bins that are full now are collected; at 8 minutes a few bins that will be full when the truck arrives are added; from 10 minutes every bin qualifies, because the simulated bins all fill at the same speed.
Data: 304 bins with 4 readings each (08:00 to 08:30 on 1 January 2026). Each bin has its own photo and a dataset category (clinical, dry_recyclable, general_rubbish, organic).
LIMITS: bin positions are simulated (the dataset has truck GPS points, not bin positions) and distances are straight lines, so distances are illustrations. The trees look very accurate because the simulated data has two clear groups (full bins and filling bins). The CNN was trained on photos of single items but reads photos of whole containers, so its answers can be wrong; the dataset category is shown beside it for comparison. The waste type is displayed but does not change which bins are collected or the route order."""

SYSTEM_RULES = """You are the assistant of the EcoSmart waste-management application. Answer the user's question using only the CONTEXT below.
Rules:
- Use only numbers, bin ids and facts that appear in the CONTEXT. Never invent or estimate figures.
- If the CONTEXT does not contain the answer, say so briefly and name the page of the app that could show it (Collection plan, Bin inspector or Waste classifier).
- Be concise: at most 6 short sentences, or a short list. Reply in the language of the question.
- When the limits in the CONTEXT matter to the question, mention them honestly."""

_BIN_RE = re.compile(r"\bbin[\s_-]?(\d{1,3})\b", re.I)
_TRUCK_RE = re.compile(r"\b(?:truck|camion)s?[\s#]*(\d)\b", re.I)
_HAZARD_RE = re.compile(r"\b(hazard\w*|danger\w*|risque\w*|toxic\w*|clinical)\b", re.I)
_REVIEW_RE = re.compile(r"\b(check\w*|review\w*|confiden\w*|doubt\w*|uncertain\w*|low|v[ée]rif\w*|confiance|doute\w*)\b", re.I)


def _plan_stop_lines(plan, only=None, limit=60, flag=None):
    lines = []
    for t in plan["trucks"]:
        if only is not None and t["truck"] not in only:
            continue
        for s in t["stops"]:
            w = _waste_payload(s["bin_id"])
            if flag == "hazard" and not s["hazard_detected"]:
                continue
            if flag == "review" and not w["needs_review"]:
                continue
            waste = f"{w['waste_type']} {int(round(w['confidence'] * 100))}%" if w["waste_type"] else "not classified"
            lines.append(f"T{t['truck']}#{s['order']} {s['bin_id']} fill {s['fill_now']}->{s['predicted_fill']}%"
                         f"{' EARLY' if s['early'] else ''} waste {waste} category {w['dataset_category']}"
                         f"{' HAZARD' if s['hazard_detected'] else ''}")
    more = len(lines) - limit
    return lines[:limit] + ([f"... {more} more"] if more > 0 else [])


def _bin_facts(bin_id, horizon, trucks):
    d = _decide_all(horizon).loc[bin_id]
    w = _waste_payload(bin_id)
    place = "not in the plan at this horizon"
    for t in _route_plan(horizon, trucks)["trucks"]:
        for s in t["stops"]:
            if s["bin_id"] == bin_id:
                place = f"truck {t['truck']}, stop {s['order']} of {t['bin_count']}"
    waste = (f"{w['waste_type']} ({int(round(w['confidence'] * 100))}% confidence, {w['waste_source']})"
             if w["waste_type"] else "not classified yet")
    return (f"{bin_id}: fill now {float(d['fill_now']):.1f}%, forecast {float(d['predicted_fill']):.1f}% at +{horizon:g} min, "
            f"fill rate {float(d['slope_per_min']):.2f}%/min, weight {float(d['weight']):.1f} kg, "
            f"hazard {'yes' if d['hazard_detected'] else 'no'}, dataset collection flag {int(d['collection_required'])}, "
            f"controller tree: {'collect' if d['controller_decision'] == 1 else 'do not collect'} "
            f"({_reason(float(d['fill_now']), float(d['predicted_fill']), int(d['controller_decision']))}), "
            f"tree on current state only: {'collect' if d['agent1_decision'] == 1 else 'do not collect'}, "
            f"waste type {waste}, dataset category {w['dataset_category']}, route: {place}")


def _chat_context(message, horizon, trucks, history=()):
    """The live facts the model may use: summary of the plan, plus details on what the question mentions."""
    if not _models_ready():
        return PROJECT_FACTS + "\n\nLIVE DATA: the prediction models or datasets are not loaded, so no live data is available."
    plan = _route_plan(horizon, trucks)
    stops = [s for t in plan["trucks"] for s in t["stops"]]
    classified = sum(1 for s in stops if _waste_payload(s["bin_id"])["waste_type"])
    mix = Counter(_waste_payload(s["bin_id"])["waste_type"] for s in stops if _waste_payload(s["bin_id"])["waste_type"])
    saving = plan["nearest_total_km"] - plan["optimized_total_km"]
    out = [PROJECT_FACTS, "",
           f"LIVE DATA (latest dataset reading {DATA_END:%Y-%m-%d %H:%M}; the user's settings: horizon {horizon:g} min, {trucks} truck(s))",
           f"Bins collected for each horizon (controller tree): " +
           ", ".join(f"{h} min: {int(_decide_all(float(h))['controller_decision'].sum())}" for h in (0, 5, 8, 10, 20)) + ".",
           f"Plan at this horizon: {plan['selected_count']} of {plan['bins_total']} bins collected, of which "
           f"{plan['forecast_extra']} are not full yet (collected early because of the Agent 2 forecast). "
           f"Total distance {plan['optimized_total_km']} km after 2-opt, against {plan['nearest_total_km']} km with nearest-neighbor only "
           f"(saved {saving:.2f} km, {100 * saving / plan['nearest_total_km']:.1f}%)." if plan["nearest_total_km"] else
           f"Plan at this horizon: {plan['selected_count']} of {plan['bins_total']} bins collected."]
    if classified:
        out.append(f"Waste types read by Agent 3 for {classified} of {len(stops)} stops: " +
                   ", ".join(f"{k} {v}" for k, v in mix.most_common()) + ".")
    else:
        out.append("Waste types are not available yet: Agent 3 has not read the photos (build a plan on the Collection plan page first).")
    for t in plan["trucks"]:
        load = Counter(_waste_payload(s["bin_id"])["waste_type"] or "not classified" for s in t["stops"])
        review = sum(1 for s in t["stops"] if _waste_payload(s["bin_id"])["needs_review"])
        hazard = sum(1 for s in t["stops"] if s["hazard_detected"])
        out.append(f"Truck {t['truck']}: {t['bin_count']} bins, {t['optimized_km']} km (nearest-neighbor {t['nearest_km']} km), "
                   f"load {', '.join(f'{k} {v}' for k, v in load.most_common())}, {hazard} hazard bins, {review} to check by hand.")
    early = [s for s in stops if s["early"]]
    if early:
        out.append("Collected early (not full yet, forecast to be full): " +
                   "; ".join(f"{s['bin_id']} {s['fill_now']}->{s['predicted_fill']}%" for s in early[:25]) + ".")

    extra = []
    # a follow-up such as "and which truck carries it?" keeps the bins and trucks named in the recent questions
    recent = " ".join(h["content"] for h in history if h["role"] == "user")
    ids = []
    for n in _BIN_RE.findall(message) + _BIN_RE.findall(recent):
        b = f"BIN_{int(n):03d}"
        if b not in ids and bundle is not None and b in bundle["agent2_models"]:
            ids.append(b)
    for b in ids[:8]:
        extra.append(_bin_facts(b, horizon, trucks))
    wanted = sorted({int(n) for n in (_TRUCK_RE.findall(message) or _TRUCK_RE.findall(recent))})
    if wanted:
        extra.append("Stops of the truck(s) asked about (format: truck#stop bin fill now->forecast):")
        extra += _plan_stop_lines(plan, only=set(wanted[:2]), limit=60)
    if _HAZARD_RE.search(message):
        extra.append("Stops with a hazard detected:")
        extra += _plan_stop_lines(plan, limit=40, flag="hazard")
    if _REVIEW_RE.search(message):
        extra.append("Stops where the CNN confidence is below 60% (check by hand):")
        extra += _plan_stop_lines(plan, limit=40, flag="review")
    text = "\n".join(out + ([""] + extra if extra else []))
    if len(text) > CHAT_CONTEXT_CHARS:
        text = text[:CHAT_CONTEXT_CHARS] + "\n... (details cut to fit)"
    return text


def _ollama_models():
    response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
    response.raise_for_status()
    names = [m.get("name") for m in response.json().get("models", []) if m.get("name")]
    return [n for n in names if "embed" not in n.lower()]


def _pick_model(models):
    if OLLAMA_MODEL and (not models or OLLAMA_MODEL in models):
        return OLLAMA_MODEL
    llamas = [m for m in models if m.lower().startswith("llama")]
    return (llamas or models or [None])[0]


@app.get("/api/chat/status")
def chat_status():
    try:
        models = _ollama_models()
    except Exception as exc:
        reason = "Ollama is not running." if isinstance(exc, requests.ConnectionError) else f"Ollama did not answer: {exc}"
        return jsonify({"online": False, "models": [], "default": None, "url": OLLAMA_URL, "error": reason})
    return jsonify({"online": True, "models": models, "default": _pick_model(models), "url": OLLAMA_URL,
                    "error": None if models else "Ollama is running but no model is installed."})


def _ndjson(obj):
    return json.dumps(obj, ensure_ascii=False) + "\n"


@app.post("/api/chat")
def chat():
    """Ask the local Llama model a question; the answer streams back as JSON lines."""
    body = request.get_json(silent=True) or {}
    message = str(body.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Write a question first."}), 400
    if len(message) > CHAT_MAX_CHARS:
        return jsonify({"error": f"Please keep the question under {CHAT_MAX_CHARS} characters."}), 400
    try:
        horizon = _read_horizon(body.get("horizon"))
        trucks = _read_trucks(body.get("trucks"))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    history = []
    for item in (body.get("history") or [])[-6:]:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant") and str(item.get("content") or "").strip():
            history.append({"role": item["role"], "content": str(item["content"])[:800]})
    model = str(body.get("model") or "").strip()
    if not model:
        try:
            model = _pick_model(_ollama_models())
        except Exception:
            model = None
    if not model:
        return jsonify({"error": "No Llama model is available. Start Ollama and install a model (see the Assistant page)."}), 503
    try:
        context = _chat_context(message, horizon, trucks, history)
    except Exception as exc:
        return jsonify({"error": f"Could not prepare the live data: {exc}"}), 500
    payload = {
        "model": model,
        "stream": True,
        "messages": [{"role": "system", "content": SYSTEM_RULES + "\n\nCONTEXT\n" + context}] + history + [{"role": "user", "content": message}],
        "options": {"temperature": 0.2, "num_ctx": 6144},
    }

    def generate():
        try:
            with requests.post(f"{OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=(3, 300)) as r:
                if r.status_code != 200:
                    detail = ""
                    try:
                        detail = r.json().get("error", "")
                    except ValueError:
                        pass
                    hint = f" Install it with: ollama pull {model}" if "not found" in detail.lower() else ""
                    yield _ndjson({"error": f"Ollama error {r.status_code}: {detail or 'request failed'}.{hint}"})
                    return
                for raw in r.iter_lines():
                    if not raw:
                        continue
                    chunk = json.loads(raw)
                    if chunk.get("error"):
                        yield _ndjson({"error": f"Ollama error: {chunk['error']}"})
                        return
                    text = (chunk.get("message") or {}).get("content") or ""
                    if text:
                        yield _ndjson({"delta": text})
                    if chunk.get("done"):
                        break
            yield _ndjson({"done": True, "model": model})
        except requests.ConnectionError:
            yield _ndjson({"error": "Ollama is not running. Start Ollama, then ask again."})
        except requests.Timeout:
            yield _ndjson({"error": "The model took too long to answer. Try a smaller model, for example llama3.2:3b."})
        except Exception as exc:
            yield _ndjson({"error": f"Chat failed: {exc}"})

    return Response(stream_with_context(generate()), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG") == "1"
    if not debug:
        threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    print("EcoSmart is starting. Open http://127.0.0.1:5000 if the browser does not open by itself.")
    app.run(debug=debug)
