import os
from datetime import datetime

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file

from detector import generate_frames, get_mode, log_file, log_lock, set_mode

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/events")
def api_events():
    if not os.path.exists(log_file):
        return jsonify([])

    with log_lock:
        try:
            df = pd.read_csv(log_file)
        except Exception:
            return jsonify([])

    if df.empty:
        return jsonify([])

    for col, default_val in [("Time", ""), ("Zone", "-"), ("Event", ""), ("Confidence", "")]:
        if col not in df.columns:
            df[col] = default_val

    recent = df[["Time", "Zone", "Event", "Confidence"]].tail(10).iloc[::-1]
    recent = recent.astype(object).fillna("")
    return jsonify(recent.to_dict(orient="records"))


@app.route("/download/log")
def download_log():
    if not os.path.exists(log_file) or os.path.getsize(log_file) == 0:
        return jsonify({"error": "No surveillance alert log file is available yet."}), 404

    with log_lock:
        try:
            df = pd.read_csv(log_file)
        except Exception:
            return jsonify({"error": "The surveillance alert log file could not be read."}), 404

    if df.empty:
        return jsonify({"error": "The surveillance alert log is currently empty."}), 404

    filename = f"surveillance_log_{datetime.now().strftime('%Y-%m-%d')}.csv"
    return send_file(
        os.path.abspath(log_file),
        mimetype="text/csv",
        as_attachment=True,
        download_name=filename,
    )


@app.route("/api/mode", methods=["GET", "POST"])
def api_mode():
    if request.method == "GET":
        return jsonify(get_mode())

    data = request.get_json(silent=True) or {}
    use_video = data.get("use_video", None)
    result = set_mode(use_video)
    status = 400 if "error" in result else 200
    return jsonify(result), status


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
