"""
SignCLIP Demo Website
Flask web application that serves as the frontend and API gateway for the SignCLIP model.
"""

import io
import os
import base64
import sys

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Lazy model loading (only when the demo routes are actually hit)
# ---------------------------------------------------------------------------
_signclip_available = False

def _try_import_signclip():
    """Attempt to import SignCLIP inference helpers; mark as unavailable if missing."""
    global _signclip_available
    try:
        # Add the MMPT path so the standalone website can find the inference code.
        # Note: "ZZZZZ" is the actual subdirectory name inside examples/MMPT that
        # contains the SignCLIP inference helpers (demo_sign.py, app.py, etc.).
        mmpt_root = os.path.join(os.path.dirname(__file__), "..", "examples", "MMPT")
        if mmpt_root not in sys.path:
            sys.path.insert(0, mmpt_root)
        from ZZZZZ.demo_sign import embed_pose, embed_text  # noqa: F401
        _signclip_available = True
    except Exception:
        _signclip_available = False


_try_import_signclip()

# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/demo")
def demo():
    return render_template("demo.html")


@app.route("/about")
def about():
    return render_template("about.html")


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.route("/api/status", methods=["GET"])
def api_status():
    """Health-check endpoint."""
    return jsonify({
        "status": "ok",
        "signclip_available": _signclip_available,
    })


@app.route("/api/embed/text", methods=["POST"])
def embed_text_route():
    """
    Embed one or more text strings with SignCLIP.

    Request body (JSON):
        model_name (str): model to use — "default", "asl_citizen", "asl_finetune", or "suisse".
        text (str | list[str]): text string(s) to embed.

    Response (JSON):
        embeddings (list[list[float]]): embedding vectors.
    """
    if not _signclip_available:
        return jsonify({"error": "SignCLIP model is not available on this server."}), 503

    from ZZZZZ.demo_sign import embed_text  # type: ignore  # ZZZZZ is the real subdir name

    payload = request.get_json(force=True)
    model_name = payload.get("model_name", "default")
    text = payload.get("text")
    if text is None:
        return jsonify({"error": "Missing 'text' field."}), 400

    embeddings = embed_text(text, model_name=model_name)
    return jsonify({"embeddings": embeddings.tolist()})


@app.route("/api/embed/pose", methods=["POST"])
def embed_pose_route():
    """
    Embed one or more pose sequences with SignCLIP.

    Request body (JSON):
        model_name (str): model to use.
        pose (str | list[str]): base64-encoded .pose file(s).

    Response (JSON):
        embeddings (list[list[float]]): embedding vectors.
    """
    if not _signclip_available:
        return jsonify({"error": "SignCLIP model is not available on this server."}), 503

    from pose_format import Pose  # type: ignore
    from ZZZZZ.demo_sign import embed_pose  # type: ignore  # ZZZZZ is the real subdir name

    payload = request.get_json(force=True)
    model_name = payload.get("model_name", "default")
    pose_data = payload.get("pose")
    if pose_data is None:
        return jsonify({"error": "Missing 'pose' field."}), 400

    if not isinstance(pose_data, list):
        pose_data = [pose_data]

    poses = [Pose.read(base64.b64decode(p)) for p in pose_data]
    embeddings = embed_pose(poses, model_name=model_name)
    return jsonify({"embeddings": embeddings.tolist()})


@app.route("/api/embed/pose/upload", methods=["POST"])
def embed_pose_upload():
    """
    Embed a .pose file uploaded directly via multipart/form-data.

    Form fields:
        model_name (str, optional): model to use (default: "default").
        pose_file (file): the .pose file to embed.

    Response (JSON):
        embeddings (list[list[float]]): embedding vectors.
    """
    if not _signclip_available:
        return jsonify({"error": "SignCLIP model is not available on this server."}), 503

    from pose_format import Pose  # type: ignore
    from ZZZZZ.demo_sign import embed_pose  # type: ignore  # ZZZZZ is the real subdir name

    if "pose_file" not in request.files:
        return jsonify({"error": "Missing 'pose_file' in uploaded files."}), 400

    model_name = request.form.get("model_name", "default")
    raw = request.files["pose_file"].read()
    pose = Pose.read(raw)
    embeddings = embed_pose([pose], model_name=model_name)
    return jsonify({"embeddings": embeddings.tolist()})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
