# SignCLIP Demo Website

A Flask web application that provides an interactive demo for the
[SignCLIP](https://aclanthology.org/2024.emnlp-main.518/) model — connecting
text and sign language by contrastive learning.

## Structure

```
website/
├── app.py                  # Main Flask application (routes + API)
├── requirements.txt        # Python dependencies (Flask, Flask-Cors)
├── templates/
│   ├── base.html           # Shared layout (navbar, footer)
│   ├── index.html          # Home page (feature cards, quick-start, citation)
│   ├── demo.html           # Interactive demo (embed text/pose, cosine similarity)
│   └── about.html          # About page (architecture, prompt structure, API ref)
└── static/
    ├── css/
    │   └── style.css       # Dark-themed stylesheet
    └── js/
        └── main.js         # Shared JavaScript utilities
```

## Pages

| Route    | Description |
|----------|-------------|
| `/`      | Home — overview of SignCLIP, quick-start API examples, citation |
| `/demo`  | Interactive demo — embed text and pose, compute cosine similarity |
| `/about` | About — architecture, prompt structure, model checkpoints, API reference |

## REST API

| Endpoint                   | Method | Description |
|----------------------------|--------|-------------|
| `/api/status`              | GET    | Health-check; indicates whether the SignCLIP model is loaded |
| `/api/embed/text`          | POST   | Embed text string(s) |
| `/api/embed/pose`          | POST   | Embed base64-encoded `.pose` file(s) |
| `/api/embed/pose/upload`   | POST   | Embed a `.pose` file uploaded via `multipart/form-data` |

### Embed text example

```bash
curl -X POST http://localhost:5000/api/embed/text \
     -H "Content-Type: application/json" \
     -d '{"model_name": "default", "text": ["hello", "thank you"]}'
```

### Embed pose (file upload) example

```bash
curl -X POST http://localhost:5000/api/embed/pose/upload \
     -F "model_name=default" \
     -F "pose_file=@/path/to/your/sign.pose"
```

## Prompt Structure

SignCLIP uses structured text prompts of the form:

```
<spoken-language-code> <sign-language-code> <sign-name> [optional description]
```

Examples:

| Sign | Prompt |
|------|--------|
| ASL HELLO | `<en> <ase> hello` |
| ASL THANK-YOU (with description) | `<en> <ase> thank you a polite expression of gratitude` |
| DGS HAUS | `<de> <gsg> haus` |

See the **About** page (`/about`) for a complete explanation.

## Running Locally

### 1. Install dependencies

```bash
# Website only (no SignCLIP model)
pip install -r website/requirements.txt

# With SignCLIP inference support
conda env create -f examples/MMPT/environment_inference.yml
conda activate signclip_inference
pip install -r website/requirements.txt
```

### 2. Start the server

```bash
cd website
python app.py
# or
PORT=5000 python app.py
```

The website will be available at <http://localhost:5000>.

> **Note:** The `/demo` page requires the SignCLIP model weights to be present
> (see `examples/MMPT/ZZZZZ/demo_sign.py` for configuration — `ZZZZZ` is the
> actual subdirectory name in this repository).  
> The server starts and serves all pages even without the model; API embedding
> endpoints return HTTP 503 when the model is unavailable.
