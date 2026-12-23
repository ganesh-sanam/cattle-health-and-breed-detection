from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from predict import predict_breed, predict_disease
import os
import tempfile

app = Flask(__name__)
CORS(app)

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Cattle Breed &amp; Disease Predictor</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 560px; margin: 40px auto; padding: 0 16px; background: #f6f7f9; color: #1f2937; }
    .card { background: #fff; border-radius: 12px; padding: 24px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); }
    h1 { margin-top: 0; font-size: 1.4rem; }
    input[type=file] { margin: 12px 0; display: block; width: 100%; }
    button { background: #2563eb; color: #fff; border: 0; padding: 10px 18px; border-radius: 8px; cursor: pointer; font-size: 1rem; }
    button:disabled { opacity: 0.6; cursor: wait; }
    img { max-width: 100%; max-height: 300px; border-radius: 8px; margin-top: 12px; display: none; }
    .result { margin-top: 16px; padding: 14px; border-radius: 8px; background: #f0fdf4; border: 1px solid #bbf7d0; display: none; }
    .error { margin-top: 16px; padding: 14px; border-radius: 8px; background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; display: none; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Cattle Breed &amp; Disease Prediction</h1>
    <p>Upload a cattle image to identify the breed and check for visible diseases (Healthy, Lumpy Skin Disease, or Mastitis).</p>
    <form id="form">
      <input type="file" id="file" accept="image/*" required>
      <img id="preview" alt="Preview">
      <br>
      <button type="submit" id="btn">Predict</button>
    </form>
    <div id="result" class="result"></div>
    <div id="error" class="error"></div>
  </div>
  <script>
    const fileInput = document.getElementById("file");
    const preview = document.getElementById("preview");
    const resultDiv = document.getElementById("result");
    const errorDiv = document.getElementById("error");
    const btn = document.getElementById("btn");

    fileInput.addEventListener("change", () => {
      const f = fileInput.files[0];
      if (f) {
        preview.src = URL.createObjectURL(f);
        preview.style.display = "block";
      }
      resultDiv.style.display = "none";
      errorDiv.style.display = "none";
    });

    document.getElementById("form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const f = fileInput.files[0];
      if (!f) return;
      btn.disabled = true;
      btn.textContent = "Predicting...";
      resultDiv.style.display = "none";
      errorDiv.style.display = "none";
      try {
        const fd = new FormData();
        fd.append("file", f);
        const res = await fetch("/predict", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Prediction failed");
        resultDiv.innerHTML =
          `<strong>Breed:</strong> ${data.breed} (${data.breed_confidence}%)<br>` +
          `<strong>Disease:</strong> ${data.disease} (${data.disease_confidence}%)`;
        resultDiv.style.display = "block";
      } catch (err) {
        errorDiv.textContent = err.message;
        errorDiv.style.display = "block";
      } finally {
        btn.disabled = false;
        btn.textContent = "Predict";
      }
    });
  </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_HTML)

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files or request.files["file"].filename == "":
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["file"]
    suffix = os.path.splitext(file.filename)[1] or ".jpg"
    tmp_fd, image_path = tempfile.mkstemp(suffix=suffix)
    os.close(tmp_fd)
    try:
        file.save(image_path)

        # Model predictions
        breed, breed_conf = predict_breed(image_path)
        disease, disease_conf = predict_disease(image_path)
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

    return jsonify({
        "breed": breed,
        "breed_confidence": round(breed_conf * 100, 2),
        "disease": disease,
        "disease_confidence": round(disease_conf * 100, 2)
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
