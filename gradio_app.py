import gradio as gr
from predict import predict_breed, predict_disease

# Satisfy Hugging Face ZeroGPU startup check without consuming GPU quota for CPU inference.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_noop():
        return None
except ImportError:
    pass


def analyze_cattle(image_path):
    if not image_path:
        return "Please upload a cattle image first."

    breed, breed_conf = predict_breed(image_path)
    disease, disease_conf = predict_disease(image_path)

    return (
        f"### Prediction Results\n"
        f"- **Breed:** {breed} (`{breed_conf * 100:.2f}%` confidence)\n"
        f"- **Health Status:** {disease} (`{disease_conf * 100:.2f}%` confidence)"
    )


demo = gr.Interface(
    fn=analyze_cattle,
    inputs=gr.Image(type="filepath", label="Upload Cattle Image"),
    outputs=gr.Markdown(label="Results"),
    title="Cattle Breed & Disease Predictor",
    description=(
        "Upload a cattle image to identify the breed (12 Indian & dairy breeds) "
        "and check for visible diseases (Healthy, Lumpy Skin Disease, or Mastitis)."
    ),
)

if __name__ == "__main__":
    demo.launch(ssr_mode=False)
