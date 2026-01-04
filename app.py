import sys
import os
import gradio as gr

# Make sure your src folder is discoverable
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inference import predict

# Define Gradio interface with proper components
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Leaf Image"),
    outputs=gr.Textbox(label="Predicted Disease"),  # ensures any return is converted to string
    title="🌾 Crop Disease Detection",
    description="Upload a leaf image to identify crop disease and remedies."
)

if __name__ == "__main__":
    # HF Spaces auto handles hosting; share=True is not needed
    demo.launch()
