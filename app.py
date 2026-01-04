import gradio as gr
from inference import predict

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="🌾 Crop Disease Detection",
    description="Upload a leaf image to identify crop disease and remedies."
)

# demo.launch()
if __name__ == "__main__":
    demo.launch(
        #share=True
    )

