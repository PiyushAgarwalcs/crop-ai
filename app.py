import gradio as gr
from inference import predict

# Use Blocks API for better control
with gr.Blocks() as demo:
    gr.Markdown("# 🌾 Crop Disease Detection")
    gr.Markdown("Upload a leaf image to identify crop disease and remedies.")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Leaf Image")
            predict_btn = gr.Button("Analyze", variant="primary")
        
        with gr.Column():
            output_text = gr.Textbox(label="Results", lines=10)
    
    predict_btn.click(fn=predict, inputs=image_input, outputs=output_text)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860
    )