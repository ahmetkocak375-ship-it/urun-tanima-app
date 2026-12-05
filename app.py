
import os
import gradio as gr
import cv2
from ultralytics import YOLO

model = YOLO("best.pt")

def urunleri_tani(goruntu):
    if goruntu is None:
        return None

    sonuc = model.predict(
        goruntu,
        imgsz=512,
        conf=0.25,
        verbose=False
    )

    return cv2.cvtColor(
        sonuc[0].plot(),
        cv2.COLOR_BGR2RGB
    )

with gr.Blocks() as demo:
    gr.Markdown("# Canlı Ürün Tanıma")

    kamera = gr.Image(
        sources=["webcam"],
        type="numpy",
        label="Telefon Kamerası"
    )

    sonuc = gr.Image(label="Tanıma Sonucu")

    kamera.stream(
        urunleri_tani,
        inputs=kamera,
        outputs=sonuc,
        stream_every=0.5
    )

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", "10000"))
)

