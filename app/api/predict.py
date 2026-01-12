from fastapi import APIRouter, UploadFile, File, Form
from PIL import Image
import io
from app.models.clip_model import clip_similarity

router = APIRouter()

@router.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    labels: str = Form(...)
):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    label_list = labels.split(",")
    scores = clip_similarity(image, label_list)
    return dict(zip(label_list, scores))