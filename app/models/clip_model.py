import clip
import torch
from PIL import Image

device = "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def clip_similarity(image: Image.Image, labels: list):
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    text_tokens = clip.tokenize(labels).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        text_features = model.encode_text(text_tokens)
        similarity = (image_features @ text_features.T).softmax(dim=-1)

    return similarity.squeeze().tolist()