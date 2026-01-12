from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.predict import router

app = FastAPI(title="CLIP Live Demo API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

@app.get("/")
def root():
    return {"message": "CLIP backend running"}