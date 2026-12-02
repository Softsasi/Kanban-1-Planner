"""FastAPI production wrapper for Kanban-1-Planner."""

import os
from fastapi import FastAPI
from pydantic import BaseModel
from inference import MODEL_NAME, predict

app = FastAPI(
    title="Softsasi Kanban-1-Planner API",
    description="FastAPI microservice for Kanban-1-Planner (14B) — Schema-Strict Export v1 JSON Project Planner",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    prompt: str
    temperature: float = 0.1
    max_tokens: int = 512


class PredictResponse(BaseModel):
    model: str
    output: str


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "endpoint": "/v1/kanban"}


@app.post("/v1/kanban", response_model=PredictResponse)
@app.post("/v1/predict", response_model=PredictResponse)
def run_predict(req: PredictRequest):
    out = predict(req.prompt, temperature=req.temperature, max_tokens=req.max_tokens)
    return PredictResponse(model=MODEL_NAME, output=out)
