from fastapi import FastAPI
from router import upload

app = FastAPI()

app.include_router(upload.router)