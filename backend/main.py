
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.sign_recognition import SignRecognition


# --------------------------------------------------
# INITIALIZE RECOGNITION SYSTEM
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing CTS recognition system...")

    app.state.recognizer = SignRecognition()

    print("CTS recognition system ready.")

    yield

    print("Shutting down CTS recognition system...")

    app.state.recognizer.close()


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Connect Through Signs API",
    lifespan=lifespan
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
      "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# BASIC ROUTES
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "message": "CTS backend is running"
    }


@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# --------------------------------------------------
# SIGN RECOGNITION ROUTES
# --------------------------------------------------

@app.post("/recognition/start")
def start_recognition(request: Request):

    recognizer = request.app.state.recognizer

    return recognizer.reset()


@app.post("/recognition/frame")
async def recognize_frame(request: Request):

    recognizer = request.app.state.recognizer

    image_bytes = await request.body()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="No camera frame received."
        )

    try:

        result = await run_in_threadpool(
            recognizer.process_frame,
            image_bytes
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@app.post("/recognition/reset")
def reset_recognition(request: Request):

    recognizer = request.app.state.recognizer

    return recognizer.reset()
