import os
from fastapi import FastAPI, Request, Form
from fastapi.responses import RedirectResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from starlette.status import HTTP_303_SEE_OTHER
from fastapi.templating import Jinja2Templates
from io import BytesIO
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timezone

from app.database import users_collection, models_collection, predictions_collection
from app.auth import hash_password


app = FastAPI()

SESSION_SECRET = os.getenv("SESSION_SECRET", "dev-only-change-me")
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET)

app.mount("/static", StaticFiles(directory="app/static"), name="static")
app.mount("/outputs", StaticFiles(directory="app/outputs"), name="outputs")
templates = Jinja2Templates(directory="app/templates")

_ml_model = None

def load_model_from_mongo():
    """
    Load the active ML model from InventoryDB.models once and cache it.
    Expects a document with _id='active' and BinData field 'artifact'.
    """
    global _ml_model
    if _ml_model is not None:
        return _ml_model

    doc = models_collection.find_one({"_id": "active"}, {"artifact": 1})
    if not doc or "artifact" not in doc:
        raise RuntimeError("No active model found in InventoryDB.models with _id='active'.")

    raw_bytes = bytes(doc["artifact"])  # BinData -> bytes
    _ml_model = joblib.load(BytesIO(raw_bytes))
    return _ml_model


@app.get("/", response_class=HTMLResponse)
def root():
    return RedirectResponse(url="/login", status_code=HTTP_303_SEE_OTHER)


@app.get("/signup", response_class=HTMLResponse)
def signup_page(request: Request):
    return templates.TemplateResponse("signup.html", {"request": request, "error": None})


@app.post("/signup", response_class=HTMLResponse)
def signup_submit(
    request: Request,
    first_name: str = Form(...),
    last_name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    telephone: str = Form(...),
    agree: str = Form(...),
):
    normalized_email = email.strip().lower()

    existing = users_collection.find_one({"email": normalized_email})
    if existing:
        return templates.TemplateResponse(
            "signup.html",
            {"request": request, "error": "This email is already registered. Please login."},
            status_code=400,
        )

    user_doc = {
        "first_name": first_name.strip(),
        "last_name": last_name.strip(),
        "email": normalized_email,
        "password": hash_password(password),
        "telephone": telephone.strip(),
        "agree": True,
    }

    users_collection.insert_one(user_doc)

    request.session["user_email"] = normalized_email
    request.session["remember_me"] = False

    return RedirectResponse(url="/ai-insights", status_code=HTTP_303_SEE_OTHER)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@app.post("/login", response_class=HTMLResponse)
def login_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    remember: str = Form(...),
):
    normalized_email = email.strip().lower()
    hashed = hash_password(password)

    user = users_collection.find_one({"email": normalized_email, "password": hashed})
    if not user:
        return templates.TemplateResponse(
            "login.html",
            {"request": request, "error": "Invalid email or password."},
            status_code=401,
        )

    request.session["user_email"] = normalized_email
    request.session["remember_me"] = True

    return RedirectResponse(url="/ai-insights", status_code=HTTP_303_SEE_OTHER)


@app.get("/profile", response_class=HTMLResponse)
def profile_page(request: Request):
    user_email = request.session.get("user_email")
    if not user_email:
        return RedirectResponse(url="/login", status_code=HTTP_303_SEE_OTHER)

    user = users_collection.find_one({"email": user_email}, {"password": 0})
    if not user:
        request.session.clear()
        return RedirectResponse(url="/login", status_code=HTTP_303_SEE_OTHER)

    return templates.TemplateResponse("profile.html", {"request": request, "user": user})


@app.get("/report", response_class=HTMLResponse)
def report_page(request: Request):
    user_email = request.session.get("user_email")
    if not user_email:
        return RedirectResponse(url="/login", status_code=HTTP_303_SEE_OTHER)

    # the report is served statically from /outputs/...
    return templates.TemplateResponse(
        "report.html",
        {"request": request, "report_url": "/outputs/stakeholder_report.html"},
    )


@app.get("/ai-insights", response_class=HTMLResponse)
def ai_insights_page(request: Request):
    user_email = request.session.get("user_email")
    if not user_email:
        return RedirectResponse(url="/login", status_code=HTTP_303_SEE_OTHER)

    return templates.TemplateResponse(
        "ai_insights.html",
        {"request": request, "error": None, "prediction": None}
    )


@app.post("/ai-insights", response_class=HTMLResponse)
def ai_insights_submit(
    request: Request,
    brand: str = Form(...),
    model: str = Form(...),
    screen_size_inches: float = Form(...),
    color: str = Form(...),
    harddisk_gb: int = Form(...),
    cpu: str = Form(""),
    ram_gb: int = Form(...),
    os_name: str = Form(...),
    special_features: str = Form(""),
    graphics: str = Form(...),
    graphics_coprocessor: str = Form(...),
    cpu_speed_ghz: float = Form(...),
    rating: float = Form(...),
    price_dollar: float = Form(...),
    available_stock: int = Form(...),
):
    user_email = request.session.get("user_email")
    if not user_email:
        return RedirectResponse(url="/login", status_code=HTTP_303_SEE_OTHER)

    try:
        ml_model = load_model_from_mongo()

        # Must match training column names exactly
        payload = {
            "brand": brand,
            "model": model,
            "screen_size Inches": float(screen_size_inches),
            "color": color,
            "harddisk GB": int(harddisk_gb),
            "cpu": (cpu.strip() or None),
            "ram GB": int(ram_gb),
            "OS": os_name,
            "special_features": (special_features.strip() or None),
            "graphics": graphics,
            "graphics_coprocessor": graphics_coprocessor,
            "cpu_speed (GHz)": float(cpu_speed_ghz),
            "rating": float(rating),
            "Price $": float(price_dollar),
            "Available Stock": int(available_stock),
        }

        X_new = pd.DataFrame([payload])
        pred = ml_model.predict(X_new)

        pred = np.rint(pred)
        pred = np.clip(pred, 0, None)

        prediction_int = int(pred[0])

        predictions_collection.insert_one({
            "user_email": user_email,
            "source": "html",
            "inputs": payload,
            "prediction": {
                "units_sold_forecast": prediction_int
            },
            "created_at": datetime.now(timezone.utc)
        })

        return templates.TemplateResponse(
            "ai_insights.html",
            {"request": request, "error": None, "prediction": prediction_int},
        )

    except Exception as e:
        return templates.TemplateResponse(
            "ai_insights.html",
            {"request": request, "error": str(e), "prediction": None},
            status_code=500,
        )


# ---------------------------
# LOGOUT (button on profile)
# ---------------------------
@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=HTTP_303_SEE_OTHER)


# -----------------------------------
# DELETE ACCOUNT (button on profile)
# -----------------------------------
@app.post("/delete-account")
def delete_account(request: Request):
    user_email = request.session.get("user_email")
    if user_email:
        users_collection.delete_one({"email": user_email})
        predictions_collection.delete_many({"user_email": user_email}) # bonus
    request.session.clear()
    return RedirectResponse(url="/signup", status_code=HTTP_303_SEE_OTHER)