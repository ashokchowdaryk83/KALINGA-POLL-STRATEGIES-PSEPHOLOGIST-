from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import io
import hashlib

app = FastAPI(title="Kalinga Poll Strategies Psephology API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

POLL_DATA = {
    "up-2027-mood": {
        "title": "UP Next Election Mood Tracker (403 Seats)",
        "options": {"BJP+": 412, "SP+": 389, "BSP": 114, "INC": 68, "Others": 45},
        "voted_hashes": set()
    }
}

UP_5_TERMS = [
    {"year": 2002, "BJP": 88, "SP": 143, "BSP": 98, "INC": 25, "Others": 49, "turnout": 53.8},
    {"year": 2007, "BJP": 51, "SP": 97, "BSP": 206, "INC": 22, "Others": 27, "turnout": 46.0},
    {"year": 2012, "BJP": 47, "SP": 224, "BSP": 80, "INC": 28, "Others": 24, "turnout": 59.5},
    {"year": 2017, "BJP": 312, "SP": 47, "BSP": 19, "INC": 7, "Others": 18, "turnout": 60.7},
    {"year": 2022, "BJP": 255, "SP": 111, "BSP": 1, "INC": 2, "Others": 34, "turnout": 60.2},
]

@app.get("/")
def health_check():
    return {"status": "live", "service": "Kalinga Poll Strategies API"}

@app.get("/api/up-history")
def get_up_history():
    return {"total_seats": 403, "majority_mark": 202, "terms": UP_5_TERMS}

@app.post("/api/analyze-upload")
async def analyze_uploaded_data(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid CSV file format.")

    required = {"constituency", "historical_vote_share", "survey_vote_share"}
    if not required.issubset(set(df.columns)):
        raise HTTPException(status_code=400, detail=f"CSV must contain columns: {required}")

    df["swing"] = df["survey_vote_share"] - df["historical_vote_share"]

    X_train = np.array([[28, -5], [32, -2], [36, 0], [39, 1.5], [42, 3], [46, 5]])
    y_train = np.array([0, 0, 0, 1, 1, 1])
    model = LogisticRegression().fit(X_train, y_train)

    features = df[["survey_vote_share", "swing"]].fillna(0).values
    df["win_probability_%"] = np.round(model.predict_proba(features)[:, 1] * 100, 1)
    df["projected_status"] = np.where(df["win_probability_%"] >= 50.0, "Likely Win", "Trailing / Toss-up")

    return {
        "total_seats_analyzed": len(df),
        "projected_wins": int((df["win_probability_%"] >= 50.0).sum()),
        "average_swing_%": round(float(df["swing"].mean()), 2),
        "constituency_projections": df.to_dict(orient="records")
    }

class VoteRequest(BaseModel):
    poll_id: str
    choice: str
    device_fingerprint: str

@app.get("/api/polls/{poll_id}")
def get_poll(poll_id: str):
    poll = POLL_DATA.get(poll_id)
    if not poll:
        raise HTTPException(status_code=404, detail="Poll not found")
    total = sum(poll["options"].values())
    results = {
        k: {"votes": v, "percentage": round((v / total * 100) if total else 0, 1)}
        for k, v in poll["options"].items()
    }
    return {"title": poll["title"], "total_votes": total, "results": results}

@app.post("/api/polls/vote")
def cast_vote(req: VoteRequest):
    poll = POLL_DATA.get(req.poll_id)
    if not poll or req.choice not in poll["options"]:
        raise HTTPException(status_code=400, detail="Invalid poll or choice")
    voter_hash = hashlib.sha256(req.device_fingerprint.encode()).hexdigest()
    if voter_hash in poll["voted_hashes"]:
        raise HTTPException(status_code=403, detail="Duplicate vote blocked")
    poll["options"][req.choice] += 1
    poll["voted_hashes"].add(voter_hash)
    return get_poll(req.poll_id)

class AdRequest(BaseModel):
    constituency: str
    party_name: str
    key_issue: str
    language: str = "English"

@app.post("/api/generate-ad")
def generate_campaign_ad(req: AdRequest):
    if req.language.lower() == "hindi":
        headline = f"{req.constituency} का विकास, {req.party_name} के साथ!"
        body = f"{req.key_issue} के समाधान और पारदर्शी नेतृत्व के लिए {req.party_name} को चुनें। आपका हर वोट क्षेत्र के उज्ज्वल भविष्य की गारंटी है।"
    else:
        headline = f"Transforming {req.constituency}: Progress with {req.party_name}"
        body = f"Committed to solving {req.key_issue} with data-driven governance and grassroots accountability. Vote {req.party_name} for a stronger {req.constituency}."
    return {"headline": headline, "whatsapp_copy": body, "hashtags": [f"#{req.constituency.replace(' ', '')}", f"#{req.party_name}", "#Election2027"]}

@app.get("/api/pricing")
def calculate_live_price(constituencies: int = 10, include_ai_ads: bool = True, live_polls: int = 5):
    base_inr = 2499
    seat_cost = constituencies * 150
    ai_cost = 1999 if include_ai_ads else 0
    poll_cost = live_polls * 250
    total_inr = base_inr + seat_cost + ai_cost + poll_cost
    return {
        "currency": "INR",
        "monthly_total": total_inr,
        "breakdown": {"base": base_inr, "seats": seat_cost, "ai_ads": ai_cost, "polls": poll_cost}
    }
