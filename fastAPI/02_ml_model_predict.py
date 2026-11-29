
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {"message": "House Price Prediction API"}

@app.get("/predict")
def predict(area: int, bedrooms: int):

    predicted_price = area * 5000 + bedrooms * 100000

    return {
        "area": area,
        "bedrooms": bedrooms,
        "predicted_price": predicted_price
    }
