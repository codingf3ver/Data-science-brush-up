
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

class HouseInput(BaseModel):

    area: int = Field(
        gt=0,
        description="Area must be greater than zero"
    )

    bedrooms: int = Field(
        ge=1,
        le=20
    )

    bathrooms: int = Field(
        ge=1,
        le=10
    )

    location: str | None = None

@app.post("/predict")
def predict_house_price(house: HouseInput):

    predicted_price = (
        house.area * 5000
        + house.bedrooms * 100000
        + house.bathrooms * 50000
    )

    return {
        "area": house.area,
        "bedrooms": house.bedrooms,
        "bathrooms": house.bathrooms,
        "location": house.location,
        "predicted_price": predicted_price
    }
