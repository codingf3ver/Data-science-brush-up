
from fastapi import FastAPI

# Create FastAPI application
app = FastAPI()

# First API endpoint
@app.get("/")
def home():
    return {"message": "Welcome to FastAPI!"}
