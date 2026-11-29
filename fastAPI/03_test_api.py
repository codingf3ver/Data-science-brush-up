
from fastapi import FastAPI

app = FastAPI(
    title="FastTestAPI",
    version="1.0.0",
    description="Learning FastAPI fundamentals"
)


@app.get("/")
def home():
    return {"message": "Welcome to FastAPI!"}


@app.get("/about")
def about():
    return {
        "app_name": app.title,
        "app_version": app.version
    }


@app.get("/users/{user_id}")
def get_user(user_id: int):
    return {
        "user_id": user_id,
        "message": "User details fetched successfully"
    }


@app.get("/calculate")
def calculate(num1: int, num2: int):

    addition = num1 + num2
    subtraction = num1 - num2
    multiplication = num1 * num2

    division = num1 / num2 if num2 != 0 else None

    return {
        "addition": addition,
        "subtraction": subtraction,
        "multiplication": multiplication,
        "division": division
    }
