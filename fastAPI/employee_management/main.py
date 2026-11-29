from fastapi import FastAPI

from database.connection import engine, Base
from routers import employees

from models.employee import Employee

app = FastAPI(
    title="Employee Management API",
    version="2.0.0"
)

# Create tables for this learning example
Base.metadata.create_all(bind=engine)

app.include_router(employees.router)


@app.get("/")
def home():
    return {"message": "Employee Management API"}