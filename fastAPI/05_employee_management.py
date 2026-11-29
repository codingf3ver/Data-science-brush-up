from pydantic import BaseModel, Field, ConfigDict
from fastapi import FastAPI

app = FastAPI(title='Employee Management API',
              version="1.10.1")

class EmployeeResponse(BaseModel):
    name: str
    salary : float
    department_name: str

class EmployeeInput(BaseModel):

    employee_id : int = Field(gt=0)
    name :  str = Field(min_length=2,max_length=50)
    age : int = Field(ge=18,le=60)
    salary: float =  Field(gt=0)
    department_name:str = Field(min_length=2, max_length=50)
    model_config = ConfigDict(str_strip_whitespace=True)


@app.post("/employees")
def create_employees(employee_input:EmployeeInput):

    result_dict = {
        'Employee ID':employee_input.employee_id,
        'Name':employee_input.name,
        'Age':employee_input.age,
        'Salary':employee_input.salary,
        'Department':employee_input.department_name,
        'Message': "Employee created successfully"

    }
    return result_dict



