from pydantic import BaseModel, Field, ConfigDict


class EmployeeCreate(BaseModel):

    name: str = Field(min_length=2, max_length=50)
    age: int = Field(ge=18, le=60)
    salary: float = Field(gt=0)
    department: str = Field(min_length=2)


class EmployeeResponse(BaseModel):

    employee_id: int
    name: str
    age: int
    salary: float
    department: str

    model_config = ConfigDict(from_attributes=True)

class EmployeeUpdate(BaseModel):

    name: str | None = Field(default=None, min_length=2, max_length=50)
    age: int | None = Field(default=None, ge=18, le=60)
    salary: float | None = Field(default=None, gt=0)
    department: str | None = Field(default=None, min_length=2)

    model_config = ConfigDict(str_strip_whitespace=True)

