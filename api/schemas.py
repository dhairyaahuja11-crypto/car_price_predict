from pydantic import BaseModel, Field, validator


class CarFeatures(BaseModel):
    Car_Name: str = Field(..., example="maruti swift")
    year: int = Field(..., ge=1990, le=2024, example=2018)
    km_driven: int = Field(..., ge=0, le=500_000, example=45000)
    fuel: str = Field(..., example="Petrol")
    seller_type: str = Field(..., example="Individual")
    transmission: str = Field(..., example="Manual")
    owner: str = Field(..., example="First Owner")

    @validator("fuel")
    def fuel_valid(cls, v):
        allowed = {"Petrol", "Diesel", "CNG", "LPG", "Electric"}
        if v not in allowed:
            raise ValueError(f"fuel must be one of {allowed}")
        return v

    @validator("transmission")
    def transmission_valid(cls, v):
        if v not in {"Manual", "Automatic"}:
            raise ValueError("transmission must be Manual or Automatic")
        return v


class PredictionResponse(BaseModel):
    predicted_price_inr: float
    model_version: str
    run_id: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
