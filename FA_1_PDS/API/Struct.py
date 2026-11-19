from pydantic import BaseModel,Field,field_validator,functional_validators,EmailStr

class Product(BaseModel):
    id:int=Field(gt=0,description="Id shouldnot be Zero")
    name:str=None
    price:float=0.00
class Profile(BaseModel):
    pid:int=Field(gt=0)
    name:str=Field(min_length=3)
    post:str=Field(min_length=3)
    