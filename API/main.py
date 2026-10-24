from fastapi import FastAPI
from Struct import Product,Profile

app = FastAPI(title='My first FirstAPI')

person_db: list[Profile]=[
    Profile(
        pid=1,
        name='aashiq',
        post='dse'
    ),
    Profile(
        pid=2,
        name='techie',
        post='digital')]

product_db: list[Product]=[
    Product(
        id=1,
        name='mobile',
        price=100),
    Product(
            id=2,
            name='laptop',
            price=1000)
]



@app.get('/')
def main():
    return "This is my dfault directory check other directory also..."

@app.get('/about')
def about():
    return "This is my About directory"

@app.get('/product/{id}')
def product(id: int) -> str: 
    # return {f"this is product num: {id}"}
    return {"product Id id":id}

@app.post('/product/item')
def product_add(item:Product):
    return item

@app.post('/profile/{prof}')
def product_add(prof:Profile):
    return prof
    