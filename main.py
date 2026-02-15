from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel
import pandas as pd

mushroom_app = FastAPI()


model = joblib.load('mushroom_model.pkl')
scaler = joblib.load('mushroom_scaler.pkl')



class MushroomSchema(BaseModel):
    cap_shape: int
    cap_surface: int
    cap_color: int
    bruises: int
    odor: int
    gill_size: int
    gill_color: int


@mushroom_app.post('/predic')
async def predict(mushroom: MushroomSchema):

    mushroom_dict = mushroom.dict()
    features = list(mushroom_dict.values())


    scaled_data = scaler.transform([features])

    prediction = model.predict(scaled_data)[0]
    prediction = int(prediction)


    if prediction == 1:
        result = 'poisonous (ядовитый)'
    else:
        result = 'edible (съедобный)'

    return {'class_prediction': result}


if __name__ == '__main__':
    uvicorn.run(mushroom_app, host='127.0.0.1', port=8000)