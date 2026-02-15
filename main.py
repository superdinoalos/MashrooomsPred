from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel
import pandas as pd
import numpy as np

mushroom_app = FastAPI()


model = joblib.load('mushroom_model (1).pkl')
scaler = joblib.load('mushroom_scaler (1).pkl')
encoders = joblib.load('mushroom_encoders (1).pkl')


class MushroomSchema(BaseModel):
    cap_shape: str
    cap_surface: str
    cap_color: str
    bruises: str
    odor: str
    gill_attachment: str
    gill_spacing: str
    gill_size: str
    gill_color: str
    stalk_shape: str
    stalk_root: str
    stalk_surface_above_ring: str
    stalk_surface_below_ring: str
    stalk_color_above_ring: str
    stalk_color_below_ring: str
    veil_type: str
    veil_color: str
    ring_number: str
    ring_type: str
    spore_print_color: str
    population: str
    habitat: str


@mushroom_app.post('/predict')
async def predict(mushroom: MushroomSchema):

    input_dict = mushroom.model_dump()

    csv_columns = [
        'cap-shape', 'cap-surface', 'cap-color', 'bruises', 'odor',
        'gill-attachment', 'gill-spacing', 'gill-size', 'gill-color',
        'stalk-shape', 'stalk-root', 'stalk-surface-above-ring',
        'stalk-surface-below-ring', 'stalk-color-above-ring',
        'stalk-color-below-ring', 'veil-type', 'veil-color',
        'ring-number', 'ring-type', 'spore-print-color',
        'population', 'habitat'
    ]

    features_list = []
    for col in csv_columns:
        pydantic_name = col.replace('-', '_')
        letter_val = input_dict[pydantic_name]

        encoded_val = encoders[col].transform([letter_val])[0]
        features_list.append(encoded_val)


    features_df = pd.DataFrame([features_list], columns=csv_columns)


    scaled_data = scaler.transform(features_df)


    prediction = int(model.predict(scaled_data)[0])


    res_text = encoders['class'].inverse_transform([prediction])[0]
    final_result = 'poisonous' if res_text == 'p' else 'edible'

    return {'class': final_result}


if __name__ == '__main__':
    uvicorn.run(mushroom_app, host='127.0.0.1', port=8001)