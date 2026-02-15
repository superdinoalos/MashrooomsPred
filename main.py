from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel
import pandas as pd

mushroom_app = FastAPI()

# Загружаем модель и скалер (обученные на всех 22 признаках)
model = joblib.load('mushroom_model.pkl')
scaler = joblib.load('mushroom_scaler.pkl')


# Прописываем ВСЕ столбцы датасета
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
    # Превращаем данные в словарь
    mushroom_dict = mushroom.dict()

    # Извлекаем значения. Важно: порядок должен быть таким же, как при обучении!
    # Мы используем list(mushroom_dict.values()), так как в Pydantic порядок полей сохраняется
    features = list(mushroom_dict.values())

    # Масштабируем данные
    scaled_data = scaler.transform([features])

    # Делаем предсказание
    prediction = model.predict(scaled_data)[0]
    prediction = int(prediction)

    # Расшифровка (p - poisonous (1), e - edible (0))
    if prediction == 1:
        result = 'poisonous'
    else:
        result = 'edible'

    return {'class': result}


if __name__ == '__main__':
    uvicorn.run(mushroom_app, host='127.0.0.1', port=8000)