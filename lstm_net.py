import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

def create_lstm_model(input_shape=(500, 1), num_classes=3):
    """
    Чистая глубокая LSTM модель (Stacked Bidirectional LSTM).
    Оптимизирована для распознавания формы транзитов на 500 точках.
    """
    model = models.Sequential([
        # Явное указание входной размерности батча
        layers.Input(shape=input_shape),
        
        # Слой 1: Двунаправленный LSTM. return_sequences=True передает временные шаги дальше
        layers.Bidirectional(
            layers.LSTM(64, return_sequences=True, kernel_regularizer=regularizers.l2(1e-5))
        ),
        layers.LayerNormalization(), # Стабилизирует динамику времени намного лучше, чем BatchNorm
        layers.Dropout(0.3),
        
        # Слой 2: Второй уровень рекуррентной памяти. Схлопывает временную ось (return_sequences=False)
        layers.Bidirectional(
            layers.LSTM(64, return_sequences=False, kernel_regularizer=regularizers.l2(1e-5))
        ),
        layers.LayerNormalization(),
        layers.Dropout(0.3),
        
        # Полносвязный слой («мозг» классификатора)
        layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.3),
        
        # Выходной слой: выдает вероятности для 3-х классов
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model