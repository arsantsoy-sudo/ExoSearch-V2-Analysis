import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

def create_1d_cnn(input_shape=(500, 1), num_classes=3):
    """
    Классическая 1D-CNN архитектура, оптимизированная под 500 точек.
    """
    model = models.Sequential([
        # Блок 1
        layers.Conv1D(32, kernel_size=11, padding='same', activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),
        
        # Блок 2
        layers.Conv1D(64, kernel_size=7, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),
        
        # Блок 3
        layers.Conv1D(64, kernel_size=3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(), # Защита от Overfitting
        
        # Полносвязный слой
        layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.4),
        
        # Выход
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model