import numpy as np

def build_resnet(input_shape, num_classes):
    """
    Builds a small 1D ResNet-like architecture.
    For more complex tasks, consider adding more residual blocks.
    """
    from keras import layers, models
    inputs = layers.Input(shape=input_shape)  # (1024, 2)

    # Initial conv
    # Remove unknown receiver gain while retaining relative I/Q envelope shape.
    x = layers.UnitNormalization(axis=(1, 2))(inputs)
    x = layers.Rescaling(float(np.sqrt(np.prod(input_shape))))(x)
    x = layers.Conv1D(filters=32, kernel_size=15, strides=4, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)

    # --- Residual Block 1 ---
    x = residual_block(x, filters=32, kernel_size=9)
    x = layers.AveragePooling1D(pool_size=4)(x)

    # Longer temporal context for distinguishing FM and AM envelopes.
    x = residual_block(x, filters=32, kernel_size=9, dilation=2)
    x = residual_block(x, filters=32, kernel_size=9, dilation=4)

    # Global Pool + Dense
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    return model

def residual_block(x, filters, kernel_size=3, stride=1, dilation=1):
    """
    A simple residual block with:
      Conv1D -> BatchNorm -> ReLU -> Conv1D -> BatchNorm
      skip connection + ReLU
    """
    from keras import layers
    shortcut = x

    # First conv
    x = layers.Conv1D(filters=filters, kernel_size=kernel_size,
                      strides=stride, dilation_rate=dilation, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Second conv
    x = layers.Conv1D(filters=filters, kernel_size=kernel_size,
                      strides=stride, dilation_rate=dilation, padding='same')(x)
    x = layers.BatchNormalization()(x)

    # Add skip connection
    x = layers.Add()([shortcut, x])
    x = layers.ReLU()(x)

    return x


def main():
    import os, argparse, json
    os.environ.setdefault('KERAS_BACKEND','torch')
    import keras
    from pathlib import Path
    from generate_dataset import dataset
    p=argparse.ArgumentParser();p.add_argument('--per-class',type=int,default=500);p.add_argument('--epochs',type=int,default=24);p.add_argument('--output',type=Path,default=Path('examples'));a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    keras.utils.set_random_seed(42)
    x,y,_=dataset(a.per_class,42);v,w,_=dataset(80,43)
    model=build_resnet((1024,2),5);model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    h=model.fit(x,y,validation_data=(v,w),batch_size=64,epochs=a.epochs,verbose=2,callbacks=[keras.callbacks.ModelCheckpoint(a.output/'model.keras',monitor='val_accuracy',mode='max',save_best_only=True)])
    (a.output/'training_history.json').write_text(json.dumps(h.history,indent=2))

if __name__=='__main__': main()
