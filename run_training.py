import sys, time, json, numpy as np
sys.path.append('src')
from model import build_emotion_cnn_light
from data_loader_images import get_class_weights, EMOTIONS
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

X_train = np.load('data/X_train.npy')
y_train = np.load('data/y_train.npy')
X_val = np.load('data/X_val.npy')
y_val = np.load('data/y_val.npy')
X_test = np.load('data/X_test.npy')
y_test = np.load('data/y_test.npy')

print(f"train {X_train.shape} val {X_val.shape} test {X_test.shape}", flush=True)

class_weights = get_class_weights(y_train)
print("class weights:", class_weights, flush=True)

datagen = ImageDataGenerator(
    rotation_range=10, width_shift_range=0.1, height_shift_range=0.1,
    zoom_range=0.1, horizontal_flip=True,
)
train_gen = datagen.flow(X_train, y_train, batch_size=128)

model = build_emotion_cnn_light()
model.compile(optimizer=Adam(learning_rate=1e-3),
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])

callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ModelCheckpoint('models/emotion_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1),
]

t0 = time.time()
history = model.fit(
    train_gen,
    steps_per_epoch=len(X_train) // 128,
    epochs=25,
    validation_data=(X_val, y_val),
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=2,
)
print(f"Training took {time.time()-t0:.1f}s", flush=True)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"TEST accuracy: {test_acc:.4f}  loss: {test_loss:.4f}", flush=True)

from sklearn.metrics import classification_report
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
report = classification_report(y_test, y_pred, target_names=[EMOTIONS[i] for i in range(7)])
print(report, flush=True)

with open('models/training_log.json', 'w') as f:
    json.dump({
        'history': {k: [float(x) for x in v] for k, v in history.history.items()},
        'test_accuracy': float(test_acc),
        'test_loss': float(test_loss),
        'classification_report': report,
    }, f, indent=2)

print("DONE", flush=True)
