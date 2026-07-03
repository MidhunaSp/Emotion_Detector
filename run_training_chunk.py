"""
Resumable training: run this repeatedly. Each invocation trains a few
more epochs starting from the last checkpoint, appends to log.jsonl,
and exits before any tool-call timeout can kill it mid-epoch.
"""
import sys, time, json, os
import numpy as np
sys.path.append('src')
from model import build_emotion_cnn_light
from data_loader_images import get_class_weights, EMOTIONS
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

EPOCHS_PER_CALL = int(sys.argv[1]) if len(sys.argv) > 1 else 2
CKPT = 'models/emotion_model.h5'
STATE = 'models/state.json'
LOG = 'models/log.jsonl'

X_train = np.load('data/X_train.npy'); y_train = np.load('data/y_train.npy')
X_val = np.load('data/X_val.npy'); y_val = np.load('data/y_val.npy')

class_weights = get_class_weights(y_train)

datagen = ImageDataGenerator(rotation_range=10, width_shift_range=0.1,
                              height_shift_range=0.1, zoom_range=0.1, horizontal_flip=True)
train_gen = datagen.flow(X_train, y_train, batch_size=128, seed=42)

state = {'epoch': 0, 'best_val_acc': 0.0, 'lr': 1e-3, 'bad_epochs': 0}
if os.path.exists(STATE):
    state = json.load(open(STATE))

if os.path.exists(CKPT):
    model = load_model(CKPT)
    print(f"Resumed from checkpoint at epoch {state['epoch']}", flush=True)
else:
    model = build_emotion_cnn_light()
    print("Built new model", flush=True)

model.compile(optimizer=Adam(learning_rate=state['lr']),
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])

steps = len(X_train) // 128
t0 = time.time()

for local_epoch in range(EPOCHS_PER_CALL):
    h = model.fit(train_gen, steps_per_epoch=steps, epochs=1,
                   validation_data=(X_val, y_val), class_weight=class_weights, verbose=2)
    state['epoch'] += 1
    val_acc = h.history['val_accuracy'][0]
    val_loss = h.history['val_loss'][0]
    train_acc = h.history['accuracy'][0]
    train_loss = h.history['loss'][0]

    improved = val_acc > state['best_val_acc']
    if improved:
        state['best_val_acc'] = val_acc
        state['bad_epochs'] = 0
        model.save(CKPT)
    else:
        state['bad_epochs'] += 1
        if state['bad_epochs'] >= 2:
            state['lr'] = max(state['lr'] * 0.5, 1e-6)
            state['bad_epochs'] = 0

    with open(LOG, 'a') as f:
        f.write(json.dumps({
            'epoch': state['epoch'], 'train_acc': train_acc, 'train_loss': train_loss,
            'val_acc': val_acc, 'val_loss': val_loss, 'improved': improved, 'lr': state['lr'],
        }) + '\n')

    json.dump(state, open(STATE, 'w'))
    print(f"epoch {state['epoch']} val_acc={val_acc:.4f} (best={state['best_val_acc']:.4f}) "
          f"val_loss={val_loss:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    if state['bad_epochs'] == 0 and state['epoch'] > 8 and not improved:
        pass  # placeholder for potential early stop signal

print(f"CALL DONE. total_epoch={state['epoch']} best_val_acc={state['best_val_acc']:.4f} "
      f"wall={time.time()-t0:.1f}s", flush=True)
