import sys, json
import numpy as np
sys.path.append('src')
from tensorflow.keras.models import load_model
from data_loader_images import EMOTIONS
from sklearn.metrics import classification_report, confusion_matrix

X_test = np.load('data/X_test.npy'); y_test = np.load('data/y_test.npy')
model = load_model('models/emotion_model.h5')

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"TEST accuracy: {test_acc:.4f}  loss: {test_loss:.4f}")

y_pred = np.argmax(model.predict(X_test, verbose=0, batch_size=128), axis=1)
report = classification_report(y_test, y_pred, target_names=[EMOTIONS[i] for i in range(7)], output_dict=True)
report_text = classification_report(y_test, y_pred, target_names=[EMOTIONS[i] for i in range(7)])
print(report_text)

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix (rows=true, cols=pred):")
print("        " + " ".join(f"{EMOTIONS[i][:4]:>5s}" for i in range(7)))
for i in range(7):
    print(f"{EMOTIONS[i]:8s}" + " ".join(f"{cm[i][j]:5d}" for j in range(7)))

with open('models/final_eval.json', 'w') as f:
    json.dump({'test_acc': float(test_acc), 'test_loss': float(test_loss),
               'report': report, 'confusion_matrix': cm.tolist()}, f, indent=2)
print("saved models/final_eval.json")
