"""
check_model.py
Quick sanity check: confirms the model file loads and reports its size,
so you can tell whether it's the small CPU-trained version (~685K params)
or the full Colab GPU-trained version (~3.5M params).
"""
from tensorflow.keras.models import load_model

m = load_model("models/emotion_model.h5")
m.summary()
print("\nTotal params:", m.count_params())

if m.count_params() > 2_000_000:
    print("-> This is the FULL-SIZE model (GPU-trained, ~3.5M params). Looks correct.")
else:
    print("-> This is the LIGHTWEIGHT model (~685K params). "
          "If you meant to swap in the Colab model, double check the file was replaced.")