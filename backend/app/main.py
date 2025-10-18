import tensorflow as tf
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import io
import os

# Initialize FastAPI app and CORS
app = FastAPI(title="Tomato Disease Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# --- Full definitions for all custom components ---
def squash(v, axis=-1, eps=1e-7):
    s2 = tf.reduce_sum(tf.square(v), axis=axis, keepdims=True)
    scale = s2 / (1.0 + s2) / tf.sqrt(s2 + eps)
    return scale * v
class PrimaryCaps(tf.keras.layers.Layer):
    def __init__(self, caps_dim=8, n_channels=32, kernel=9, strides=2, **kwargs):
        super().__init__(**kwargs)
        self.caps_dim=caps_dim; self.n_channels=n_channels; self.kernel=kernel; self.strides=strides
        self.conv = tf.keras.layers.Conv2D(filters=self.caps_dim*self.n_channels, kernel_size=self.kernel, strides=self.strides, padding='valid', activation='relu')
    def call(self, x):
        x = self.conv(x); shp = tf.shape(x); b, h, w = shp[0], shp[1], shp[2]
        x = tf.reshape(x, (b, h * w * self.n_channels, self.caps_dim)); return squash(x)
    def get_config(self):
        config = super().get_config(); config.update({"caps_dim": self.caps_dim, "n_channels": self.n_channels, "kernel": self.kernel, "strides": self.strides}); return config
class DigitCaps(tf.keras.layers.Layer):
    def __init__(self, n_caps, caps_dim=16, routing_iters=3, **kwargs):
        super().__init__(**kwargs)
        self.n_caps=n_caps; self.caps_dim=caps_dim; self.routing_iters=routing_iters
    def build(self, input_shape):
        n_lower, lower_d = int(input_shape[1]), int(input_shape[2])
        self.W = self.add_weight(shape=[1, n_lower, self.n_caps, self.caps_dim, lower_d], initializer='glorot_uniform', trainable=True, name='W')
    def call(self, x):
        x = tf.expand_dims(x, 2); x = tf.expand_dims(x, -1); u_hat = tf.matmul(self.W, x); u_hat = tf.squeeze(u_hat, -1)
        b = tf.zeros_like(u_hat[..., 0])
        for i in range(self.routing_iters):
            c = tf.nn.softmax(b, axis=2); s = tf.reduce_sum(tf.expand_dims(c, -1) * u_hat, axis=1); v = squash(s)
            if i < self.routing_iters - 1: b += tf.reduce_sum(u_hat * tf.expand_dims(v, 1), axis=-1)
        return v
    def get_config(self):
        config = super().get_config(); config.update({"n_caps": self.n_caps, "caps_dim": self.caps_dim, "routing_iters": self.routing_iters}); return config
class Length(tf.keras.layers.Layer):
    def call(self, s): return tf.sqrt(tf.reduce_sum(tf.square(s), axis=-1) + 1e-7)
    def get_config(self): return super().get_config()
class Mask(tf.keras.layers.Layer):
    def call(self, inputs):
        digit_caps, y_true = inputs
        if y_true is None:
            y_pred_len = tf.sqrt(tf.reduce_sum(tf.square(digit_caps), axis=-1)); y_true = tf.one_hot(tf.argmax(y_pred_len, axis=1), depth=digit_caps.shape[1])
        y_true = tf.cast(y_true, tf.float32); masked = tf.expand_dims(y_true, -1) * digit_caps
        n_caps, caps_dim = int(digit_caps.shape[1]), int(digit_caps.shape[2])
        out = tf.reshape(masked, (tf.shape(masked)[0], n_caps * caps_dim)); out.set_shape((None, n_caps * caps_dim)); return out
    def get_config(self): return super().get_config()

# --- Global variables and constants ---
CLASS_NAMES = [
    'Bacterial_spot', 'Early_blight', 'Late_blight', 'Leaf_Mold',
    'Septoria_leaf_spot', 'Spider_mites Two-spotted_spider_mite',
    'Target_Spot', 'Tomato_Yellow_Leaf_Curl_Virus', 'Tomato_mosaic_virus',
    'healthy', 'powdery_mildew'
]
IMG_SIZE = 64
inference_model = None

# --- Helper Function for Preprocessing ---
def preprocess_image(image_bytes: bytes) -> tf.Tensor:
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image_array = np.array(image, dtype=np.float32) / 255.0
    return tf.expand_dims(image_array, 0)

# --- Model Loading and Sanity Check ---
def build_and_check_model():
    global inference_model
    try:
        custom_objects = {
            'PrimaryCaps': PrimaryCaps, 'DigitCaps': DigitCaps,
            'Length': Length, 'Mask': Mask, 'squash': squash
        }
        
        full_model_path = "models/capsnet_best.keras"
        trained_model = tf.keras.models.load_model(
            full_model_path, custom_objects=custom_objects, compile=False
        )
        
        image_input = trained_model.inputs[0]
        y_prob_output = trained_model.get_layer("y_prob").output
        inference_model = tf.keras.models.Model(
            inputs=image_input, outputs=y_prob_output, name="capsnet_inference"
        )
        print("✅ Inference model built successfully.")
        
        # --- Perform Sanity Check ---
        test_image_path = "test_images/test_image.jpeg"
        if os.path.exists(test_image_path):
            with open(test_image_path, "rb") as f:
                image_bytes = f.read()
            image_tensor = preprocess_image(image_bytes)
            y_prob = inference_model.predict(image_tensor)
            index = np.argmax(y_prob[0])
            print("\n--- SANITY CHECK ---")
            print(f"Test Image: {test_image_path}")
            print(f"Prediction: {CLASS_NAMES[index]}")
            print(f"Confidence: {np.max(y_prob[0]):.2%}")
            print("--------------------\n")
        else:
            print(f"⚠️ Sanity Check Warning: Test image not found at '{test_image_path}'")

    except Exception as e:
        print(f"❌ Error building inference model: {e}")

# Call the function on app startup
build_and_check_model()

# --- API Endpoints ---
@app.get("/")
def read_root():
    return {"message": "Welcome to the Tomato Disease Prediction API!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not inference_model:
        return {"error": "Model is not loaded."}

    image_bytes = await file.read()
    image_tensor = preprocess_image(image_bytes)
    y_prob = inference_model.predict(image_tensor)
    
    predicted_class_index = np.argmax(y_prob[0])
    predicted_class_name = CLASS_NAMES[predicted_class_index]
    confidence = float(np.max(y_prob[0]))
    
    return {
        "predicted_disease": predicted_class_name,
        "confidence": confidence
    }

