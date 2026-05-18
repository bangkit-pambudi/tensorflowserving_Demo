import requests
import tensorflow as tf


filename = 'images/paper.jpg'

def images_preprocessing(filename):
    image = tf.io.decode_image(open(filename, 'rb').read(), channels=3)
    image = tf.image.resize(image, [150, 150])
    image = image / 255.

    image_tensor = tf.expand_dims(image, 0)
    image_tensor = image_tensor.numpy().tolist()

    return image_tensor

# Siapkan data untuk dikirim ke TF Serving
image_tensor = images_preprocessing(filename=filename)
json_data = {
    "instances": image_tensor
}

# Endpoint TF Serving: http://localhost:8501/v1/models/MODEL_NAME:predict
endpoint = "http://localhost:8501/v1/models/rps_model:predict"

# Kirim request ke Prediction API
response = requests.post(endpoint, json=json_data)

map_labels = {0: "Paper", 1: "Rock", 2: "Scissors"}
prediction = tf.argmax(response.json()['predictions'][0]).numpy()
print(f"Prediksi: {map_labels[prediction]}")
