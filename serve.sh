#!/bin/bash
# Jalankan TensorFlow Serving via Docker

MODEL_DIR="$(pwd)/models/rps_model"
MODEL_NAME="rps_model"

echo "=== Memulai TensorFlow Serving ==="
echo "Model path: $MODEL_DIR"

# Stop container lama jika ada
docker stop tf-serving 2>/dev/null && docker rm tf-serving 2>/dev/null

# Jalankan TF Serving container
docker run -d \
  --name tf-serving \
  -p 8501:8501 \
  -v "$MODEL_DIR:/models/$MODEL_NAME" \
  -e MODEL_NAME=$MODEL_NAME \
  tensorflow/serving

echo ""
echo "=== TF Serving berjalan di port 8501 ==="
echo "Endpoint: http://localhost:8501/v1/models/$MODEL_NAME:predict"
echo ""
echo "Menunggu server siap..."
sleep 5

# Cek status server
curl -s http://localhost:8501/v1/models/$MODEL_NAME | python3 -m json.tool
