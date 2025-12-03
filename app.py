from flask import Flask, request, jsonify, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from flask_cors import CORS
from PIL import Image
import os
import numpy as np
from tensorflow.keras.applications import EfficientNetB3, MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as preprocess_input_mobilenet


app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*", "methods": ["GET", "POST", "OPTIONS"]}})

app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+mysqlconnector://root:111111@localhost/medicinal_plants'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['IMAGE_FOLDER'] = os.path.join(os.getcwd(), 'Image_DB')
db = SQLAlchemy(app)

IMG_SIZE = 300
class_dir = "Split_Leaves/train"
weights_eff = "models/efficientnetb3_model_weights_300x300.h5"
weights_mobi = "models/mobilenetv2_model_224x224_new.h5"
class_names = sorted(os.listdir(class_dir))
NUM_CLASSES = len(class_names)

efficient_model = EfficientNetB3(weights=None, include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
x = efficient_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)
efficient_model = Model(inputs=efficient_model.input, outputs=output)
efficient_model.load_weights(weights_eff)

mobile_model = MobileNetV2(weights=None, include_top=False, input_shape=(224, 224, 3))
x = mobile_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)
mobile_model = Model(inputs=mobile_model.input, outputs=output)
mobile_model.load_weights(weights_mobi)

class Plant(db.Model):
    __tablename__ = 'plants'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False)
    scientific_name = db.Column(db.String(100), nullable=True)
    description = db.Column(db.Text, nullable=True)
    image_url = db.Column(db.String(255), nullable=True)
    note = db.Column(db.Text, nullable=True)

    def __repr__(self):
        return f"<Plant {self.name}>"

@app.route("/plants/search", methods=["GET"])
def search_plant():
    plant_name = request.args.get('name')
    plant = Plant.query.filter(Plant.name.ilike(f"%{plant_name}%")).first()

    if plant:
        plant_image_url = plant.image_url.split("/")[-1] if plant.image_url else None
        return jsonify({
            "id": plant.id,
            "name": plant.name,
            "scientific_name": plant.scientific_name,
            "description": plant.description,
            "image_url": plant_image_url,
            "note": plant.note
        }), 200
    return jsonify({"error": "Không tìm thấy cây thuốc"}), 404

@app.route("/predict", methods=["POST"])
def predict():
    if 'file' not in request.files or 'model' not in request.form:
        return jsonify({"error": "Không có file hoặc mô hình được gửi lên."}), 400

    file = request.files['file']
    model_choice = request.form['model']
    if file.filename == '':
        return jsonify({"error": "Tên file rỗng."}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
        if model_choice == 'MobileNetV2':
            img = img.resize((224, 224))  
            img_array = preprocess_input_mobilenet(np.array(img).astype("float32"))
        else:
            img = img.resize((IMG_SIZE, IMG_SIZE))
            img_array = preprocess_input(np.array(img).astype("float32")) 

        img_array = np.expand_dims(img_array, axis=0)

        if model_choice == 'MobileNetV2':
            model = mobile_model
        else:
            model = efficient_model

        preds = model.predict(img_array)[0]
        pred_class_idx = int(np.argmax(preds))
        confidence = float(np.max(preds))
        predicted_name = class_names[pred_class_idx]

        print("Predicted:", predicted_name)
        print("Confidence:", confidence)

        plant = Plant.query.filter(Plant.scientific_name.ilike(f"%{predicted_name}%")).first()

        if plant:
            plant_image_url = plant.image_url.split("/")[-1] if plant.image_url else None
            return jsonify({
                "predicted_name": predicted_name,
                "confidence": confidence,
                "model_used": model_choice,
                "plant": {
                    "id": plant.id,
                    "name": plant.name,
                    "scientific_name": plant.scientific_name,
                    "description": plant.description,
                    "image_url": plant_image_url,
                    "note": plant.note
                }
            }), 200
        else:
            return jsonify({
                "predicted_name": predicted_name,
                "confidence": confidence,
                "model_used": model_choice,
                "error": "Không tìm thấy thông tin cây thuốc trong cơ sở dữ liệu."
            }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/images/<filename>')
def serve_image(filename):
    return send_from_directory(app.config['IMAGE_FOLDER'], filename)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)