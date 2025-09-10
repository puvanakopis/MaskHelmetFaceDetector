import tensorflow as tf
from tensorflow.keras import layers, models
import cv2
import os
import numpy as np
import random
import pickle



# -------------------- Define Data Directory and Classes --------------------
Data_directory = './images/'
Classes = ['Face_mask', 'Helmet', 'Normal']
img_size = 224 



# -------------------- Create Training Data --------------------
training_Data = []

def create_training_data():
    for category in Classes:
        path = os.path.join(Data_directory, category)
        class_num = Classes.index(category)
        for img in os.listdir(path):
            try:
                img_array = cv2.imread(os.path.join(path, img))
                new_array = cv2.resize(img_array, (img_size, img_size))
                training_Data.append([new_array, class_num])
            except Exception as e:
                print("Error reading file:", img)
    return training_Data

create_training_data()
print("Total Training Samples:", len(training_Data))




# -------------------- Shuffle and Split Data --------------------
random.shuffle(training_Data)

X = []
Y = []

for features, label in training_Data:
    X.append(features)
    Y.append(label)

X = np.array(X).reshape(-1, img_size, img_size, 3) / 255.0 
Y = np.array(Y)



# ------------- Save Data Using Pickle --------------------
with open("X.pickle", "wb") as f:
    pickle.dump(X, f)

with open("Y.pickle", "wb") as f:
    pickle.dump(Y, f)



# -------------------- Build MobileNetV2 Model --------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(img_size, img_size, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.5)(x)
final_output = layers.Dense(len(Classes), activation='softmax')(x)

new_model = models.Model(inputs=base_model.input, outputs=final_output)
new_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
new_model.summary()



# -------------------- Train , Save and Load Model --------------------
new_model.fit(X, Y, epochs=10, validation_split=0.2, batch_size=32)
new_model.save("face-model.h5")
new_model = tf.keras.models.load_model("face-model.h5")



# -------------------- Real-Time Webcam Detection --------------------
faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -------------------- Preprocess Frame --------------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        roi_color = frame[y:y+h, x:x+w]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        face_roi = cv2.cvtColor(roi_color, cv2.COLOR_BGR2RGB)
        final_image = cv2.resize(face_roi, (img_size, img_size))
        final_image = final_image / 255.0
        final_image = np.expand_dims(final_image, axis=0)

        # -------------------- Predict Class --------------------
        prediction = new_model.predict(final_image)
        predicted_class = Classes[np.argmax(prediction)]
        confidence = np.max(prediction)

        label = f"{predicted_class} ({confidence*100:.2f}%)"
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # -------------------- Show Frame --------------------
    cv2.imshow('Face Mask & Helmet Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()