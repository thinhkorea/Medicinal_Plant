import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as preprocess_input_mobilenet
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import class_weight

# ------------------------- CONFIG -------------------------
DATASET_BASE = "D:/NLCS/Final/Split_Leaves"  
DATASET_TEST = "D:/NLCS/Final" 

TRAIN_DIR = os.path.join(DATASET_BASE, "train")
VAL_DIR   = os.path.join(DATASET_BASE, "val")
TEST_DIR  = os.path.join(DATASET_TEST, "MixTest")

IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 16
EPOCHS = 15
WARMUP_EPOCHS = 3
SEED = 42
PLOT_SAVE_PATH = "mobilenetv2_224x224_new.png"
# ----------------------------------------------------------

def prepare_data_generators():
    datagen_train = ImageDataGenerator(
        preprocessing_function=preprocess_input_mobilenet,
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    datagen_val = ImageDataGenerator(preprocessing_function=preprocess_input_mobilenet)

    train_gen = datagen_train.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=SEED
    )

    val_gen = datagen_val.flow_from_directory(
        VAL_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    return train_gen, val_gen

def compute_class_weights(train_generator):
    weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_generator.classes),
        y=train_generator.classes
    )
    return dict(enumerate(weights))

def build_model(num_classes):
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    return model, base_model

def unfreeze_last_layers(base_model, num_layers=100):
    for layer in base_model.layers[-num_layers:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

def plot_training_history(history_dict, filename="training_plot.png", best_epoch=None):
    acc = history_dict['accuracy']
    val_acc = history_dict['val_accuracy']
    loss = history_dict['loss']
    val_loss = history_dict['val_loss']
    epochs_range = list(range(1, len(acc) + 1))

    # Chọn step hiển thị cho trục x để tránh bị rối
    step = 1 if len(acc) <= 20 else (2 if len(acc) <= 40 else 5)
    xtick_values = list(range(1, len(acc)+1, step))
    if best_epoch and best_epoch not in xtick_values:
        xtick_values.append(best_epoch)
        xtick_values = sorted(xtick_values)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Train Accuracy', marker='o')
    plt.plot(epochs_range, val_acc, label='Val Accuracy', marker='o')
    if best_epoch:
        plt.axvline(best_epoch, color='gray', linestyle='--', label=f'Best Epoch: {best_epoch}')
    plt.title('Accuracy over Epochs')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.xticks(xtick_values)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Train Loss', marker='o')
    plt.plot(epochs_range, val_loss, label='Val Loss', marker='o')
    if best_epoch:
        plt.axvline(best_epoch, color='gray', linestyle='--', label=f'Best Epoch: {best_epoch}')
    plt.title('Loss over Epochs')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.xticks(xtick_values)
    plt.legend()

    plt.tight_layout()
    plt.savefig(filename)
    print(f"\nĐã lưu biểu đồ huấn luyện vào: {filename}")
    plt.close()

def main():
    train_generator, val_generator = prepare_data_generators()
    class_weights = compute_class_weights(train_generator)

    model, base_model = build_model(train_generator.num_classes)

    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    print("\nBắt đầu huấn luyện...")
    start_time = time.time()

    history_warmup = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=WARMUP_EPOCHS,
        class_weight=class_weights
    )

    unfreeze_last_layers(base_model, num_layers=100)
    model.compile(optimizer=Adam(learning_rate=1e-5),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3)

    history_finetune = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        initial_epoch=WARMUP_EPOCHS,
        class_weight=class_weights,
        callbacks=[early_stop, reduce_lr]
    )

    elapsed_time = time.time() - start_time
    print(f"\nTổng thời gian huấn luyện: {elapsed_time / 60:.2f} phút")

    history = {
        'loss': history_warmup.history['loss'] + history_finetune.history['loss'],
        'val_loss': history_warmup.history['val_loss'] + history_finetune.history['val_loss'],
        'accuracy': history_warmup.history['accuracy'] + history_finetune.history['accuracy'],
        'val_accuracy': history_warmup.history['val_accuracy'] + history_finetune.history['val_accuracy'],
    }

    total_epochs_run = WARMUP_EPOCHS + len(history_finetune.history['loss'])
    best_epoch = WARMUP_EPOCHS + np.argmin(history_finetune.history['val_loss'])

    plot_training_history(history, filename=PLOT_SAVE_PATH, best_epoch=best_epoch)

    model.save("mobilenetv2_model_224x224_new.h5")
    print("\nĐã lưu toàn bộ mô hình vào mobilenetv2_model_224x224_new.h5")

    val_generator.reset()
    y_pred = model.predict(val_generator, steps=np.ceil(val_generator.samples / BATCH_SIZE))
    y_pred_classes = np.argmax(y_pred, axis=1)

    print("\nClassification Report (Validation):")
    print(classification_report(val_generator.classes, y_pred_classes,
                                target_names=list(val_generator.class_indices.keys())))

    datagen_test = ImageDataGenerator(preprocessing_function=preprocess_input_mobilenet)
    test_generator = datagen_test.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    test_generator.reset()
    y_test_pred = model.predict(test_generator, steps=np.ceil(test_generator.samples / BATCH_SIZE))
    y_test_pred_classes = np.argmax(y_test_pred, axis=1)

    test_accuracy = accuracy_score(test_generator.classes, y_test_pred_classes)
    print("\n*** ĐÁNH GIÁ TRÊN TẬP TEST ***")
    print(f"Độ chính xác tổng thể: {test_accuracy:.4f}")

    target_names = list(test_generator.class_indices.keys())
    report = classification_report(test_generator.classes, y_test_pred_classes, target_names=target_names)
    print("Classification Report:")
    print(report)

    with open("test_classification_report_new.txt", "w", encoding="utf-8") as f:
        f.write(f"Độ chính xác tổng thể: {test_accuracy:.4f}\n\n")
        f.write(report)
    print("\nĐã lưu báo cáo phân lớp vào file: test_classification_report_new.txt")

    print(f"\nSố epoch đã train: {total_epochs_run}")
    print(f"Mô hình được lưu lại với trọng số tốt nhất tại epoch thứ: {best_epoch}")

if __name__ == "__main__":
    main()
