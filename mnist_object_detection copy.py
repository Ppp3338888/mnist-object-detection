"""
MNIST Object Detection (Classification + Bounding Box Localization)
=====================================================================
Rebuilt step-by-step from the tutorial. Each MNIST digit (28x28) is randomly
pasted onto a 75x75 blank canvas, and the model learns to:
  1. Classify which digit (0-9) it is
  2. Regress the bounding box (xmin, ymin, xmax, ymax) around it

Sections:
  1. Imports & config
  2. Visualization utilities
  3. Data loading & preprocessing
  4. Network definition
  5. Training
  6. Intersection-over-Union (IoU) + evaluation
  7. Visualize predictions

Requirements (versions used in the tutorial):
  tensorflow==2.18.0
  tensorflow-datasets==4.9.1
  pillow==9.1.1
  matplotlib==3.5.2
  numpy<2  (~1.26.x)

Install with:
  pip install "tensorflow==2.18.0" "tensorflow-datasets==4.9.1" "pillow==9.1.1" "matplotlib==3.5.2" "numpy<2" --break-system-packages
"""

# =========================================================
# 1. Imports & config
# =========================================================
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw, ImageFont

IMAGE_SIZE = 75
USE_NORMALIZED_COORDINATES = True

# =========================================================
# 2. Visualization utilities
# =========================================================

def draw_bounding_box_on_image(image, ymin, xmin, ymax, xmax,
                                color='red', thickness=1,
                                use_normalized_coordinates=True):
    """Draws a single bounding box on a PIL image."""
    draw = ImageDraw.Draw(image)
    im_width, im_height = image.size
    if use_normalized_coordinates:
        left, right = xmin * im_width, xmax * im_width
        top, bottom = ymin * im_height, ymax * im_height
    else:
        left, right, top, bottom = xmin, xmax, ymin, ymax

    draw.line([(left, top), (left, bottom), (right, bottom),
               (right, top), (left, top)], width=thickness, fill=color)


def draw_bounding_boxes_on_image(image, boxes, color=(), thickness=4, display_str_list=()):
    """Draws multiple bounding boxes on a PIL image."""
    boxes_shape = boxes.shape
    if not boxes_shape:
        return
    if len(boxes_shape) != 2 or boxes_shape[1] != 4:
        raise ValueError('Input must be of size [N, 4]')
    for i in range(boxes_shape[0]):
        draw_bounding_box_on_image(
            image, boxes[i, 1], boxes[i, 0], boxes[i, 3], boxes[i, 2],
            color=color[i] if color else 'red',
            thickness=thickness)

def draw_bounding_box_on_image_array(image, ymin, xmin, ymax, xmax,
                                      color='red', thickness=1,
                                      display_str_list=(),
                                      use_normalized_coordinates=True):
    """Wraps a numpy image array in a PIL Image, draws a box, returns numpy array."""
    image_pil = Image.fromarray(np.uint8(image)).convert('RGB')
    draw_bounding_box_on_image(image_pil, ymin, xmin, ymax, xmax, color,
                                thickness, use_normalized_coordinates)
    np.copyto(image, np.array(image_pil))


def draw_bounding_boxes_on_image_array(image, boxes, color=(), thickness=4, display_str_list=()):
    """Draws multiple boxes directly on a numpy image array."""
    image_pil = Image.fromarray(image)
    draw_bounding_boxes_on_image(image_pil, boxes, color, thickness, display_str_list)
    np.copyto(image, np.array(image_pil))
    return image


def dataset_to_numpy_util(training_dataset, validation_dataset, N):
    """Pulls one batch from the training and validation tf.data.Datasets as numpy arrays."""
    batch_train_ds = training_dataset.unbatch().batch(N)

    if tf.executing_eagerly():
        for validation_digits, (validation_labels, validation_bboxes) in validation_dataset:
            validation_digits = validation_digits.numpy()
            validation_labels = validation_labels.numpy()
            validation_bboxes = validation_bboxes.numpy()
            break
        for training_digits, (training_labels, training_bboxes) in batch_train_ds:
            training_digits = training_digits.numpy()
            training_labels = training_labels.numpy()
            training_bboxes = training_bboxes.numpy()
            break
    else:
        validation_digits, (validation_labels, validation_bboxes) = tf.compat.v1.data.make_one_shot_iterator(validation_dataset).get_next()
        training_digits, (training_labels, training_bboxes) = tf.compat.v1.data.make_one_shot_iterator(batch_train_ds).get_next()

    validation_labels = np.argmax(validation_labels, axis=1)
    training_labels = np.argmax(training_labels, axis=1)

    return (training_digits, training_labels, training_bboxes,
            validation_digits, validation_labels, validation_bboxes)


def create_digits_from_local_fonts(n):
    """Renders the digits 0..9 (repeated) using local matplotlib fonts, for quick sanity checks."""
    font_labels = []
    img = Image.new('LA', (75 * n, 75), color=(0, 255))
    font1 = ImageFont.truetype(
        os.path.join(os.path.dirname(plt.__file__), 'mpl-data/fonts/ttf/DejaVuSansMono-Bold.ttf'), 25)
    font2 = ImageFont.truetype(
        os.path.join(os.path.dirname(plt.__file__), 'mpl-data/fonts/ttf/STIXGeneral.ttf'), 25)
    d = ImageDraw.Draw(img)
    for i in range(n):
        font_labels.append(i % 10)
        d.text((7 + i * 75, 0 if i < 10 else -4), str(i % 10), fill=(255, 255),
               font=font1 if i < 10 else font2)
    font_digits = np.array(img.getdata(), dtype=np.float32)[:, 0] / 255.0
    font_digits = np.reshape(np.stack(np.split(font_digits, n)), [n, 75 * 75])
    return font_digits, font_labels


def display_digits_with_boxes(digits, predictions, labels, pred_bboxes, bboxes, iou, title):
    """Displays a row of MNIST digits with true (green) and predicted (red) bounding boxes."""
    n = 10
    indexes = np.random.choice(len(predictions), size=n)
    n_digits = digits[indexes]
    n_predictions = predictions[indexes]
    n_labels = labels[indexes]

    n_iou = []
    if len(iou) > 0:
        n_iou = iou[indexes]

    if len(pred_bboxes) > 0:
        n_pred_bboxes = pred_bboxes[indexes]
    if len(bboxes) > 0:
        n_bboxes = bboxes[indexes]

    n_digits = n_digits * 255.0
    n_digits = n_digits.reshape(n, 75, 75)

    fig = plt.figure(figsize=(20, 4))
    plt.title(title)
    plt.yticks([])
    plt.xticks([])

    for i in range(n):
        ax = fig.add_subplot(1, 10, i + 1)
        bboxes_to_plot = []
        if len(pred_bboxes) > i:
            bboxes_to_plot.append(n_pred_bboxes[i])
        if len(bboxes) > i:
            bboxes_to_plot.append(n_bboxes[i])

        img_to_draw = draw_bounding_boxes_on_image_array(
            image=n_digits[i], boxes=np.asarray(bboxes_to_plot),
            color=['red', 'green'], display_str_list=["True", "Pred"])

        plt.xlabel(n_predictions[i])
        plt.xticks([])
        plt.yticks([])

        if n_predictions[i] != n_labels[i]:
            ax.xaxis.label.set_color('red')

        plt.imshow(img_to_draw)

        if len(iou) > i:
            color = "black"
            iou_threshold = 0.6
            if n_iou[i][0] < iou_threshold:
                color = "red"
            ax.annotate('IoU: %.2f' % n_iou[i][0], xy=(0, 0),
                         xytext=(0.4, -0.3), xycoords='axes fraction',
                         color=color, fontsize=10)


def plot_metric(history, metric_name, title, ylim=5):
    plt.title(title)
    plt.ylim(0, ylim)
    plt.plot(history.history[metric_name], color='blue', label=metric_name)
    plt.plot(history.history['val_' + metric_name], color='green', label='val_' + metric_name)
    plt.legend()


# =========================================================
# 3. Data loading & preprocessing
# =========================================================

def read_image_tfds(image, label):
    """Loads a 28x28 MNIST digit, pastes it at a random location on a 75x75 canvas,
    and returns the normalized image + one-hot label + normalized bounding box."""
    xmin = tf.random.uniform((), 0, 48, dtype=tf.int32)
    ymin = tf.random.uniform((), 0, 48, dtype=tf.int32)
    image = tf.reshape(image, (28, 28, 1))
    image = tf.image.pad_to_bounding_box(image, ymin, xmin, 75, 75)
    image = tf.cast(image, tf.float32) / 255.0

    xmin = tf.cast(xmin, tf.float32)
    ymin = tf.cast(ymin, tf.float32)

    xmax = (xmin + 28) / 75
    ymax = (ymin + 28) / 75
    xmin = xmin / 75
    ymin = ymin / 75

    return image, (tf.one_hot(label, 10), [xmin, ymin, xmax, ymax])


def get_training_dataset(strategy=None):
    dataset = tfds.load("mnist", split="train", as_supervised=True, try_gcs=True)
    dataset = dataset.map(read_image_tfds, num_parallel_calls=16)
    dataset = dataset.shuffle(5000, reshuffle_each_iteration=True)
    dataset = dataset.repeat()
    batch_size = 64 * (strategy.num_replicas_in_sync if strategy else 1)
    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.prefetch(-1)
    return dataset


def get_validation_dataset(strategy=None):
    dataset = tfds.load("mnist", split="test", as_supervised=True, try_gcs=True)
    dataset = dataset.map(read_image_tfds, num_parallel_calls=16)
    batch_size = 64 * (strategy.num_replicas_in_sync if strategy else 1)
    dataset = dataset.batch(10000, drop_remainder=True)
    dataset = dataset.repeat()
    return dataset


# =========================================================
# 4. Network definition
# =========================================================

def feature_extractor(inputs):
    x = tf.keras.layers.Conv2D(16, activation='relu', kernel_size=3,
                                input_shape=(75, 75, 1))(inputs)
    x = tf.keras.layers.AveragePooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(32, activation='relu', kernel_size=3)(x)
    x = tf.keras.layers.AveragePooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(64, activation='relu', kernel_size=3)(x)
    x = tf.keras.layers.AveragePooling2D((2, 2))(x)
    return x


def dense_layers(inputs):
    x = tf.keras.layers.Flatten()(inputs)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    return x


def classifier(inputs):
    return tf.keras.layers.Dense(10, activation='softmax', name='classification')(inputs)


def bounding_box_regression(inputs):
    return tf.keras.layers.Dense(4, name='bounding_box')(inputs)


def final_model(inputs):
    feature_cnn = feature_extractor(inputs)
    dense_output = dense_layers(feature_cnn)
    classification_output = classifier(dense_output)
    bounding_box_output = bounding_box_regression(dense_output)

    model = tf.keras.Model(inputs=inputs,
                            outputs=[classification_output, bounding_box_output])
    return model


def define_and_compile_model(inputs):
    model = final_model(inputs)
    model.compile(
        optimizer='adam',
        loss={'classification': 'categorical_crossentropy',
              'bounding_box': 'mse'},
        metrics={'classification': 'accuracy',
                 'bounding_box': 'mse'}
    )
    return model


# =========================================================
# 5. Intersection-over-Union (IoU)
# =========================================================

def intersection_over_union(pred_box, true_box):
    xmin_pred, ymin_pred, xmax_pred, ymax_pred = np.split(pred_box, 4, axis=1)
    xmin_true, ymin_true, xmax_true, ymax_true = np.split(true_box, 4, axis=1)

    smoothing_factor = 1e-10

    xmin_overlap = np.maximum(xmin_pred, xmin_true)
    xmax_overlap = np.minimum(xmax_pred, xmax_true)
    ymin_overlap = np.maximum(ymin_pred, ymin_true)
    ymax_overlap = np.minimum(ymax_pred, ymax_true)

    pred_box_area = (xmax_pred - xmin_pred) * (ymax_pred - ymin_pred)
    true_box_area = (xmax_true - xmin_true) * (ymax_true - ymin_true)

    overlap_area = np.maximum((xmax_overlap - xmin_overlap), 0) * \
                   np.maximum((ymax_overlap - ymin_overlap), 0)
    union_area = pred_box_area + true_box_area - overlap_area

    iou = (overlap_area + smoothing_factor) / (union_area + smoothing_factor)
    return iou


# =========================================================
# 6. Main: train, evaluate, visualize
# =========================================================

def main():
    strategy = tf.distribute.get_strategy()
    print("Number of replicas:", strategy.num_replicas_in_sync)

    training_dataset = get_training_dataset(strategy)
    validation_dataset = get_validation_dataset(strategy)

    # Sanity-check visualization before training
    (training_digits, training_labels, training_bboxes,
     validation_digits, validation_labels, validation_bboxes) = dataset_to_numpy_util(
        training_dataset, validation_dataset, 10)

    display_digits_with_boxes(
        training_digits, training_labels, training_labels,
        np.array([]), training_bboxes, np.array([]), "training digits")
    plt.savefig("sanity_check_training.png")
    plt.close()

    with strategy.scope():
        inputs = tf.keras.layers.Input(shape=(75, 75, 1))
        model = define_and_compile_model(inputs)
    model.summary()

    EPOCHS = 20
    BATCH_SIZE = 64 * strategy.num_replicas_in_sync
    steps_per_epoch = 60000 // BATCH_SIZE
    validation_steps = 1

    history = model.fit(
        training_dataset,
        steps_per_epoch=steps_per_epoch,
        validation_data=validation_dataset,
        validation_steps=validation_steps,
        epochs=EPOCHS
    )

    loss, classification_loss, bounding_box_loss, classification_accuracy, bounding_box_mse = \
        model.evaluate(validation_dataset, steps=1)
    print("\n" + "-" * 40)
    print("Validation accuracy: ", classification_accuracy)

    plt.figure(figsize=(15, 4))
    plt.subplot(1, 3, 1)
    plot_metric(history, 'bounding_box_mse', 'Bounding Box MSE')
    plt.subplot(1, 3, 2)
    plot_metric(history, 'classification_accuracy', 'Classification Accuracy', ylim=1)
    plt.subplot(1, 3, 3)
    plot_metric(history, 'classification_loss', 'Classification Loss')
    plt.savefig("training_curves.png")
    plt.close()

    # Predictions on validation data
    predictions = model.predict(validation_digits, batch_size=64)
    predicted_labels = np.argmax(predictions[0], axis=1)
    predicted_bboxes = predictions[1]

    iou = intersection_over_union(predicted_bboxes, validation_bboxes)

    display_digits_with_boxes(
        validation_digits, predicted_labels, validation_labels,
        predicted_bboxes, validation_bboxes, iou, "true and predicted values")
    plt.savefig("final_predictions.png")
    plt.close()

    print("Saved: sanity_check_training.png, training_curves.png, final_predictions.png")


if __name__ == "__main__":
    main()
