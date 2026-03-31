import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import re
import shutil
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    import tf_keras
except ImportError as error:
    print(
        "Erro: nao foi possivel importar tf_keras. "
        "Ative o ambiente virtual correto e confirme que o pacote esta instalado."
    )
    raise


ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "archive" / "DATASET"
MODEL_DIR = ROOT_DIR / "modelo"
MODEL_PATH = MODEL_DIR / "keras_model.h5"
LABELS_PATH = MODEL_DIR / "labels.txt"
METADATA_PATH = MODEL_DIR / "metadata.json"
MATRIX_OUTPUT_PATH = Path(__file__).resolve().parent / "matriz_confusao.png"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EXPECTED_CLASSES = ["organic", "recyclable"]
FOLDER_TO_LABEL = {"O": "organic", "R": "recyclable"}
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif"}
RESAMPLE_MODE = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


def main() -> int:
    print("=== Avaliacao do modelo de classificacao ===")

    try:
        dataset_root = find_dataset_root()
        class_names = load_class_names()
        model = load_teachable_machine_model()
        validate_model_output(model, class_names)

        print(f"Dataset detectado em: {dataset_root}")
        print(f"Modelo carregado de: {MODEL_PATH}")
        print(f"Classes consideradas: {class_names}")
        print(f"Pre-processamento: RGB, {IMAGE_SIZE}x{IMAGE_SIZE}, float32, (img / 127.5) - 1")

        samples = collect_test_samples(dataset_root, class_names)
        if not samples:
            raise RuntimeError(
                "Nenhuma imagem de teste foi encontrada em archive/DATASET/TEST/O e archive/DATASET/TEST/R."
            )

        y_true, y_pred, ignored_files = run_inference(model, samples, class_names)
        metrics = calculate_metrics(y_true, y_pred, class_names)
        save_confusion_matrix(y_true, y_pred, class_names)

        print()
        print(f"Imagens avaliadas: {len(y_true)}")
        print(f"Arquivos ignorados: {ignored_files}")
        print(f"Acuracia: {metrics['accuracy']:.4f}")
        print(f"Precisao (macro): {metrics['precision']:.4f}")
        print(f"Recall (macro): {metrics['recall']:.4f}")
        print(f"F1-score (macro): {metrics['f1_score']:.4f}")
        print("\nMatriz de confusao:")
        print(metrics["confusion_matrix"])
        print("\nClassification report:")
        print(metrics["classification_report"])
        print(f"Matriz de confusao salva em: {MATRIX_OUTPUT_PATH}")
        return 0
    except Exception as error:
        print(f"Erro: {error}")
        return 1


def find_dataset_root() -> Path:
    candidate_paths = [
        DATASET_DIR,
        ROOT_DIR / "DATASET",
        ROOT_DIR / "archive" / "DATASET" / "DATASET",
    ]

    for candidate in candidate_paths:
        if has_expected_dataset_structure(candidate):
            return candidate

    raise FileNotFoundError(
        "Nao foi possivel localizar o dataset. Estrutura esperada: "
        "archive/DATASET/TRAIN/O, archive/DATASET/TRAIN/R, archive/DATASET/TEST/O e archive/DATASET/TEST/R."
    )


def has_expected_dataset_structure(dataset_root: Path) -> bool:
    required_paths = [
        dataset_root / "TRAIN" / "O",
        dataset_root / "TRAIN" / "R",
        dataset_root / "TEST" / "O",
        dataset_root / "TEST" / "R",
    ]
    return all(path.is_dir() for path in required_paths)


def load_class_names() -> list[str]:
    if LABELS_PATH.is_file():
        labels = [
            normalize_label(line)
            for line in LABELS_PATH.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
    elif METADATA_PATH.is_file():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8-sig"))
        labels = [normalize_label(label) for label in metadata.get("labels", []) if str(label).strip()]
    else:
        labels = EXPECTED_CLASSES.copy()

    labels = [label for label in labels if label]
    if not labels:
        raise RuntimeError(
            "Nao foi possivel identificar as classes do modelo. Verifique modelo/labels.txt ou modelo/metadata.json."
        )

    if labels != EXPECTED_CLASSES:
        raise RuntimeError(
            f"As classes detectadas no modelo sao {labels}, mas este projeto exige exatamente {EXPECTED_CLASSES}."
        )

    return labels


def normalize_label(raw_label: str) -> str:
    cleaned = re.sub(r"^\d+\s+", "", str(raw_label).strip()).lower()
    cleaned = "".join(
        character
        for character in unicodedata.normalize("NFD", cleaned)
        if unicodedata.category(character) != "Mn"
    )

    aliases = {
        "o": "organic",
        "organic": "organic",
        "organico": "organic",
        "r": "recyclable",
        "recyclable": "recyclable",
        "reciclavel": "recyclable",
    }
    return aliases.get(cleaned, cleaned.replace(" ", "_"))


def load_teachable_machine_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Arquivo modelo/keras_model.h5 nao encontrado. Exporte o modelo em Keras no Teachable Machine "
            "e coloque o arquivo dentro da pasta modelo/."
        )

    try:
        with tempfile.TemporaryDirectory(prefix="tm_eval_") as temp_dir:
            temp_model_path = Path(temp_dir) / "keras_model.h5"
            shutil.copy2(MODEL_PATH, temp_model_path)
            return tf_keras.models.load_model(str(temp_model_path), compile=False)
    except Exception as error:
        raise RuntimeError(
            "Falha ao carregar modelo/keras_model.h5 com tf_keras. "
            "Este script usa TF_USE_LEGACY_KERAS=1 e faz uma copia temporaria do .h5 para evitar "
            "problemas de caminho Unicode no Windows ao abrir exportacoes do Teachable Machine. "
            f"Detalhes: {error}"
        ) from error


def validate_model_output(model, class_names: list[str]) -> None:
    output_shape = getattr(model, "output_shape", None)
    if isinstance(output_shape, list):
        output_shape = output_shape[0]

    output_count = output_shape[-1] if output_shape else None
    try:
        normalized_output_count = int(output_count)
    except (TypeError, ValueError):
        return

    if normalized_output_count != len(class_names):
        raise RuntimeError(
            "A quantidade de saidas do modelo nao corresponde as classes esperadas. "
            f"Saidas do modelo: {normalized_output_count}. Classes detectadas: {class_names}."
        )


def collect_test_samples(dataset_root: Path, class_names: list[str]) -> list[tuple[Path, int]]:
    label_to_index = {label: index for index, label in enumerate(class_names)}
    samples: list[tuple[Path, int]] = []

    for folder_name, label_name in FOLDER_TO_LABEL.items():
        folder_path = dataset_root / "TEST" / folder_name
        if not folder_path.is_dir():
            raise FileNotFoundError(f"Pasta de teste nao encontrada: {folder_path}")

        folder_samples = sorted(
            file_path
            for file_path in folder_path.iterdir()
            if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS
        )
        samples.extend((file_path, label_to_index[label_name]) for file_path in folder_samples)

    return samples


def run_inference(model, samples: list[tuple[Path, int]], class_names: list[str]) -> tuple[list[int], list[int], int]:
    y_true: list[int] = []
    y_pred: list[int] = []
    ignored_files = 0

    for batch_number, (batch_images, batch_labels, batch_ignored) in enumerate(
        iter_image_batches(samples, IMAGE_SIZE, BATCH_SIZE),
        start=1,
    ):
        predictions = model.predict(batch_images, verbose=0)
        predictions = np.asarray(predictions[0] if isinstance(predictions, list) else predictions)

        if predictions.ndim != 2 or predictions.shape[1] != len(class_names):
            raise RuntimeError(
                "A saida do modelo nao possui o formato esperado para classificacao. "
                f"Formato recebido: {predictions.shape}."
            )

        batch_predictions = np.argmax(predictions, axis=1).tolist()
        y_true.extend(batch_labels)
        y_pred.extend(batch_predictions)
        ignored_files += batch_ignored

        print(
            f"Lote {batch_number}: {len(batch_labels)} imagens processadas "
            f"(acumulado: {len(y_true)})."
        )

    if not y_true:
        raise RuntimeError("Nenhuma imagem valida foi processada durante a avaliacao.")

    return y_true, y_pred, ignored_files


def iter_image_batches(
    samples: Iterable[tuple[Path, int]],
    image_size: int,
    batch_size: int,
) -> Iterable[tuple[np.ndarray, list[int], int]]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    ignored_files = 0

    for image_path, label_index in samples:
        try:
            images.append(preprocess_image(image_path, image_size))
            labels.append(label_index)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            ignored_files += 1
            print(f"Aviso: arquivo ignorado '{image_path.name}': {error}")
            continue

        if len(images) == batch_size:
            yield np.stack(images, axis=0), labels.copy(), ignored_files
            images.clear()
            labels.clear()
            ignored_files = 0

    if images:
        yield np.stack(images, axis=0), labels.copy(), ignored_files


def preprocess_image(image_path: Path, image_size: int) -> np.ndarray:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize((image_size, image_size), RESAMPLE_MODE)
        image_array = np.asarray(image, dtype=np.float32)

    if image_array.ndim != 3 or image_array.shape[2] != 3:
        raise ValueError("Formato de imagem invalido para o modelo.")

    return (image_array / 127.5) - 1.0


def calculate_metrics(y_true: list[int], y_pred: list[int], class_names: list[str]) -> dict[str, object]:
    labels = list(range(len(class_names)))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            digits=4,
            zero_division=0,
        ),
    }


def save_confusion_matrix(y_true: list[int], y_pred: list[int], class_names: list[str]) -> None:
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    figure, axis = plt.subplots(figsize=(7, 6))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
    display.plot(ax=axis, cmap="Greens", colorbar=False, values_format="d")
    axis.set_title("Matriz de confusao")
    figure.tight_layout()
    figure.savefig(MATRIX_OUTPUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    sys.exit(main())
