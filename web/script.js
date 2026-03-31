const MODEL_URL = "../modelo/model.json";
const METADATA_URL = "../modelo/metadata.json";
const FALLBACK_LABELS = ["organic", "recyclable"];

const state = {
  model: null,
  labels: [...FALLBACK_LABELS],
  imageSize: 224,
  imageSelected: false,
};

const elements = {};

document.addEventListener("DOMContentLoaded", () => {
  bindElements();
  attachEvents();
  initializeApplication();
});

function bindElements() {
  elements.imageInput = document.getElementById("image-input");
  elements.predictButton = document.getElementById("predict-button");
  elements.reloadModelButton = document.getElementById("reload-model-button");
  elements.previewImage = document.getElementById("preview-image");
  elements.previewPlaceholder = document.getElementById("preview-placeholder");
  elements.statusMessage = document.getElementById("status-message");
  elements.modelBadge = document.getElementById("model-badge");
  elements.predictedClass = document.getElementById("predicted-class");
  elements.predictedConfidence = document.getElementById("predicted-confidence");
  elements.probabilityList = document.getElementById("probability-list");
}

function attachEvents() {
  elements.imageInput.addEventListener("change", handleImageSelection);
  elements.predictButton.addEventListener("click", classifySelectedImage);
  elements.reloadModelButton.addEventListener("click", initializeApplication);
}

async function initializeApplication() {
  if (window.location.protocol === "file:") {
    state.model = null;
    state.labels = [...FALLBACK_LABELS];
    state.imageSize = 224;
    setStatus(
      "Abra esta página por um servidor local. No Windows, execute `py -m http.server 8000` ou `python -m http.server 8000` na pasta do projeto e acesse http://localhost:8000/web/.",
      "error"
    );
    setModelBadge("Servidor local necessário", false);
    updateActionState();
    return;
  }

  if (!window.tf) {
    state.model = null;
    state.labels = [...FALLBACK_LABELS];
    state.imageSize = 224;
    setStatus(
      "Não foi possível carregar o TensorFlow.js. Verifique sua conexão com a internet para baixar a biblioteca CDN.",
      "error"
    );
    setModelBadge("TensorFlow.js indisponível", false);
    updateActionState();
    return;
  }

  setStatus("Carregando o modelo TensorFlow.js...", "info");
  setModelBadge("Carregando modelo...", false);
  updateActionState(true);

  try {
    const [model, metadata] = await Promise.all([
      tf.loadLayersModel(MODEL_URL),
      loadMetadata(),
    ]);

    state.model = model;
    state.labels = resolveLabels(metadata, model);
    state.imageSize = resolveImageSize(metadata, model);

    setModelBadge("Modelo carregado", true);
    setStatus(
      `Modelo carregado com sucesso. Tamanho de entrada: ${state.imageSize}x${state.imageSize}.`,
      "success"
    );
  } catch (error) {
    state.model = null;
    state.labels = [...FALLBACK_LABELS];
    state.imageSize = 224;
    setModelBadge("Modelo não carregado", false);
    setStatus(buildModelErrorMessage(error), "error");
  } finally {
    updateActionState();
  }
}

async function loadMetadata() {
  const response = await fetch(METADATA_URL, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(
      "Arquivo metadata.json não encontrado em modelo/. Exporte o modelo TensorFlow.js no Teachable Machine e coloque model.json, metadata.json e weights.bin em modelo/."
    );
  }

  return response.json();
}

function resolveLabels(metadata, model) {
  const metadataLabels = Array.isArray(metadata?.labels) ? metadata.labels : [];
  const cleanedLabels = metadataLabels
    .map((label) => normalizeLabel(label))
    .filter(Boolean);

  const outputCount = getOutputCount(model);

  if (cleanedLabels.length === outputCount) {
    return cleanedLabels;
  }

  if (outputCount === 2) {
    return [...FALLBACK_LABELS];
  }

  return Array.from({ length: outputCount }, (_, index) => `classe_${index + 1}`);
}

function resolveImageSize(metadata, model) {
  const metadataSize = Number(metadata?.imageSize);
  if (Number.isFinite(metadataSize) && metadataSize > 0) {
    return metadataSize;
  }

  const inputShape = Array.isArray(model?.inputs) && model.inputs[0]?.shape
    ? model.inputs[0].shape
    : [];
  const inferredSize = Number(inputShape[1]);
  return Number.isFinite(inferredSize) && inferredSize > 0 ? inferredSize : 224;
}

function getOutputCount(model) {
  const outputShape = Array.isArray(model?.outputs) && model.outputs[0]?.shape
    ? model.outputs[0].shape
    : [];
  const outputCount = Number(outputShape[outputShape.length - 1]);
  return Number.isFinite(outputCount) && outputCount > 0 ? outputCount : FALLBACK_LABELS.length;
}

function normalizeLabel(label) {
  if (typeof label !== "string") {
    return "";
  }

  const cleaned = label
    .replace(/^\d+\s+/, "")
    .trim()
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");

  if (cleaned === "o" || cleaned === "organic" || cleaned === "organico") {
    return "organic";
  }

  if (cleaned === "r" || cleaned === "recyclable" || cleaned === "reciclavel") {
    return "recyclable";
  }

  return cleaned;
}

function handleImageSelection(event) {
  const [file] = event.target.files || [];

  if (!file) {
    state.imageSelected = false;
    clearPreview();
    resetResults();
    setStatus("Nenhuma imagem selecionada.", "info");
    updateActionState();
    return;
  }

  const previewUrl = URL.createObjectURL(file);
  elements.previewImage.src = previewUrl;
  elements.previewImage.style.display = "block";
  elements.previewPlaceholder.style.display = "none";
  state.imageSelected = true;

  elements.previewImage.onload = () => {
    URL.revokeObjectURL(previewUrl);
    if (state.model) {
      classifySelectedImage();
    } else {
      setStatus(
        "Imagem carregada. Agora coloque os arquivos do modelo em modelo/ e clique em Recarregar modelo.",
        "info"
      );
    }
  };

  resetResults();
  updateActionState();
}

async function classifySelectedImage() {
  if (!state.model) {
    setStatus(
      "Modelo indisponível. Coloque os arquivos exportados do Teachable Machine em modelo/ e recarregue o modelo.",
      "error"
    );
    return;
  }

  if (!state.imageSelected || !elements.previewImage.src) {
    setStatus("Selecione uma imagem antes de classificar.", "error");
    return;
  }

  setStatus("Classificando imagem...", "info");
  elements.predictButton.disabled = true;

  try {
    const probabilities = await predictImage(elements.previewImage);
    renderResults(probabilities);
    setStatus("Classificação concluída com sucesso.", "success");
  } catch (error) {
    setStatus(`Falha ao classificar a imagem: ${error.message}`, "error");
  } finally {
    updateActionState();
  }
}

async function predictImage(imageElement) {
  const output = tf.tidy(() => {
    const imageTensor = tf.browser.fromPixels(imageElement).toFloat();
    const resized = tf.image.resizeBilinear(imageTensor, [state.imageSize, state.imageSize], true);
    const normalized = resized.div(127.5).sub(1);
    const batched = normalized.expandDims(0);
    return state.model.predict(batched);
  });

  const values = Array.from(await output.data());
  output.dispose();

  return values
    .map((value, index) => ({
      label: state.labels[index] || `classe_${index + 1}`,
      probability: Number(value),
    }))
    .sort((first, second) => second.probability - first.probability);
}

function renderResults(probabilities) {
  if (!probabilities.length) {
    resetResults();
    return;
  }

  const bestPrediction = probabilities[0];
  elements.predictedClass.textContent = bestPrediction.label;
  elements.predictedConfidence.textContent = formatProbability(bestPrediction.probability);
  elements.probabilityList.innerHTML = probabilities
    .map(
      ({ label, probability }) => `
        <li class="probability-item">
          <span class="probability-label">${label}</span>
          <strong>${formatProbability(probability)}</strong>
          <div class="probability-bar" aria-hidden="true">
            <div class="probability-fill" style="width: ${Math.max(0, Math.min(probability * 100, 100)).toFixed(2)}%"></div>
          </div>
        </li>
      `
    )
    .join("");
}

function resetResults() {
  elements.predictedClass.textContent = state.model ? "Aguardando classificação" : "Aguardando modelo";
  elements.predictedConfidence.textContent = "--";
  elements.probabilityList.innerHTML =
    '<li class="probability-empty">As probabilidades aparecerão aqui após a classificação.</li>';
}

function clearPreview() {
  elements.previewImage.removeAttribute("src");
  elements.previewImage.style.display = "none";
  elements.previewPlaceholder.style.display = "block";
}

function updateActionState(forceDisabled = false) {
  const canPredict = Boolean(state.model && state.imageSelected);
  elements.predictButton.disabled = forceDisabled || !canPredict;
}

function setStatus(message, type = "info") {
  elements.statusMessage.textContent = message;
  elements.statusMessage.className = `status-message ${type}`.trim();
}

function setModelBadge(message, isReady) {
  elements.modelBadge.textContent = message;
  elements.modelBadge.className = isReady ? "badge badge-ready" : "badge badge-warn";
}

function formatProbability(probability) {
  return `${(probability * 100).toFixed(2)}%`;
}

function buildModelErrorMessage(error) {
  const message = error instanceof Error ? error.message : String(error);
  return `${message} Caminhos esperados: modelo/model.json, modelo/metadata.json e modelo/weights.bin.`;
}
