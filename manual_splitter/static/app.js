(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const fileInput = $("#fileInput");
  const canvas = $("#editorCanvas");
  const ctx = canvas.getContext("2d", { alpha: false });
  const rowsInput = $("#rowsInput");
  const columnsInput = $("#columnsInput");
  const exportButton = $("#exportButton");
  const resetButton = $("#resetButton");
  const nudgeBack = $("#nudgeBack");
  const nudgeForward = $("#nudgeForward");
  const deleteBoxButton = $("#deleteBox");
  const clearBoxesButton = $("#clearBoxes");
  const cropPreview = $("#cropPreview");
  const emptyState = $("#emptyState");
  const canvasViewport = $("#canvasViewport");
  const exportResult = $("#exportResult");
  const emotionEnabled = $("#emotionEnabled");
  const analyzeEmotionsButton = $("#analyzeEmotions");
  const confirmAllButton = $("#confirmAll");
  const previewSizeInput = $("#previewSize");
  const previewSizeValue = $("#previewSizeValue");

  const state = {
    mode: "grid",
    file: null,
    image: null,
    objectUrl: null,
    xLines: equalLines(3),
    yLines: equalLines(3),
    selectedLine: null,
    draggingLine: null,
    boxes: [],
    selectedBox: -1,
    boxInteraction: null,
    draftBox: null,
    previewTimer: null,
    emotionGroups: {},
    reviews: [],
    classifying: false,
    previewSize: 240,
  };

  function equalLines(count) {
    return Array.from({ length: count + 1 }, (_, index) => index / count);
  }

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function clampCount(value) {
    const parsed = Number.parseInt(value, 10);
    return Math.min(40, Math.max(1, Number.isFinite(parsed) ? parsed : 1));
  }

  function initializeIcons() {
    if (window.lucide) window.lucide.createIcons();
  }

  function previewSizeFromInput(value) {
    const parsed = Number.parseInt(value, 10);
    return clamp(Number.isFinite(parsed) ? parsed : 240, 160, 340);
  }

  function applyPreviewSize(size, render = false) {
    state.previewSize = previewSizeFromInput(size);
    const cardWidth = Math.round(state.previewSize * 1.34);
    const cardHeight = state.previewSize + 170;
    const stripHeight = clamp(state.previewSize + 318, 460, 700);
    document.documentElement.style.setProperty("--crop-image-height", `${state.previewSize}px`);
    document.documentElement.style.setProperty("--crop-card-width", `${cardWidth}px`);
    document.documentElement.style.setProperty("--crop-card-height", `${cardHeight}px`);
    document.documentElement.style.setProperty("--crop-strip-height", `${stripHeight}px`);
    if (previewSizeInput) previewSizeInput.value = String(state.previewSize);
    if (previewSizeValue) previewSizeValue.textContent = String(state.previewSize);
    window.localStorage.setItem("manualSplitter.previewSize", String(state.previewSize));
    if (render) renderCropPreview();
  }

  function showToast(message, error = false) {
    const toast = $("#toast");
    toast.textContent = message;
    toast.classList.toggle("error", error);
    toast.hidden = false;
    window.clearTimeout(showToast.timer);
    showToast.timer = window.setTimeout(() => { toast.hidden = true; }, 3200);
  }

  function setStatus(message) {
    $("#statusText").textContent = message;
  }

  async function loadEmotionOptions() {
    try {
      const response = await fetch("/api/emotions");
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "无法读取情绪标签。");
      state.emotionGroups = result.groups || {};
      const datalist = $("#emotionOptions");
      datalist.replaceChildren();
      Object.entries(state.emotionGroups).forEach(([group, labels]) => {
        labels.forEach((label) => {
          const option = document.createElement("option");
          option.value = label;
          option.label = group;
          datalist.append(option);
        });
      });
    } catch (error) {
      showToast(error.message, true);
    }
  }

  function cropCount() {
    if (state.mode === "boxes") return state.boxes.length;
    return clampCount(rowsInput.value) * clampCount(columnsInput.value);
  }

  function emptyReview(id) {
    return {
      id, predicted_label: "", confidence: null, candidates: [], label: "", confirmed: false,
    };
  }

  function ensureReviews() {
    const count = cropCount();
    if (state.reviews.length !== count) {
      state.reviews = Array.from({ length: count }, (_, index) => emptyReview(index + 1));
    }
  }

  function invalidateReviews(render = false) {
    state.reviews = Array.from({ length: cropCount() }, (_, index) => emptyReview(index + 1));
    exportResult.hidden = true;
    if (render) renderCropPreview();
    updateSummary();
  }

  function confirmedCount() {
    return state.reviews.filter((review) => review.confirmed && review.label.trim()).length;
  }

  function updateSummary() {
    const count = cropCount();
    ensureReviews();
    const confirmed = confirmedCount();
    $("#cropCount").textContent = String(count);
    $("#previewCount").textContent = state.image ? `${count} 张` : "0 张";
    $("#emotionConfirmed").textContent = `${confirmed} / ${count}`;
    analyzeEmotionsButton.disabled = !state.image || count === 0 || state.classifying;
    confirmAllButton.disabled = !state.image
      || count === 0
      || confirmed === count
      || !state.reviews.every((review) => review.label.trim());
    exportButton.disabled = !state.image || count === 0 || (emotionEnabled.checked && confirmed !== count);
    exportButton.querySelector("span").textContent = emotionEnabled.checked ? "确认并分类导出" : "导出文件夹";
    if (!state.image) $("#emotionStatus").textContent = "等待切割图片";
    else if (!emotionEnabled.checked) $("#emotionStatus").textContent = "情绪分类已关闭";
    else if (confirmed === count && count > 0) $("#emotionStatus").textContent = "全部已人工确认";
    else if (state.reviews.some((review) => review.predicted_label)) $("#emotionStatus").textContent = "请逐张检查并确认";
    else $("#emotionStatus").textContent = "尚未识别";
  }

  function setMode(mode) {
    if (!['grid', 'boxes'].includes(mode)) return;
    state.mode = mode;
    state.draggingLine = null;
    state.boxInteraction = null;
    state.draftBox = null;
    invalidateReviews();
    $$("[data-mode]").forEach((button) => {
      button.setAttribute("aria-selected", String(button.dataset.mode === mode));
    });
    $("#gridControls").hidden = mode !== "grid";
    $("#lineControls").hidden = mode !== "grid";
    $("#boxControls").hidden = mode !== "boxes";
    exportResult.hidden = true;
    canvas.style.cursor = "crosshair";
    draw();
    updateSelectionReadout();
    queueCropPreview();
    updateSummary();
    setStatus(mode === "grid" ? "规则网格模式" : "自由框选模式");
  }

  function loadFile(file) {
    if (!file) return;
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => {
      state.file = file;
      state.image = image;
      state.selectedLine = null;
      state.selectedBox = -1;
      state.boxes = [];
      state.xLines = equalLines(clampCount(columnsInput.value));
      state.yLines = equalLines(clampCount(rowsInput.value));
      invalidateReviews();
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      emptyState.hidden = true;
      canvasViewport.hidden = false;
      resetButton.disabled = false;
      $("#fileMeta").textContent = `${file.name} · ${image.naturalWidth} × ${image.naturalHeight}`;
      exportResult.hidden = true;
      draw();
      queueCropPreview();
      updateSelectionReadout();
      updateSummary();
      requestAnimationFrame(updateZoom);
      setStatus(state.mode === "grid" ? "网格可编辑" : "可以开始框选");
    };
    image.onerror = () => showToast("无法读取这张图片。", true);
    image.src = state.objectUrl;
  }

  function linePixels(lines, size) {
    return lines.map((value) => value * size);
  }

  function boxPixels(box) {
    return {
      x0: box.x0 * canvas.width,
      y0: box.y0 * canvas.height,
      x1: box.x1 * canvas.width,
      y1: box.y1 * canvas.height,
    };
  }

  function screenSizeInImage(pixels) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: pixels * canvas.width / Math.max(1, rect.width),
      y: pixels * canvas.height / Math.max(1, rect.height),
    };
  }

  function drawGrid(width, height, thickness) {
    const xs = linePixels(state.xLines, width);
    const ys = linePixels(state.yLines, height);
    ctx.strokeStyle = "#ed111c";
    ctx.fillStyle = "#ed111c";
    ctx.lineWidth = thickness;
    ctx.font = `700 ${Math.max(14, Math.min(width, height) / 45)}px "Segoe UI", sans-serif`;
    ctx.textBaseline = "top";

    for (const x of xs) {
      const px = clamp(x, thickness / 2, width - thickness / 2);
      ctx.beginPath();
      ctx.moveTo(px, ys[0]);
      ctx.lineTo(px, ys[ys.length - 1]);
      ctx.stroke();
    }
    for (const y of ys) {
      const py = clamp(y, thickness / 2, height - thickness / 2);
      ctx.beginPath();
      ctx.moveTo(xs[0], py);
      ctx.lineTo(xs[xs.length - 1], py);
      ctx.stroke();
    }

    let number = 1;
    for (let row = 0; row < ys.length - 1; row += 1) {
      for (let column = 0; column < xs.length - 1; column += 1) {
        ctx.fillText(String(number), xs[column] + 7, ys[row] + 5);
        number += 1;
      }
    }

    if (state.selectedLine) {
      ctx.strokeStyle = "#ffd43b";
      ctx.lineWidth = Math.max(thickness * 2.4, 4);
      ctx.setLineDash([Math.max(8, thickness * 3), Math.max(6, thickness * 2)]);
      if (state.selectedLine.axis === "x") {
        const x = xs[state.selectedLine.index];
        ctx.beginPath(); ctx.moveTo(x, ys[0]); ctx.lineTo(x, ys[ys.length - 1]); ctx.stroke();
      } else {
        const y = ys[state.selectedLine.index];
        ctx.beginPath(); ctx.moveTo(xs[0], y); ctx.lineTo(xs[xs.length - 1], y); ctx.stroke();
      }
    }
  }

  function handlePoints(box) {
    const xMid = (box.x0 + box.x1) / 2;
    const yMid = (box.y0 + box.y1) / 2;
    return {
      nw: [box.x0, box.y0], n: [xMid, box.y0], ne: [box.x1, box.y0],
      e: [box.x1, yMid], se: [box.x1, box.y1], s: [xMid, box.y1],
      sw: [box.x0, box.y1], w: [box.x0, yMid],
    };
  }

  function drawOneBox(box, index, selected, draft = false) {
    const pixels = boxPixels(box);
    const width = pixels.x1 - pixels.x0;
    const height = pixels.y1 - pixels.y0;
    const thickness = Math.max(2, Math.min(canvas.width, canvas.height) / 500);
    ctx.strokeStyle = selected ? "#ffd43b" : "#ed111c";
    ctx.fillStyle = selected ? "#ffd43b" : "#ed111c";
    ctx.lineWidth = selected ? Math.max(4, thickness * 2) : thickness;
    ctx.setLineDash(selected || draft ? [Math.max(8, thickness * 3), Math.max(6, thickness * 2)] : []);
    ctx.strokeRect(pixels.x0, pixels.y0, width, height);

    if (!draft) {
      ctx.setLineDash([]);
      ctx.font = `700 ${Math.max(14, Math.min(canvas.width, canvas.height) / 45)}px "Segoe UI", sans-serif`;
      ctx.textBaseline = "top";
      ctx.fillText(String(index + 1), pixels.x0 + 7, pixels.y0 + 5);
    }

    if (selected && !draft) {
      const handleSize = screenSizeInImage(10);
      const points = handlePoints(pixels);
      ctx.fillStyle = "#ffd43b";
      ctx.strokeStyle = "#6b5600";
      ctx.lineWidth = Math.max(1, thickness / 2);
      for (const [x, y] of Object.values(points)) {
        ctx.beginPath();
        ctx.rect(x - handleSize.x / 2, y - handleSize.y / 2, handleSize.x, handleSize.y);
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  function drawBoxes() {
    state.boxes.forEach((box, index) => drawOneBox(box, index, index === state.selectedBox));
    if (state.draftBox) drawOneBox(state.draftBox, -1, false, true);
  }

  function draw() {
    if (!state.image) return;
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(state.image, 0, 0, width, height);
    ctx.save();
    const thickness = Math.max(2, Math.min(width, height) / 500);
    if (state.mode === "grid") drawGrid(width, height, thickness);
    else drawBoxes();
    ctx.restore();
  }

  function pointerPosition(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: clamp((event.clientX - rect.left) * canvas.width / rect.width, 0, canvas.width),
      y: clamp((event.clientY - rect.top) * canvas.height / rect.height, 0, canvas.height),
      scaleX: canvas.width / rect.width,
      scaleY: canvas.height / rect.height,
    };
  }

  function normalizedPosition(position) {
    return { x: position.x / canvas.width, y: position.y / canvas.height };
  }

  function findNearestLine(position) {
    const xs = linePixels(state.xLines, canvas.width);
    const ys = linePixels(state.yLines, canvas.height);
    let best = null;
    xs.forEach((x, index) => {
      const distance = Math.abs(position.x - x) / position.scaleX;
      if (distance <= 12 && (!best || distance < best.distance)) best = { axis: "x", index, distance };
    });
    ys.forEach((y, index) => {
      const distance = Math.abs(position.y - y) / position.scaleY;
      if (distance <= 12 && (!best || distance < best.distance)) best = { axis: "y", index, distance };
    });
    return best;
  }

  function moveSelectedLine(normalizedValue) {
    const selected = state.draggingLine || state.selectedLine;
    if (!selected || !state.image) return;
    const lines = selected.axis === "x" ? state.xLines : state.yLines;
    const size = selected.axis === "x" ? canvas.width : canvas.height;
    const minimumGap = Math.max(2 / size, 0.001);
    const low = selected.index === 0 ? 0 : lines[selected.index - 1] + minimumGap;
    const high = selected.index === lines.length - 1 ? 1 : lines[selected.index + 1] - minimumGap;
    lines[selected.index] = clamp(normalizedValue, low, high);
    state.selectedLine = { axis: selected.axis, index: selected.index };
    invalidateReviews();
    draw();
    updateSelectionReadout();
    queueCropPreview();
  }

  function findBox(position) {
    for (let index = state.boxes.length - 1; index >= 0; index -= 1) {
      const box = boxPixels(state.boxes[index]);
      if (position.x >= box.x0 && position.x <= box.x1 && position.y >= box.y0 && position.y <= box.y1) {
        return index;
      }
    }
    return -1;
  }

  function findHandle(position) {
    if (state.selectedBox < 0) return null;
    const points = handlePoints(boxPixels(state.boxes[state.selectedBox]));
    for (const [handle, [x, y]] of Object.entries(points)) {
      if (Math.abs(position.x - x) / position.scaleX <= 11 && Math.abs(position.y - y) / position.scaleY <= 11) {
        return handle;
      }
    }
    return null;
  }

  function cursorForHandle(handle) {
    return {
      n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize",
      nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize",
    }[handle] || "crosshair";
  }

  function normalizedBox(start, end) {
    return {
      x0: Math.min(start.x, end.x),
      y0: Math.min(start.y, end.y),
      x1: Math.max(start.x, end.x),
      y1: Math.max(start.y, end.y),
    };
  }

  function updateBoxInteraction(position) {
    const interaction = state.boxInteraction;
    if (!interaction) return;
    const point = normalizedPosition(position);
    if (interaction.kind === "draw") {
      state.draftBox = normalizedBox(interaction.start, point);
    } else if (interaction.kind === "move") {
      const width = interaction.original.x1 - interaction.original.x0;
      const height = interaction.original.y1 - interaction.original.y0;
      const x0 = clamp(interaction.original.x0 + point.x - interaction.start.x, 0, 1 - width);
      const y0 = clamp(interaction.original.y0 + point.y - interaction.start.y, 0, 1 - height);
      state.boxes[state.selectedBox] = { x0, y0, x1: x0 + width, y1: y0 + height };
    } else if (interaction.kind === "resize") {
      const next = { ...interaction.original };
      const minX = Math.max(4 / canvas.width, 0.001);
      const minY = Math.max(4 / canvas.height, 0.001);
      if (interaction.handle.includes("w")) next.x0 = clamp(point.x, 0, next.x1 - minX);
      if (interaction.handle.includes("e")) next.x1 = clamp(point.x, next.x0 + minX, 1);
      if (interaction.handle.includes("n")) next.y0 = clamp(point.y, 0, next.y1 - minY);
      if (interaction.handle.includes("s")) next.y1 = clamp(point.y, next.y0 + minY, 1);
      state.boxes[state.selectedBox] = next;
    }
    invalidateReviews();
    draw();
    updateSelectionReadout();
    queueCropPreview();
  }

  function updateSelectionReadout() {
    if (state.mode === "grid") {
      const selected = state.selectedLine;
      if (!selected || !state.image) {
        $("#selectedAxis").textContent = "未选择";
        $("#selectedPosition").textContent = "--";
        nudgeBack.disabled = true;
        nudgeForward.disabled = true;
      } else {
        const lines = selected.axis === "x" ? state.xLines : state.yLines;
        const size = selected.axis === "x" ? canvas.width : canvas.height;
        $("#selectedAxis").textContent = selected.axis === "x" ? `纵线 ${selected.index + 1}` : `横线 ${selected.index + 1}`;
        $("#selectedPosition").textContent = `${Math.round(lines[selected.index] * size)} px`;
        nudgeBack.disabled = false;
        nudgeForward.disabled = false;
      }
      return;
    }

    const box = state.selectedBox >= 0 ? state.boxes[state.selectedBox] : null;
    if (!box || !state.image) {
      $("#boxNumber").textContent = "--";
      $("#boxPosition").textContent = "--";
      $("#boxSize").textContent = "--";
      deleteBoxButton.disabled = true;
    } else {
      const pixels = boxPixels(box);
      $("#boxNumber").textContent = String(state.selectedBox + 1);
      $("#boxPosition").textContent = `${Math.round(pixels.x0)}, ${Math.round(pixels.y0)}`;
      $("#boxSize").textContent = `${Math.round(pixels.x1 - pixels.x0)} × ${Math.round(pixels.y1 - pixels.y0)} px`;
      deleteBoxButton.disabled = false;
    }
    clearBoxesButton.disabled = state.boxes.length === 0;
  }

  function cropRegions() {
    if (!state.image) return [];
    if (state.mode === "boxes") {
      return state.boxes.map((box) => {
        const pixels = boxPixels(box);
        const x0 = clamp(Math.round(pixels.x0), 0, canvas.width - 1);
        const y0 = clamp(Math.round(pixels.y0), 0, canvas.height - 1);
        const x1 = clamp(Math.round(pixels.x1), x0 + 1, canvas.width);
        const y1 = clamp(Math.round(pixels.y1), y0 + 1, canvas.height);
        return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
      });
    }
    const xs = linePixels(state.xLines, canvas.width).map(Math.round);
    const ys = linePixels(state.yLines, canvas.height).map(Math.round);
    const regions = [];
    for (let row = 0; row < ys.length - 1; row += 1) {
      for (let column = 0; column < xs.length - 1; column += 1) {
        regions.push({
          x: xs[column], y: ys[row],
          width: Math.max(1, xs[column + 1] - xs[column]),
          height: Math.max(1, ys[row + 1] - ys[row]),
        });
      }
    }
    return regions;
  }

  function queueCropPreview() {
    window.clearTimeout(state.previewTimer);
    state.previewTimer = window.setTimeout(renderCropPreview, 90);
  }

  function renderCropPreview() {
    cropPreview.replaceChildren();
    const regions = cropRegions();
    if (!state.image || regions.length === 0) {
      const empty = document.createElement("div");
      empty.className = "preview-empty";
      empty.textContent = "暂无预览";
      cropPreview.append(empty);
      return;
    }
    ensureReviews();
    cropPreview.classList.toggle("classification-off", !emotionEnabled.checked);
    regions.forEach((region, index) => {
      const item = document.createElement("div");
      item.className = "crop-item";
      const imageWrap = document.createElement("div");
      imageWrap.className = "crop-image";
      const previewCanvas = document.createElement("canvas");
      const maxSize = state.previewSize;
      const scale = Math.min(maxSize / region.width, maxSize / region.height);
      previewCanvas.width = Math.max(1, Math.round(region.width * scale));
      previewCanvas.height = Math.max(1, Math.round(region.height * scale));
      previewCanvas.getContext("2d").drawImage(
        state.image, region.x, region.y, region.width, region.height,
        0, 0, previewCanvas.width, previewCanvas.height,
      );
      const number = document.createElement("span");
      number.className = "crop-number";
      number.textContent = String(index + 1);
      imageWrap.append(previewCanvas, number);
      item.append(imageWrap);

      if (emotionEnabled.checked) {
        const review = state.reviews[index];
        const controls = document.createElement("div");
        controls.className = "emotion-card-controls";

        const suggestion = document.createElement("div");
        suggestion.className = "model-suggestion";
        suggestion.textContent = review.predicted_label
          ? `AI：${review.predicted_label} · ${Math.round(review.confidence * 100)}%`
          : "AI：等待识别";

        const candidates = document.createElement("div");
        candidates.className = "candidate-list";
        review.candidates.forEach((candidate) => {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = candidate.label;
          button.title = `模型置信度 ${Math.round(candidate.confidence * 100)}%`;
          button.classList.toggle("selected", review.label === candidate.label);
          button.addEventListener("click", () => {
            review.label = candidate.label;
            review.confirmed = false;
            renderCropPreview();
            updateSummary();
          });
          candidates.append(button);
        });

        const editRow = document.createElement("div");
        editRow.className = "emotion-edit-row";
        const input = document.createElement("input");
        input.type = "text";
        input.maxLength = 30;
        input.setAttribute("list", "emotionOptions");
        input.setAttribute("aria-label", `第 ${index + 1} 张图片的情绪`);
        input.placeholder = "选择或输入情绪";
        input.value = review.label;
        input.addEventListener("input", () => {
          review.label = input.value.trim();
          review.confirmed = false;
          confirm.textContent = "确认";
          confirm.classList.remove("confirmed");
          updateSummary();
        });
        const confirm = document.createElement("button");
        confirm.type = "button";
        confirm.className = `confirm-emotion${review.confirmed ? " confirmed" : ""}`;
        confirm.textContent = review.confirmed ? "已确认" : "确认";
        confirm.addEventListener("click", () => {
          review.label = input.value.trim();
          if (!review.label) {
            showToast(`请先填写第 ${index + 1} 张图片的情绪`, true);
            input.focus();
            return;
          }
          review.confirmed = true;
          renderCropPreview();
          updateSummary();
        });
        editRow.append(input, confirm);
        controls.append(suggestion, candidates, editRow);
        item.append(controls);
      }
      cropPreview.append(item);
    });
  }

  function appendSplitForm(form) {
    form.append("image", state.file, state.file.name);
    form.append("mode", state.mode);
    if (state.mode === "grid") {
      form.append("rows", rowsInput.value);
      form.append("columns", columnsInput.value);
      form.append("x_lines", JSON.stringify(state.xLines));
      form.append("y_lines", JSON.stringify(state.yLines));
    } else {
      form.append("boxes", JSON.stringify(state.boxes));
    }
  }

  async function analyzeEmotions() {
    if (!state.file || !state.image || cropCount() === 0 || state.classifying) return;
    state.classifying = true;
    analyzeEmotionsButton.classList.add("busy");
    updateSummary();
    setStatus("正在识别情绪，首次加载模型可能需要一些时间...");
    $("#emotionStatus").textContent = "模型识别中...";
    const form = new FormData();
    appendSplitForm(form);
    try {
      const response = await fetch("/api/classify", { method: "POST", body: form });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "情绪识别失败。");
      if (result.results.length !== cropCount()) throw new Error("模型返回数量与切图数量不一致。");
      state.reviews = result.results.map((prediction) => ({
        id: prediction.id,
        predicted_label: prediction.label,
        confidence: prediction.confidence,
        candidates: prediction.candidates || [],
        label: prediction.label,
        confirmed: false,
      }));
      renderCropPreview();
      showToast(`已识别 ${result.count} 张，请人工检查后确认`);
      setStatus(`情绪识别完成 · ${result.device}`);
    } catch (error) {
      showToast(`${error.message} 仍可手动填写情绪。`, true);
      setStatus("模型识别失败，可手动标记");
      renderCropPreview();
    } finally {
      state.classifying = false;
      analyzeEmotionsButton.classList.remove("busy");
      updateSummary();
    }
  }

  function confirmAllReviews() {
    ensureReviews();
    const missingIndex = state.reviews.findIndex((review) => !review.label.trim());
    if (missingIndex >= 0) {
      showToast(`请先填写第 ${missingIndex + 1} 张图片的情绪`, true);
      return;
    }
    state.reviews.forEach((review) => { review.confirmed = true; });
    renderCropPreview();
    updateSummary();
    showToast(`已按当前标签一键确认 ${state.reviews.length} 张图片`);
  }

  function resetGrid() {
    state.xLines = equalLines(clampCount(columnsInput.value));
    state.yLines = equalLines(clampCount(rowsInput.value));
    state.selectedLine = null;
    invalidateReviews();
    draw();
    updateSelectionReadout();
    queueCropPreview();
    setStatus("已恢复等分网格");
  }

  function changeCount(axis, value) {
    const count = clampCount(value);
    if (axis === "rows") {
      rowsInput.value = String(count);
      state.yLines = equalLines(count);
    } else {
      columnsInput.value = String(count);
      state.xLines = equalLines(count);
    }
    state.selectedLine = null;
    invalidateReviews();
    draw();
    updateSelectionReadout();
    queueCropPreview();
    updateSummary();
    exportResult.hidden = true;
  }

  function deleteSelectedBox() {
    if (state.selectedBox < 0) return;
    state.boxes.splice(state.selectedBox, 1);
    state.selectedBox = Math.min(state.selectedBox, state.boxes.length - 1);
    invalidateReviews();
    draw();
    updateSelectionReadout();
    queueCropPreview();
    updateSummary();
    exportResult.hidden = true;
    setStatus("已删除选框");
  }

  function clearBoxes() {
    if (state.boxes.length === 0) return;
    state.boxes = [];
    state.selectedBox = -1;
    state.draftBox = null;
    invalidateReviews();
    draw();
    updateSelectionReadout();
    queueCropPreview();
    updateSummary();
    exportResult.hidden = true;
    setStatus("已清空全部选框");
  }

  async function exportCrops() {
    if (!state.file || !state.image || cropCount() === 0) return;
    ensureReviews();
    if (emotionEnabled.checked && confirmedCount() !== cropCount()) {
      showToast("请先检查并确认每一张小图的情绪。", true);
      return;
    }
    exportButton.disabled = true;
    exportButton.classList.add("busy");
    setStatus("正在导出...");
    const form = new FormData();
    appendSplitForm(form);
    form.append("emotion_enabled", String(emotionEnabled.checked));
    if (emotionEnabled.checked) form.append("emotion_reviews", JSON.stringify(state.reviews));
    try {
      const response = await fetch("/api/export", { method: "POST", body: form });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "导出失败。");
      $("#outputPath").textContent = result.output_dir;
      $("#previewLink").href = result.preview_url;
      $("#zipLink").href = result.zip_url;
      exportResult.hidden = false;
      initializeIcons();
      showToast(result.classified
        ? `已导出并按情绪归档 ${result.emotion_count} 张小图`
        : `已导出 ${result.count} 张小图`);
      setStatus("导出完成");
    } catch (error) {
      showToast(error.message, true);
      setStatus("导出失败");
    } finally {
      exportButton.classList.remove("busy");
      updateSummary();
    }
  }

  function updateZoom() {
    if (!state.image || canvasViewport.hidden) {
      $("#zoomText").textContent = "--";
      return;
    }
    const rect = canvas.getBoundingClientRect();
    $("#zoomText").textContent = `${Math.round(rect.width / canvas.width * 100)}%`;
  }

  function beginGridInteraction(event, position) {
    const nearest = findNearestLine(position);
    if (!nearest) {
      state.selectedLine = null;
      updateSelectionReadout();
      draw();
      return;
    }
    state.draggingLine = { axis: nearest.axis, index: nearest.index };
    state.selectedLine = { axis: nearest.axis, index: nearest.index };
    canvas.className = nearest.axis === "x" ? "dragging-x" : "dragging-y";
    canvas.setPointerCapture(event.pointerId);
    updateSelectionReadout();
    draw();
  }

  function beginBoxInteraction(event, position) {
    const point = normalizedPosition(position);
    const handle = findHandle(position);
    if (handle) {
      state.boxInteraction = {
        kind: "resize", handle, start: point,
        original: { ...state.boxes[state.selectedBox] },
      };
      canvas.style.cursor = cursorForHandle(handle);
    } else {
      const boxIndex = findBox(position);
      if (boxIndex >= 0) {
        state.selectedBox = boxIndex;
        state.boxInteraction = {
          kind: "move", start: point,
          original: { ...state.boxes[boxIndex] },
        };
        canvas.style.cursor = "move";
      } else {
        state.selectedBox = -1;
        state.draftBox = { x0: point.x, y0: point.y, x1: point.x, y1: point.y };
        state.boxInteraction = { kind: "draw", start: point };
        canvas.style.cursor = "crosshair";
      }
    }
    canvas.setPointerCapture(event.pointerId);
    updateSelectionReadout();
    draw();
  }

  function pointerDown(event) {
    if (!state.image || event.button !== 0) return;
    event.preventDefault();
    const position = pointerPosition(event);
    if (state.mode === "grid") beginGridInteraction(event, position);
    else beginBoxInteraction(event, position);
  }

  function pointerMove(event) {
    if (!state.image) return;
    const position = pointerPosition(event);
    if (state.mode === "grid") {
      if (state.draggingLine) {
        const value = state.draggingLine.axis === "x" ? position.x / canvas.width : position.y / canvas.height;
        moveSelectedLine(value);
        setStatus("正在调整网格线");
        return;
      }
      const nearest = findNearestLine(position);
      canvas.style.cursor = nearest ? (nearest.axis === "x" ? "col-resize" : "row-resize") : "crosshair";
      return;
    }

    if (state.boxInteraction) {
      updateBoxInteraction(position);
      setStatus(state.boxInteraction.kind === "draw" ? "正在框选" : "正在调整选框");
      return;
    }
    const handle = findHandle(position);
    if (handle) canvas.style.cursor = cursorForHandle(handle);
    else canvas.style.cursor = findBox(position) >= 0 ? "move" : "crosshair";
  }

  function endPointer(event) {
    if (state.mode === "grid") {
      if (!state.draggingLine) return;
      state.draggingLine = null;
      canvas.className = "";
      canvas.style.cursor = "crosshair";
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
      setStatus("网格已更新");
      return;
    }

    const interaction = state.boxInteraction;
    if (!interaction) return;
    if (interaction.kind === "draw" && state.draftBox) {
      const pixels = boxPixels(state.draftBox);
      if (pixels.x1 - pixels.x0 >= 6 && pixels.y1 - pixels.y0 >= 6) {
        state.boxes.push(state.draftBox);
        state.selectedBox = state.boxes.length - 1;
        setStatus(`已添加选框 ${state.boxes.length}`);
      } else {
        setStatus("选框太小，已忽略");
      }
    } else {
      setStatus("选框已更新");
    }
    state.draftBox = null;
    state.boxInteraction = null;
    invalidateReviews();
    canvas.style.cursor = "crosshair";
    if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    draw();
    updateSelectionReadout();
    queueCropPreview();
    updateSummary();
    exportResult.hidden = true;
  }

  function nudgeLine(delta) {
    if (!state.selectedLine || !state.image) return;
    const lines = state.selectedLine.axis === "x" ? state.xLines : state.yLines;
    const size = state.selectedLine.axis === "x" ? canvas.width : canvas.height;
    moveSelectedLine(lines[state.selectedLine.index] + delta / size);
  }

  function nudgeBox(dx, dy) {
    if (state.selectedBox < 0 || !state.image) return;
    const box = state.boxes[state.selectedBox];
    const width = box.x1 - box.x0;
    const height = box.y1 - box.y0;
    const x0 = clamp(box.x0 + dx / canvas.width, 0, 1 - width);
    const y0 = clamp(box.y0 + dy / canvas.height, 0, 1 - height);
    state.boxes[state.selectedBox] = { x0, y0, x1: x0 + width, y1: y0 + height };
    invalidateReviews();
    draw();
    updateSelectionReadout();
    queueCropPreview();
    exportResult.hidden = true;
  }

  fileInput.addEventListener("change", () => loadFile(fileInput.files[0]));
  exportButton.addEventListener("click", exportCrops);
  resetButton.addEventListener("click", resetGrid);
  deleteBoxButton.addEventListener("click", deleteSelectedBox);
  clearBoxesButton.addEventListener("click", clearBoxes);
  analyzeEmotionsButton.addEventListener("click", analyzeEmotions);
  confirmAllButton.addEventListener("click", confirmAllReviews);
  previewSizeInput.addEventListener("input", () => applyPreviewSize(previewSizeInput.value, true));
  emotionEnabled.addEventListener("change", () => {
    renderCropPreview();
    updateSummary();
  });
  rowsInput.addEventListener("change", () => changeCount("rows", rowsInput.value));
  columnsInput.addEventListener("change", () => changeCount("columns", columnsInput.value));
  $$("[data-mode]").forEach((button) => button.addEventListener("click", () => setMode(button.dataset.mode)));
  $$("[data-step]").forEach((button) => {
    button.addEventListener("click", () => {
      const axis = button.dataset.step;
      const input = axis === "rows" ? rowsInput : columnsInput;
      changeCount(axis, clampCount(input.value) + Number(button.dataset.delta));
    });
  });

  canvas.addEventListener("pointerdown", pointerDown);
  canvas.addEventListener("pointermove", pointerMove);
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  nudgeBack.addEventListener("click", () => nudgeLine(-1));
  nudgeForward.addEventListener("click", () => nudgeLine(1));

  window.addEventListener("keydown", (event) => {
    if (["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (state.mode === "boxes") {
      if (["Delete", "Backspace"].includes(event.key) && state.selectedBox >= 0) {
        event.preventDefault();
        deleteSelectedBox();
      } else if (event.key === "ArrowLeft") { event.preventDefault(); nudgeBox(-1, 0); }
      else if (event.key === "ArrowRight") { event.preventDefault(); nudgeBox(1, 0); }
      else if (event.key === "ArrowUp") { event.preventDefault(); nudgeBox(0, -1); }
      else if (event.key === "ArrowDown") { event.preventDefault(); nudgeBox(0, 1); }
      return;
    }
    if (!state.selectedLine) return;
    if (["ArrowLeft", "ArrowUp"].includes(event.key)) { event.preventDefault(); nudgeLine(-1); }
    if (["ArrowRight", "ArrowDown"].includes(event.key)) { event.preventDefault(); nudgeLine(1); }
  });
  window.addEventListener("resize", () => { updateZoom(); draw(); });

  applyPreviewSize(window.localStorage.getItem("manualSplitter.previewSize") || previewSizeInput.value);
  initializeIcons();
  loadEmotionOptions();
  updateSummary();
  updateSelectionReadout();
})();
