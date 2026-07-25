const state = {
  dataset: null,
  selectedQuestionId: null,
  filterMode: "all",
};

const COLORS = {
  separated: "#cf7f8f",
  entangled: "#7b6ed6",
  tied: "#dfa96f",
  single_route: "#7aa6a3",
  same: "#7aa6a3",
  different: "#cf7f8f",
  gap: "#dfa96f",
  muted: "#8b7664",
};

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtNumber(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "N/A";
  }
  return Number(value).toFixed(digits);
}

function hexToRgba(hex, alpha) {
  const normalized = hex.replace("#", "");
  const full = normalized.length === 3
    ? normalized.split("").map((part) => part + part).join("")
    : normalized;
  const intValue = Number.parseInt(full, 16);
  const red = (intValue >> 16) & 255;
  const green = (intValue >> 8) & 255;
  const blue = intValue & 255;
  return `rgba(${red}, ${green}, ${blue}, ${alpha})`;
}

function questionLabel(question) {
  const gap = question.metrics.gap_midlate;
  const gapLabel = gap === null ? "single-route" : `gap=${fmtNumber(gap, 3)}`;
  return `${question.question_id} · ${gapLabel}`;
}

function getQuestionMap() {
  return new Map(state.dataset.questions.map((question) => [question.question_id, question]));
}

function getCaseMap() {
  return state.dataset.cases || {};
}

function getFilteredQuestions() {
  if (state.filterMode === "comparable") {
    return state.dataset.questions.filter((question) => question.has_different_route);
  }
  if (state.filterMode === "single") {
    return state.dataset.questions.filter((question) => !question.has_different_route);
  }
  return state.dataset.questions;
}

function getSelectedQuestion() {
  return getQuestionMap().get(state.selectedQuestionId) || state.dataset.questions[0];
}

function syncSelectionWithFilter() {
  const filtered = getFilteredQuestions();
  if (!filtered.length) {
    return;
  }
  if (!filtered.some((question) => question.question_id === state.selectedQuestionId)) {
    state.selectedQuestionId = filtered[0].question_id;
  }
}

function updateFilterSelect() {
  const filterSelect = document.getElementById("filter-select");
  if (filterSelect) {
    filterSelect.value = state.filterMode;
  }
}

function setQuestion(questionId) {
  if (state.filterMode !== "all") {
    const visible = getFilteredQuestions().some((question) => question.question_id === questionId);
    if (!visible) {
      state.filterMode = "all";
      updateFilterSelect();
    }
  }
  state.selectedQuestionId = questionId;
  const select = document.getElementById("question-select");
  if (select && select.value !== questionId) {
    select.value = questionId;
  }
  renderAll();
}

function attachToolbar() {
  const questionSelect = document.getElementById("question-select");
  questionSelect.innerHTML = state.dataset.questions
    .map((question) => `<option value="${question.question_id}">${questionLabel(question)}</option>`)
    .join("");
  questionSelect.value = state.selectedQuestionId;
  questionSelect.addEventListener("change", (event) => {
    setQuestion(event.target.value);
  });

  const filterSelect = document.getElementById("filter-select");
  filterSelect.addEventListener("change", (event) => {
    state.filterMode = event.target.value;
    syncSelectionWithFilter();
    renderAll();
  });

  const presetSelect = document.getElementById("preset-select");
  const presetGroups = [
    ["Story", state.dataset.presets.story],
    ["Top Positive Gap", state.dataset.presets.top_positive_gap],
    ["Top Negative Gap", state.dataset.presets.top_negative_gap],
    ["Single-Route Baselines", state.dataset.presets.single_route_baselines],
  ];
  presetSelect.innerHTML =
    `<option value="">Choose a preset</option>` +
    presetGroups
      .map(([label, items]) => {
        const options = items
          .map((item) => `<option value="${item.question_id}">${item.label}</option>`)
          .join("");
        return `<optgroup label="${label}">${options}</optgroup>`;
      })
      .join("");
  presetSelect.addEventListener("change", (event) => {
    if (event.target.value) {
      setQuestion(event.target.value);
    }
  });

  document.getElementById("reset-button").addEventListener("click", () => {
    const firstStory = state.dataset.story.steps[0];
    setQuestion(firstStory.question_id);
  });
}

function renderHero() {
  const metadata = state.dataset.metadata;
  document.getElementById("app-title").textContent = metadata.title;
  document.getElementById("app-subtitle").textContent = state.dataset.story.headline;
  document.getElementById("source-root").textContent = metadata.source_root;
  document.getElementById("question-count").textContent = `${metadata.question_count_with_curves} questions`;
}

function renderMetrics() {
  const summary = state.dataset.global.summary;
  const cards = [
    {
      title: "Comparable Multi-Path Questions",
      value: summary.global_stats.multi_question_count,
      note: "题目内至少存在 same-path 与 different-path 可比较 pair 的问题数。",
    },
    {
      title: "Different > Same Fraction",
      value: `${fmtNumber(summary.ordering_stats.different_route_gt_same_route_fraction * 100, 1)}%`,
      note: "在可比较题上，`Different Path > Same Path` 的成立占比。",
    },
    {
      title: "Mid-Late Global Gap",
      value: fmtNumber(summary.global_stats.gap_midlate_mean, 3),
      note: "跨题聚合后的中后段 separation margin 平均值。",
    },
    {
      title: "Correct Rollouts",
      value: summary.total_correct,
      note: "纳入 route 统计的全部正确 rollout 数量。",
    },
  ];
  document.getElementById("metrics-cards").innerHTML = cards
    .map(
      (card) => `
        <article class="metric-card">
          <h3>${card.title}</h3>
          <strong>${card.value}</strong>
          <p>${card.note}</p>
        </article>
      `,
    )
    .join("");
}

function renderStoryStrip() {
  const container = document.getElementById("story-strip");
  const activeId = state.selectedQuestionId;
  container.innerHTML = state.dataset.story.steps
    .map((step) => {
      const isActive = activeId === step.question_id;
      return `
        <article class="story-card ${isActive ? "is-active" : ""}" data-question-id="${step.question_id}">
          <span class="tag ${isActive ? "is-story-active" : ""}">${escapeHtml(step.question_id)}</span>
          <h3>${escapeHtml(step.title)}</h3>
          <p>${escapeHtml(step.summary)}</p>
          <p>${escapeHtml(step.why_it_matters)}</p>
        </article>
      `;
    })
    .join("");

  container.querySelectorAll(".story-card").forEach((node) => {
    node.addEventListener("click", () => {
      setQuestion(node.dataset.questionId);
    });
  });
}

function renderSelectionSummary() {
  const selected = getSelectedQuestion();
  const storyStep = state.dataset.story.steps.find((step) => step.question_id === selected.question_id);
  const bucketLabelMap = {
    separated: "Different Path generally above Same Path",
    entangled: "Same Path catches up or exceeds Different Path",
    tied: "Different and Same Path remain near-tied",
    single_route: "No different-path comparison for this question",
  };
  const bucketDescription = bucketLabelMap[selected.bucket] || selected.bucket;
  const stageCards = [
    ["Early", selected.metrics.gap_early],
    ["Middle", selected.metrics.gap_middle],
    ["Mid-Late", selected.metrics.gap_midlate],
    ["Late", selected.metrics.gap_late],
    ["Endpoint", selected.metrics.gap_endpoint],
  ];

  document.getElementById("selection-summary").innerHTML = `
    <article class="summary-card">
      <h3>${escapeHtml(selected.question_id)}</h3>
      <p>${escapeHtml(bucketDescription)}</p>
      <div class="summary-grid">
        <div class="summary-pill">
          <strong>Same-Path Pairs</strong>
          <span>${selected.same_route_pair_count}</span>
        </div>
        <div class="summary-pill">
          <strong>Different-Path Pairs</strong>
          <span>${selected.different_route_pair_count}</span>
        </div>
        <div class="summary-pill">
          <strong>Case Asset</strong>
          <span>${selected.has_case_asset ? "Yes" : "No"}</span>
        </div>
      </div>
    </article>
    <article class="summary-card">
      <h3>${escapeHtml(storyStep ? storyStep.title : "Exploration Mode")}</h3>
      <p>${escapeHtml(storyStep ? storyStep.summary : "当前是自由浏览状态；可从散点图、快速跳转和故事卡片切换问题。")}</p>
      <div class="summary-stage-grid">
        ${stageCards
          .map(([label, value]) => {
            const cls = value === null ? "" : value >= 0 ? "is-positive" : "is-negative";
            return `
              <div class="summary-stage ${cls}">
                <strong>${escapeHtml(label)}</strong>
                <span>${escapeHtml(fmtNumber(value, 3))}</span>
              </div>
            `;
          })
          .join("")}
      </div>
    </article>
  `;
}

function renderScatter() {
  const filtered = getFilteredQuestions();
  const categories = [
    ["single_route", "Single Route Baseline"],
    ["separated", "Different > Same"],
    ["entangled", "Same >= Different"],
    ["tied", "Tied"],
  ];
  const traces = categories
    .map(([bucket, label]) => {
      const rows = filtered.filter((question) => question.bucket === bucket);
      if (!rows.length) {
        return null;
      }
      return {
        type: "scatter",
        mode: "markers",
        name: label,
        x: rows.map((question) => question.metrics.same_route_midlate),
        y: rows.map((question) =>
          question.metrics.different_route_midlate !== null
            ? question.metrics.different_route_midlate
            : question.metrics.same_route_midlate,
        ),
        customdata: rows.map((question) => question.question_id),
        hovertemplate:
          "<b>%{customdata}</b><br>" +
          "same mid-late: %{x:.3f}<br>" +
          "different mid-late: %{y:.3f}<br>" +
          "<extra></extra>",
        marker: {
          size: rows.map((question) => 10 + Math.min(question.different_route_pair_count || question.same_route_pair_count, 22)),
          color: COLORS[bucket],
          line: {
            width: rows.map((question) => (question.question_id === state.selectedQuestionId ? 2.4 : 0.8)),
            color: rows.map((question) => (question.question_id === state.selectedQuestionId ? "#2f261f" : "rgba(47,38,31,0.25)")),
          },
          opacity: 0.9,
        },
      };
    })
    .filter(Boolean);

  const diagonal = {
    type: "scatter",
    mode: "lines",
    name: "Equality Line",
    x: [0, 0.42],
    y: [0, 0.42],
    line: { color: "rgba(118,99,84,0.6)", dash: "dot", width: 1.4 },
    hoverinfo: "skip",
  };

  const layout = {
    margin: { l: 56, r: 18, t: 26, b: 52 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(255,255,255,0.58)",
    xaxis: {
      title: "Same-Path Mid-Late Mean Distance",
      zeroline: false,
      gridcolor: "rgba(118,99,84,0.12)",
    },
    yaxis: {
      title: "Different-Path Mid-Late Mean Distance",
      zeroline: false,
      gridcolor: "rgba(118,99,84,0.12)",
    },
    legend: { orientation: "h", y: 1.14 },
  };

  Plotly.newPlot("overview-scatter", [diagonal, ...traces], layout, {
    displayModeBar: false,
    responsive: true,
  });

  const plot = document.getElementById("overview-scatter");
  plot.on("plotly_click", (event) => {
    const questionId = event.points?.[0]?.customdata;
    if (questionId) {
      setQuestion(questionId);
    }
  });
}

function makeBandTrace(panelSeries) {
  if (!panelSeries.band) {
    return [];
  }
  return [
    {
      x: panelSeries.x,
      y: panelSeries.band.lower,
      mode: "lines",
      line: { color: "rgba(0,0,0,0)", width: 0 },
      hoverinfo: "skip",
      showlegend: false,
    },
    {
      x: panelSeries.x,
      y: panelSeries.band.upper,
      mode: "lines",
      line: { color: "rgba(0,0,0,0)", width: 0 },
      fill: "tonexty",
      fillcolor: hexToRgba(panelSeries.color || COLORS.muted, panelSeries.band.alpha || 0.14),
      hoverinfo: "skip",
      showlegend: false,
    },
  ];
}

function renderGlobalCurve() {
  const selected = getSelectedQuestion();
  const panel = state.dataset.global.question_avg_curve.panel;
  const sameSeries = panel.series[0];
  const differentSeries = panel.series[1];

  const traces = [
    ...makeBandTrace({ ...sameSeries, x: panel.x }),
    ...makeBandTrace({ ...differentSeries, x: panel.x }),
    {
      x: panel.x,
      y: sameSeries.y,
      mode: "lines",
      name: sameSeries.label,
      line: { color: COLORS.same, width: 3 },
    },
    {
      x: panel.x,
      y: differentSeries.y,
      mode: "lines",
      name: differentSeries.label,
      line: { color: COLORS.different, width: 3 },
    },
  ];

  if (selected.same_route_curve) {
    traces.push({
      x: panel.x,
      y: selected.same_route_curve,
      mode: "lines+markers",
      name: `${selected.question_id} same`,
      line: { color: "#2f261f", width: 2, dash: "dot" },
      marker: { size: 6 },
    });
  }
  if (selected.different_route_curve) {
    traces.push({
      x: panel.x,
      y: selected.different_route_curve,
      mode: "lines+markers",
      name: `${selected.question_id} different`,
      line: { color: COLORS.different, width: 2, dash: "dash" },
      marker: { size: 6 },
    });
  }

  const layout = {
    margin: { l: 56, r: 18, t: 26, b: 52 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(255,255,255,0.58)",
    xaxis: { title: panel.x_label, gridcolor: "rgba(118,99,84,0.12)" },
    yaxis: { title: panel.y_label, gridcolor: "rgba(118,99,84,0.12)" },
    legend: { orientation: "h", y: 1.14 },
    shapes: [
      {
        type: "rect",
        x0: 0.35,
        x1: 1.0,
        y0: 0,
        y1: 1,
        yref: "paper",
        fillcolor: "rgba(223,169,111,0.08)",
        line: { width: 0 },
      },
    ],
    annotations: [
      {
        x: 0.69,
        y: 1.08,
        xref: "paper",
        yref: "paper",
        text: "mid-late focus",
        showarrow: false,
        font: { color: COLORS.muted, size: 12 },
      },
    ],
  };

  Plotly.newPlot("global-curve", traces, layout, {
    displayModeBar: false,
    responsive: true,
  });
}

function renderQuestionCurve() {
  const selected = getSelectedQuestion();
  const x = state.dataset.global.question_avg_curve.panel.x;
  const traces = [
    {
      x,
      y: selected.same_route_curve,
      mode: "lines+markers",
      name: `Same Path (${selected.same_route_pair_count} pairs)`,
      line: { color: COLORS.same, width: 3 },
      marker: { size: 7 },
    },
  ];
  if (selected.different_route_curve) {
    traces.push({
      x,
      y: selected.different_route_curve,
      mode: "lines+markers",
      name: `Different Path (${selected.different_route_pair_count} pairs)`,
      line: { color: COLORS.different, width: 3 },
      marker: { size: 7 },
    });
  }

  const layout = {
    title: {
      text: selected.question_id,
      x: 0.02,
      xanchor: "left",
      font: { family: "IBM Plex Sans", size: 16 },
    },
    margin: { l: 56, r: 18, t: 44, b: 52 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(255,255,255,0.58)",
    xaxis: { title: "Reasoning Progress", gridcolor: "rgba(118,99,84,0.12)" },
    yaxis: { title: "Cosine Distance", gridcolor: "rgba(118,99,84,0.12)" },
    legend: { orientation: "h", y: 1.14 },
  };

  Plotly.newPlot("question-curve", traces, layout, {
    displayModeBar: false,
    responsive: true,
  });
}

function renderGapCurve() {
  const selected = getSelectedQuestion();
  const x = state.dataset.global.within_prompt_gap_curve.panel.x;
  const globalGap = state.dataset.global.within_prompt_gap_curve.panel.series[0].y;
  const traces = [
    ...makeBandTrace({ ...state.dataset.global.within_prompt_gap_curve.panel.series[0], x }),
    {
      x,
      y: globalGap,
      mode: "lines",
      name: "Global mean gap",
      line: { color: COLORS.gap, width: 3 },
    },
  ];
  if (selected.gap_curve) {
    traces.push({
      x,
      y: selected.gap_curve,
      mode: "lines+markers",
      name: `${selected.question_id} gap`,
      line: { color: "#2f261f", width: 2.4 },
      marker: { size: 7, color: selected.gap_curve.map((value) => (value >= 0 ? COLORS.different : COLORS.single_route)) },
    });
  }

  const layout = {
    margin: { l: 56, r: 18, t: 26, b: 52 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(255,255,255,0.58)",
    xaxis: { title: "Reasoning Progress", gridcolor: "rgba(118,99,84,0.12)" },
    yaxis: { title: "Different - Same", gridcolor: "rgba(118,99,84,0.12)" },
    legend: { orientation: "h", y: 1.14 },
    shapes: [
      {
        type: "line",
        x0: 0,
        x1: 1,
        y0: 0,
        y1: 0,
        line: { color: "rgba(118,99,84,0.55)", dash: "dot", width: 1.4 },
      },
    ],
  };

  Plotly.newPlot("gap-curve", traces, layout, {
    displayModeBar: false,
    responsive: true,
  });
}

function renderCaseNotes() {
  const selected = getSelectedQuestion();
  const casePayload = getCaseMap()[selected.question_id];
  const metrics = selected.metrics;
  const badges = [
    `Bucket: ${selected.bucket}`,
    `same pairs: ${selected.same_route_pair_count}`,
    `different pairs: ${selected.different_route_pair_count}`,
    `mid-late gap: ${fmtNumber(metrics.gap_midlate, 3)}`,
    `late gap: ${fmtNumber(metrics.gap_late, 3)}`,
  ];
  let html = `
    <div class="badge-row">
      ${badges.map((badge) => `<span class="badge">${badge}</span>`).join("")}
    </div>
    <h4>Stage Snapshot</h4>
    <ul>
      <li>Early gap: ${fmtNumber(metrics.gap_early, 3)}</li>
      <li>Middle gap: ${fmtNumber(metrics.gap_middle, 3)}</li>
      <li>Mid-late gap: ${fmtNumber(metrics.gap_midlate, 3)}</li>
      <li>Late gap: ${fmtNumber(metrics.gap_late, 3)}</li>
      <li>Endpoint gap: ${fmtNumber(metrics.gap_endpoint, 3)}</li>
    </ul>
  `;

  if (!casePayload) {
    html += `<p class="empty">这道题没有额外的案例 markdown / intuitive pair / PCA 资产，当前面板只展示自动摘要指标。</p>`;
    document.getElementById("case-notes").innerHTML = html;
    return;
  }

  const notes = casePayload.case_notes || {};
  if (notes.prompt) {
    html += `<h4>Prompt</h4><blockquote>${escapeHtml(notes.prompt)}</blockquote>`;
  }
  if (notes.bullets?.length) {
    html += `<h4>Key Findings</h4><ul>${notes.bullets.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`;
  }
  if (notes.takeaway) {
    html += `<h4>Takeaway</h4><p>${escapeHtml(notes.takeaway)}</p>`;
  }
  if (casePayload.intuitive_curve?.pairs?.length) {
    html += `<h4>Representative Pairs</h4><div class="pair-grid">`;
    html += casePayload.intuitive_curve.pairs
      .map(
        (pair) => `
          <article class="pair-card">
            <strong>${escapeHtml(pair.label)}</strong>
            <p>Answers: A${escapeHtml(pair.answers[0])} vs A${escapeHtml(pair.answers[1])}</p>
            <p>Paragraph count: ${escapeHtml(pair.left_paragraph_count)} vs ${escapeHtml(pair.right_paragraph_count)}</p>
            <p>Route type: ${escapeHtml(pair.route_type)}</p>
          </article>
        `,
      )
      .join("");
    html += `</div>`;
  }

  document.getElementById("case-notes").innerHTML = html;
}

function pcaTraceFromAnswer(answer) {
  const coords = answer.coords || [];
  return {
    type: "scatter",
    mode: "lines+markers",
    name: `A${answer.answer_index} · ${answer.cluster_label}`,
    x: coords.map((item) => item[0]),
    y: coords.map((item) => item[1]),
    customdata: coords.map((item) => item[2]),
    hovertemplate:
      `<b>A${answer.answer_index} · ${escapeHtml(answer.cluster_label)}</b><br>` +
      "PC1=%{x:.3f}<br>PC2=%{y:.3f}<br>PC3=%{customdata:.3f}<extra></extra>",
    line: { color: answer.color || COLORS.same, width: 3 },
    marker: { size: 7, color: answer.color || COLORS.same },
  };
}

function renderPcaGallery() {
  const selected = getSelectedQuestion();
  const casePayload = getCaseMap()[selected.question_id];
  const container = document.getElementById("pca-gallery");
  if (!casePayload || !casePayload.pca_views || !casePayload.pca_views.length) {
    container.innerHTML = `<div class="pca-empty">当前题没有导出的 PCA 3D 轨迹资产。</div>`;
    return;
  }

  container.innerHTML = casePayload.pca_views
    .map(
      (_, index) => `
        <div class="pca-slot">
          <div id="pca-plot-${index}" class="plot-frame"></div>
        </div>
      `,
    )
    .join("");

  casePayload.pca_views.forEach((payload, index) => {
    const traces = payload.answers.map((answer) => pcaTraceFromAnswer(answer));
    const title = `${payload.title} · PC1/PC2 var=${payload.explained_variance_ratio
      .slice(0, 2)
      .map((value) => fmtNumber(value * 100, 1))
      .join(" / ")}%`;
    Plotly.newPlot(
      `pca-plot-${index}`,
      traces,
      {
        margin: { l: 0, r: 0, t: 42, b: 0 },
        paper_bgcolor: "rgba(0,0,0,0)",
        title: {
          text: title,
          x: 0.03,
          xanchor: "left",
          font: { family: "IBM Plex Sans", size: 14 },
        },
        plot_bgcolor: "rgba(255,255,255,0.58)",
        xaxis: { title: "PC1", zeroline: false, gridcolor: "rgba(87,99,112,0.12)" },
        yaxis: { title: "PC2", zeroline: false, gridcolor: "rgba(87,99,112,0.12)", scaleanchor: "x" },
        legend: { orientation: "h", y: 1.05 },
      },
      { displayModeBar: false, responsive: true },
    );
  });
}

function renderAll() {
  const select = document.getElementById("question-select");
  if (select) {
    select.value = state.selectedQuestionId;
  }
  renderSelectionSummary();
  renderStoryStrip();
  renderScatter();
  renderGlobalCurve();
  renderQuestionCurve();
  renderGapCurve();
  renderCaseNotes();
  renderPcaGallery();
}

async function bootstrap() {
  const response = await fetch("./api/dataset");
  state.dataset = await response.json();
  state.selectedQuestionId = state.dataset.story.steps[0].question_id;
  renderHero();
  renderMetrics();
  attachToolbar();
  renderAll();
}

bootstrap().catch((error) => {
  console.error(error);
  document.body.innerHTML = `
    <main style="padding:32px;font-family:IBM Plex Sans,sans-serif;">
      <h1>Failed to load the HRPO visualization</h1>
      <p>${String(error)}</p>
    </main>
  `;
});
