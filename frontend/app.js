
const API_BASE_URL = "http://192.168.15.67:8000";

const emailContent = document.getElementById("email-content");
const charCount = document.getElementById("char-count");
const classifyBtn = document.getElementById("classify-btn");
const resultPanel = document.getElementById("result-panel");
const modelCards = document.querySelectorAll(".model-card");

// 字数统计
emailContent.addEventListener("input", () => {
    charCount.textContent = `${emailContent.value.length} / 20000`;
});

// 模型选择样式
document.querySelectorAll('input[name="model"]').forEach((radio) => {
    radio.addEventListener("change", () => {
        modelCards.forEach((card) => card.classList.remove("selected"));
        radio.closest(".model-card").classList.add("selected");
    });
});

// 分类请求
classifyBtn.addEventListener("click", async () => {
    const content = emailContent.value.trim();

    if (!content) {
        showError("请先输入需要检测的邮件正文。");
        emailContent.focus();
        return;
    }

    const selectedModel = document.querySelector(
        'input[name="model"]:checked'
    ).value;

    const apiPath = selectedModel === "fasttext"
        ? "/v1/email/classify"
        : "/v2/email/classify";

    classifyBtn.disabled = true;
    classifyBtn.querySelector("span:first-child").textContent = "正在检测...";

    resultPanel.innerHTML = `
        <div class="empty-result">
            <div class="empty-icon">⏳</div>
            <strong>正在分析邮件</strong>
            <p>请稍候，模型正在处理邮件内容……</p>
        </div>
    `;

    try {
        const response = await fetch(`${API_BASE_URL}${apiPath}`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ content })
        });

        if (!response.ok) {
            throw new Error(`服务器请求失败，状态码：${response.status}`);
        }

        const data = await response.json();

        showResult(data, selectedModel);

    } catch (error) {
        console.error("邮件分类失败：", error);

        if (error instanceof TypeError) {
            showError(
                "无法连接分类 API。请检查后端是否已启动，以及浏览器是否遇到跨域限制。"
            );
        } else {
            showError(error.message || "分类失败，请稍后重试。");
        }
    } finally {
        classifyBtn.disabled = false;
        classifyBtn.querySelector("span:first-child").textContent = "开始检测";
    }
});

// 展示分类结果
function showResult(data, model) {
    const modelName = model === "fasttext" ? "FastText" : "BERT";

    resultPanel.innerHTML = `
        <div class="result-content">
            <div>
                <div class="step-label">CLASSIFICATION RESULT</div>
                <div class="result-label">${escapeHTML(String(data.classify ?? "未返回分类结果"))}</div>
            </div>
            <div class="result-meta">
                <span>检测模型：${modelName}</span>
                <span>预测耗时：${escapeHTML(String(data.duration ?? "未知"))}</span>
            </div>
        </div>
    `;
}

// 展示错误信息
function showError(message) {
    resultPanel.innerHTML = `
        <div class="error-message">${escapeHTML(message)}</div>
    `;
}

// 防止接口返回内容被当作 HTML 执行
function escapeHTML(value) {
    return value.replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);
}
