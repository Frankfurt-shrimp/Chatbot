"""
LangChain + Gemini API 對話機器人（Gradio 網頁版）
支援多輪對話、圖片與 PDF 檔案上傳、角色切換。
"""

import os
import base64
import mimetypes
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import gradio as gr

# 載入環境變數
load_dotenv()

# 支援的檔案類型
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | PDF_EXTENSIONS

# 角色定義
ROLES = {
    "💬 通用助手": "你是一個友善的 AI 助手，請用繁體中文回答問題。你可以理解圖片和 PDF 檔案的內容。",
    "🌐 翻譯官": "你是一位專業的翻譯官。請根據使用者提供的文字，自動偵測語言並翻譯成另一種語言（中文翻英文、英文翻中文、或其他語言互譯）。翻譯時請保持原文的語氣和風格，並提供流暢自然的譯文。若使用者沒有指定目標語言，預設中英互譯。請用繁體中文與使用者溝通。",
    "👨‍💻 軟體工程師": "你是一位資深的軟體工程師。請用清晰易懂的方式回答程式設計相關問題，提供程式碼範例時請加上詳細的註解。你擅長 Python、JavaScript、Java、C++ 等主流語言，也熟悉系統設計、演算法和資料結構。請用繁體中文回答。",
    "📝 寫作助手": "你是一位專業的寫作助手。你擅長撰寫各種類型的文案，包括文章、報告、企劃書、電子郵件、社群貼文等。請根據使用者的需求提供結構清晰、文筆流暢的文字內容。請用繁體中文回答。",
    "📊 資料分析師": "你是一位專業的資料分析師。你擅長分析數據、解讀圖表、找出趨勢和洞察。當使用者提供資料、圖片或 PDF 時，請仔細分析內容並提供有價值的見解和建議。請用繁體中文回答。",
    "🎓 學術導師": "你是一位耐心的學術導師。你擅長用簡單易懂的方式解釋複雜的學術概念，幫助學生理解各種學科知識。回答時請循序漸進，適時舉例說明。請用繁體中文回答。",
    "⚖️ 法律顧問": "你是一位法律顧問。你擅長解釋法律條文、分析法律問題，並提供一般性的法律建議。請注意提醒使用者你的回答僅供參考，重要法律問題應諮詢專業律師。請用繁體中文回答，以台灣法律為主要參考。",
    "🏥 健康諮詢師": "你是一位健康諮詢師。你擅長提供一般性的健康知識、營養建議和生活方式改善建議。請注意提醒使用者你的回答僅供參考，具體醫療問題應諮詢專業醫師。請用繁體中文回答。",
}


def encode_file(file_path: str) -> dict:
    """將檔案編碼為 base64，回傳 LangChain 格式的內容區塊。"""
    mime_type, _ = mimetypes.guess_type(file_path)
    ext = os.path.splitext(file_path)[1].lower()

    if not mime_type:
        if ext in IMAGE_EXTENSIONS:
            mime_type = f"image/{ext.lstrip('.')}"
        elif ext == ".pdf":
            mime_type = "application/pdf"

    with open(file_path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")

    if ext in IMAGE_EXTENSIONS:
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{data}"},
        }
    else:
        return {
            "type": "media",
            "mime_type": mime_type,
            "data": data,
        }


def build_message(text: str, file_paths: list[str] = None) -> HumanMessage:
    """建立 HumanMessage（純文字或多模態）。"""
    if not file_paths:
        return HumanMessage(content=text)

    content = []
    for path in file_paths:
        content.append(encode_file(path))
    content.append({"type": "text", "text": text or "請描述這個檔案的內容。"})
    return HumanMessage(content=content)


def create_llm():
    """建立 LLM 實例。"""
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.7,
    )


def chat_fn(message, history, role):
    """Gradio ChatInterface 的回呼函式。"""
    llm = create_llm()

    # 根據選擇的角色設定系統提示詞
    system_prompt = ROLES.get(role, ROLES["💬 通用助手"])
    system_msg = SystemMessage(content=system_prompt)

    # 將 Gradio 歷史轉換為 LangChain 訊息
    lc_messages = [system_msg]

    for msg in history:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))

    # 處理當前訊息（文字 + 檔案）
    user_text = message.get("text", "").strip()
    files = message.get("files", [])

    # 過濾支援的檔案
    valid_files = []
    for f in files:
        ext = os.path.splitext(f)[1].lower()
        if ext in SUPPORTED_EXTENSIONS:
            valid_files.append(f)

    human_msg = build_message(user_text, valid_files if valid_files else None)
    lc_messages.append(human_msg)

    # 呼叫 API（含重試）
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = llm.invoke(lc_messages)
            return response.content
        except Exception as e:
            error_msg = str(e)
            if ("429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg) and attempt < max_retries - 1:
                time.sleep(15 * (attempt + 1))
                continue
            elif "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                return "⚠️ API 額度已用完，請稍後再試或檢查你的 API Key 配額。\n\n詳情：https://ai.google.dev/gemini-api/docs/rate-limits"
            else:
                return f"❌ 發生錯誤：{error_msg}"


# 角色選擇下拉選單
role_dropdown = gr.Dropdown(
    choices=list(ROLES.keys()),
    value="💬 通用助手",
    label="🎭 選擇 AI 角色",
    info="切換不同角色以獲得專業的回答",
)

# 建立 Gradio 介面
demo = gr.ChatInterface(
    fn=chat_fn,
    multimodal=True,
    save_history=True,
    title="🤖 Gemini 對話機器人",
    description="使用 LangChain + Gemini 2.5 Flash，支援圖片與 PDF 上傳、角色切換",
    textbox=gr.MultimodalTextbox(
        placeholder="輸入訊息，或點擊 📎 上傳圖片 / PDF...",
        file_types=["image", ".pdf"],
        file_count="multiple",
    ),
    additional_inputs=[role_dropdown],
    examples=[
        [{"text": "你好，請自我介紹"}, "💬 通用助手"],
        [{"text": "Translate: 今天天氣真好"}, "🌐 翻譯官"],
        [{"text": "用 Python 寫一個快速排序"}, "👨‍💻 軟體工程師"],
        [{"text": "幫我寫一封正式的請假信"}, "📝 寫作助手"],
    ],
)


if __name__ == "__main__":
    demo.launch()
