"""
LangChain + Gemini API 對話機器人
支援多輪對話、圖片與 PDF 檔案上傳。
"""

import os
import re
import time
import base64
import mimetypes
import tkinter as tk
from tkinter import filedialog
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.chat_history import InMemoryChatMessageHistory


# 支援的檔案類型
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | PDF_EXTENSIONS


def pick_file() -> str | None:
    """開啟系統檔案選擇視窗，回傳選取的檔案路徑。"""
    root = tk.Tk()
    root.withdraw()  # 隱藏主視窗
    root.attributes("-topmost", True)  # 確保對話框在最上層

    filetypes = [
        ("支援的檔案", " ".join(f"*{ext}" for ext in SUPPORTED_EXTENSIONS)),
        ("圖片", " ".join(f"*{ext}" for ext in IMAGE_EXTENSIONS)),
        ("PDF", "*.pdf"),
        ("所有檔案", "*.*"),
    ]

    file_path = filedialog.askopenfilename(
        title="選擇檔案",
        filetypes=filetypes,
    )

    root.destroy()
    return file_path if file_path else None


def extract_file_paths(text: str) -> list[str]:
    """從使用者輸入中提取檔案路徑。"""
    # 匹配引號中的路徑，或無空格的路徑
    patterns = [
        r'"([^"]+)"',       # "path/to/file"
        r"'([^']+)'",       # 'path/to/file'
        r'(\S+\.\w{2,4})',  # path/to/file.ext（無空格）
    ]
    paths = []
    for pattern in patterns:
        for match in re.findall(pattern, text):
            expanded = os.path.expanduser(match)
            if os.path.isfile(expanded):
                ext = os.path.splitext(expanded)[1].lower()
                if ext in SUPPORTED_EXTENSIONS:
                    paths.append(expanded)
    # 去重但保持順序
    return list(dict.fromkeys(paths))


def get_text_without_paths(text: str, file_paths: list[str]) -> str:
    """移除輸入中的檔案路徑，保留純文字部分。"""
    result = text
    for path in file_paths:
        result = result.replace(f'"{path}"', "")
        result = result.replace(f"'{path}'", "")
        result = result.replace(path, "")
    return result.strip()


def encode_file(file_path: str) -> dict:
    """將檔案編碼為 base64，回傳 LangChain 格式的內容區塊。"""
    mime_type, _ = mimetypes.guess_type(file_path)
    if not mime_type:
        ext = os.path.splitext(file_path)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            mime_type = f"image/{ext.lstrip('.')}"
        elif ext == ".pdf":
            mime_type = "application/pdf"

    with open(file_path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")

    ext = os.path.splitext(file_path)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{data}"},
        }
    else:
        # PDF — 使用 Gemini 原生支援的 inline_data 格式
        return {
            "type": "media",
            "mime_type": mime_type,
            "data": data,
        }


def build_multimodal_message(user_text: str, file_paths: list[str]) -> HumanMessage:
    """建立包含文字與檔案的多模態 HumanMessage。"""
    content = []

    # 加入檔案
    for path in file_paths:
        file_block = encode_file(path)
        content.append(file_block)
        filename = os.path.basename(path)
        print(f"  📎 已載入：{filename}")

    # 加入文字
    text = get_text_without_paths(user_text, file_paths) if file_paths else user_text
    if not text:
        text = "請描述這個檔案的內容。"
    content.append({"type": "text", "text": text})

    return HumanMessage(content=content)


def main():
    # 載入 .env 中的 GOOGLE_API_KEY
    load_dotenv()

    # 初始化 Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.7,
    )

    # 系統提示詞
    system_msg = SystemMessage(content="你是一個友善的 AI 助手，請用繁體中文回答問題。你可以理解圖片和 PDF 檔案的內容。")

    # 對話歷史
    history = InMemoryChatMessageHistory()

    print("=" * 50)
    print("  🤖 Gemini 對話機器人（LangChain）")
    print("  💡 支援傳送圖片與 PDF 檔案")
    print("  📎 輸入 /file 開啟檔案選擇視窗")
    print("  📎 或直接貼上檔案路徑，例如：")
    print('     ./photo.jpg 這張圖是什麼？')
    print("  輸入 quit 或 exit 結束對話")
    print("=" * 50)

    while True:
        try:
            user_input = input("\n你：").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再見！👋")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print("再見！👋")
            break

        # /file 指令：開啟檔案選擇視窗
        if user_input.lower() == "/file":
            picked = pick_file()
            if not picked:
                print("  ⚠️  未選擇檔案。")
                continue
            print(f"  📎 已選擇：{picked}")
            try:
                follow_up = input("  💬 請輸入問題（直接 Enter 則自動描述）：").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n再見！👋")
                break
            user_input = f'"{picked}" {follow_up}' if follow_up else f'"{picked}"'

        # 解析檔案路徑
        file_paths = extract_file_paths(user_input)

        # 建立訊息
        if file_paths:
            human_msg = build_multimodal_message(user_input, file_paths)
        else:
            human_msg = HumanMessage(content=user_input)

        # 組合完整訊息列表（系統 + 歷史 + 當前）
        messages = [system_msg] + history.messages + [human_msg]

        # 呼叫 API（含重試邏輯）
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = llm.invoke(messages)
                print(f"\nAI：{response.content}")

                # 儲存到歷史（多模態訊息只存文字摘要，避免歷史過大）
                if file_paths:
                    filenames = ", ".join(os.path.basename(p) for p in file_paths)
                    text_part = get_text_without_paths(user_input, file_paths) or "請描述這個檔案的內容。"
                    history.add_user_message(f"[附件：{filenames}] {text_part}")
                else:
                    history.add_user_message(user_input)
                history.add_ai_message(response.content)
                break
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    if attempt < max_retries - 1:
                        wait_time = 15 * (attempt + 1)
                        print(f"\n⚠️  API 額度限制，{wait_time} 秒後自動重試...")
                        time.sleep(wait_time)
                    else:
                        print(f"\n❌ API 額度已用完，請稍後再試或檢查你的 API Key 配額。")
                        print(f"   詳情：https://ai.google.dev/gemini-api/docs/rate-limits")
                else:
                    print(f"\n❌ 發生錯誤：{error_msg}")
                    break


if __name__ == "__main__":
    main()
