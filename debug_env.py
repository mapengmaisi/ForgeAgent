import os
from dotenv import load_dotenv

# 加载 .env
load_dotenv(override=True)

print("========== 测试开始 ==========")
print("读取到的 URL:", os.getenv("OPENAI_BASE_URL"))
print("读取到的 Key:", os.getenv("OPENAI_API_KEY"))

# 尝试用 LangChain 连接
from langchain_openai import ChatOpenAI

try:
    print("正在尝试连接大模型...")
    # 显式指定模型名
    model = ChatOpenAI(model="deepseek-chat", temperature=0)
    res = model.invoke("你好，请回复‘连接成功’")
    print("✅ 成功！模型回复：", res.content)
except Exception as e:
    print("❌ 报错了！真实的错误是：")
    print(e)