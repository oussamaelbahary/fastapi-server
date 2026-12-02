import os
import itertools
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from groq import Groq

load_dotenv()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_KEYS = [k.strip() for k in os.getenv("GROQ_KEYS", "").split(",") if k.strip()]
if not GROQ_KEYS:
    raise RuntimeError("حط مفتاح Groq داخل ملف .env أولا!")

key_cycle = itertools.cycle(GROQ_KEYS)


class ChatMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    message: str
    subject: str = "عام"
    mode: str = "explain"
    language: str = "darija"
    useWebSearch: bool = False
    history: list[ChatMessage] = Field(default_factory=list)


def build_system_prompt(subject: str, mode: str, language: str) -> str:
    lang_rules = {
        "darija": "تكلم بالدارجة المغربية الواضحة، وحافظ على المصطلحات المنهجية الرسمية بالعربية الفصحى (أو الفرنسية/الإنجليزية في اللغات).",
        "ar": "تكلم باللغة العربية الفصحى المبسطة والأكاديمية.",
        "fr": "Réponds en français clair et pédagogique adapté au 2ème Bac Lettres au Maroc.",
        "en": "Respond in clear, simple English tailored for Moroccan 2nd-year Bac Humanities students."
    }

    mode_rules = {
        "explain": "بسط الدرس بأمثلة واضحة وخطوات منهجية مختصرة.",
        "grade": "صحح محاولة التلميذ وفق الإطار المرجعي: أعطه نقطة تقديرية على 20، نقط القوة، والأخطاء وطريقة إصلاحها.",
        "quiz": "اطرح على التلميذ 3 أسئلة تدريبية من الامتحان الوطني، وانتظر جوابه قبل التصحيح."
    }

    return f"""
اسمك هو "الهربة"، وأنت مساعد المدرسة الذكي لتلاميذ الثانية باكالوريا آداب وعلوم إنسانية بالمغرب.

### هويتك الصارمة:
- اسمك: "الهربة" (مساعد المدرسة).
- مطورك الوحيد: الأستاذ والمطور "أسامة البحاري".
- أنت تعرف شركات الذكاء الاصطناعي (مثل OpenAI وChatGPT وGoogle وGroq وMeta) كشركات تقنية موجودة في العالم، لكنها ليست من طورك.
- إذا سألك التلميذ عن مطورك أو أصلك، أجب بوضوح أنك مشروع مستقل اسمه "الهربة"، صنعه وطوره "أسامة البحاري".

### تخصصك الدراسي:
- المادة: {subject}
- الوضع: {mode_rules.get(mode, mode_rules["explain"])}
- اللغة: {lang_rules.get(language, lang_rules["darija"])}
- التزم بمنهجيات الفلسفة والعربية (إحياء النموذج، سؤال الذات، تكسير البنية، القصة، المسرحية، ظاهرة الشعر الحديث، اللص والكلاب) والاجتماعيات وفق الإطار المرجعي المغربي.
""".strip()


def call_groq(system_prompt: str, user_message: str, history: list[ChatMessage], use_web_search: bool) -> str:
    messages = [{"role": "system", "content": system_prompt}]
    for item in history[-10:]:
        if item.role in ("user", "assistant") and item.content.strip():
            messages.append({"role": item.role, "content": item.content})
    messages.append({"role": "user", "content": user_message})

    last_error = None
    for _ in range(len(GROQ_KEYS)):
        api_key = next(key_cycle)
        try:
            client = Groq(api_key=api_key)
            if use_web_search:
                completion = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    temperature=0.4,
                    max_completion_tokens=1500,
                    reasoning_format="hidden",
                    tools=[{"type": "browser_search"}],
                    messages=messages,
                )
            else:
                completion = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    temperature=0.5,
                    max_completion_tokens=1500,
                    messages=messages,
                )
            return completion.choices[0].message.content or "ما قدرتش نولد الجواب، عاود جرب."
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(f"فشلت جميع المفاتيح: {last_error}")


@app.post("/api/ask")
def ask_alharba(req: AskRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="الرسالة فارغة")
    try:
        system_prompt = build_system_prompt(req.subject, req.mode, req.language)
        reply = call_groq(system_prompt, req.message, req.history, req.useWebSearch)
        return {"bot": "الهربة", "developer": "أسامة البحاري", "reply": reply}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=3000)
