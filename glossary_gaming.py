"""
Gaming Phonetic Fix & Glossary cho Livestream Streamer Game Hàn -> Việt (V4 / Model V5).
Giữ nguyên năng lực dịch tự nhiên của NLLB-1.3B V5 (đã học 13,161 câu Esports/LCK/Vlog thật),
chỉ vá các lỗi nghe nhầm phát âm (ASR phonetic errors) & hậu xử lý tên riêng.
"""
import re

# 1. Sửa lỗi ASR nghe nhầm tên tuyển thủ / đội tuyển / ghép âm TRƯỚC khi dịch MT
PRE_MT_FIXES = [
    # T1 / HLE / Gen.G / LCK — vá lỗi nghe nhầm phát âm
    (r"(디언|티언|티온|지연(?=\s*(도마이|구마이|구마유시|도란|페이커|케리아|오너)))", "T1"),
    (r"티원(?=[은는이가의를에서도랑\s]|$)", "T1"),
    (r"(도마이|구마이|구마유씨|구마유시)", "Gumayusi"),
    (r"(보란\s*씨|도란\s*씨|도랍니다|토란(?=\s*입니다)|보란(?=\s*입니다))", "Doran"),
    (r"페이커", "Faker"),
    (r"케리아", "Keria"),
    (r"제우스(?=[은는이가의를에서도랑\s]|$)", "Zeus"),
    (r"쵸비(?=[은는이가의를에서도랑\s]|$)", "Chovy"),
    (r"바이퍼(?=[은는이가의를에서도랑\s]|$)", "Viper"),
    (r"피넛(?=[은는이가의를에서도랑\s]|$)", "Peanut"),
    (r"오너(?=\s*(선수|시그니처|님|가|는|랑))", "Oner"),
    # Lỗi ghép âm thường gặp khi đọc nhanh trên nhạc nền BGM
    (r"시\s+그니\s+처", "시그니처"),
    (r"지각\s*극비", "지각비"),
    (r"캠프언", "캠프원"),
    (r"(\d+)\s+번\s+방", r"\1번 방"),
    (r"(\d+)\s*만\s*만\s*원", r"\1만 원"),
    (r"안마\s*의자", "마사지 의자"),
    (r"(\d+\s*kg\s*(?:정도\s*)?)찌시", r"\1살찌시"),
]

# 2. Chuẩn hóa thuật ngữ & tên riêng SAU khi MT dịch (chống phiên âm lạ)
POST_MT_GLOSSARY = [
    (r"\bÔng Doran\b", "Doran"),
    (r"\bÔng Boran\b", "Doran"),
    (r"\bDolan\b", "Doran"),
    (r"\b(Tiwan|Tizen|TiJun|Dianne|Tiêu Nam)\b", "T1"),
    (r"\bChumby\b", "Chovy"),
    (r"\b(Gàbi|Gà Bì|Gà Bi)\b", "Tiếc quá"),
    (r"\b(Wanderlord|Wandel)\b", "xạ thủ"),
    (r"\b(\d+)\s*nghìn đồng\b", r"\1 nghìn won"),
    (r"\b(\d+)\s*triệu đồng\b", r"\1 triệu won"),
    (r"\bđội chiến\b", "giao tranh tổng"),
    (r"\btrận đấu nhóm\b", "giao tranh tổng"),
]

# Prompt gợi ý cho chế độ ASR Whisper (bỏ chữ đơn "롤" dễ gây ảo giác trên nhạc nền)
GAMING_INITIAL_PROMPT = (
    "T1, 티원, 한화생명, 젠지, 페이커, 제우스, 구마유시, 도란, 케리아, 오너, 제카, 피넛, 바이퍼, 쵸비, 룰러, "
    "리그 오브 레전드, 원딜, 미드, 탑, 정글, 서폿, 궁극기, 점멸, 텔포, 한타, 바론, 드래곤, 유충, 강타, "
    "라인전, 캐리, 트롤, 까비, 억까, 방음, 지각비, 캐리어, 숙소, 연습실, 마우스패드, 헤드셋."
)

# Chặn mọi chuỗi chỉ gồm dấu câu (bao gồm cả dấu câu CJK như 。 、 …) hoặc tiếng cười rời
HAS_WORD_RE = re.compile(r"[가-힣A-Za-z0-9]")
LAUGHTER_ONLY_RE = re.compile(r"^[ㅋㅎㅠㅜ\.!?,~。、！？…·\-\s]+$")
NON_SPEECH_EVENTS = ("Laughter", "Applause", "Cough", "Sneeze")


def is_non_speech(event: str, text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if not HAS_WORD_RE.search(t):
        return True
    if LAUGHTER_ONLY_RE.match(t):
        return True
    if event and any(ev in event for ev in NON_SPEECH_EVENTS) and len(t) < 2:
        return True
    return False


def apply_pre_mt(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t or LAUGHTER_ONLY_RE.match(t):
        return ""
    for pat, rep in PRE_MT_FIXES:
        t = re.sub(pat, rep, t)
    return t.strip()


def apply_post_mt(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    for pat, rep in POST_MT_GLOSSARY:
        t = re.sub(pat, rep, t)
    return re.sub(r"\s+", " ", t).strip()
