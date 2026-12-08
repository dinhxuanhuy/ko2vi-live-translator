"""
Gaming Phonetic Fix & Glossary cho Livestream Streamer Game Hàn -> Việt.
Chỉnh sửa tự do theo từng streamer / tựa game (LoL, Valorant, PUBG, ...).
"""
import re

# 1. Sửa lỗi ASR nghe nhầm tên tuyển thủ / đội tuyển / từ lóng tiếng Hàn TRƯỚC khi dịch MT
PRE_MT_FIXES = [
    # T1 / LCK
    (r"(디언|티언|티온|지연(?=\s*(도마이|구마이|구마유시|도란|페이커|케리아|오너)))", "T1"),
    (r"(도마이|구마이|구마유씨|구마유시)", "Gumayusi"),
    (r"(보란씨|도란씨|도랍니다|토란(?=\s*입니다)|보란)", "Doran"),
    (r"페이커", "Faker"),
    (r"케리아", "Keria"),
    (r"오너(?=\s*(선수|시그니처|님|가|는|랑))", "Oner"),
    # Lỗi ghép âm thường gặp khi SenseVoice đọc nhanh trên BGM
    (r"시\s+그니\s+처", "시그니처"),
    (r"지각\s*극비", "지각비"),
    (r"캠프언", "캠프원"),
    (r"(\d+)\s+번\s+방", r"\1번 방"),
    (r"(\d+)\s*만\s*만\s*원", r"\1만 원"),
    # Chuẩn hóa slang game LoL/FPS & từ mượn Hàn-Anh giúp NLLB dịch sát nghĩa livestream
    (r"안마\s*의자", "마사지 의자"),
    (r"아\s*까비", "아 아깝다"),
    (r"원딜\s*플\s*없", "AD 플래시 없"),
    (r"원딜", "AD"),
    (r"한타", "팀파이트"),
    (r"바론\s*칠까요", "바론 먹을까요"),
    (r"바론\s*치자", "바론 먹자"),
    (r"미드\s*미아", "미드 라인 사라짐"),
    (r"(\d+\s*kg\s*(?:정도\s*)?)찌시", r"\1살찌시"),
]

# 2. Chuẩn hóa thuật ngữ game Việt SAU khi MT dịch
POST_MT_GLOSSARY = [
    (r"\bÔng Doran\b", "Doran"),
    (r"\bÔng Boran\b", "Doran"),
    (r"\bDolan\b", "Doran"),
    (r"\bTiwan\b", "T1"),
    (r"\bDianne\b", "T1"),
    (r"\b(\d+)\s*nghìn đồng\b", r"\1 nghìn won"),
    (r"\b(\d+)\s*triệu đồng\b", r"\1 triệu won"),
    (r"\bđội chiến\b", "giao tranh tổng"),
    (r"\btrận đấu nhóm\b", "giao tranh tổng"),
    (r"\bđấu nhóm\b", "giao tranh tổng"),
]

# Prompt gợi ý cho chế độ ASR Whisper-small-ko (giúp nhận chuẩn tên tuyển thủ & thuật ngữ LCK/game)
GAMING_INITIAL_PROMPT = (
    "T1, 티원, 페이커, 구마유시, 도란, 케리아, 오너, 건우, 제카, 피넛, 바이퍼, 쵸비, 룰러, 캠프원, "
    "롤, 리그 오브 레전드, 원딜, 미드, 탑, 정글, 서폿, 궁극기, 점멸, 텔포, 한타, 바론, 드래곤, 킬각, "
    "라인전, 캐리, 트롤, 까비, 억까, 나이스, 레전드, 개사기, 방음, 지각비, 스킬샷, 캐리어, 수면실, 연습실."
)

# Chặn mọi chuỗi chỉ gồm dấu câu (bao gồm cả dấu câu CJK như 。 、 …) hoặc tiếng cười rời
HAS_WORD_RE = re.compile(r"[가-힣A-Za-z0-9]")
LAUGHTER_ONLY_RE = re.compile(r"^[ㅋㅎㅠㅜ\.!?,~。、！？…·\-\s]+$")
# Không chặn BGM vì livestream game luôn có nhạc nền kèm lời thoại
NON_SPEECH_EVENTS = ("Laughter", "Applause", "Cough", "Sneeze")


def is_non_speech(event: str, text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    # Bắt buộc có ít nhất 1 ký tự Hangul / Latin / chữ số (chặn tuyệt đối "。" -> "Chết tiệt.")
    if not HAS_WORD_RE.search(t):
        return True
    if LAUGHTER_ONLY_RE.match(t):
        return True
    # Chỉ bỏ qua nếu SenseVoice gắn nhãn cười/vỗ tay/ho và văn bản cực ngắn (< 2 ký tự)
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
