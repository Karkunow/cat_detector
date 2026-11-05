"""Жива «кіт у барабані» перевірка детектора на litter_algo (замість NCC-ознак drum_check у classify.py).

classes(frames) -> клас кожного кадру (clear / near / inside / blocking / unknown / error), та сама логіка, що в petbox-safe-clean.
inside_run(classes) -> скільки кадрів наприкінці підряд «inside», якщо це підтверджує «кіт усередині», інакше 0;
None — алгоритм збійнув (error), і викликач лишається на старій перевірці.
cv2/litter_algo імпортуються ліниво, щоб чиста логіка inside_run тестувалась без cv2.
"""
import logging
import threading

logger = logging.getLogger(__name__)

SOFT_CELL_MIN = 0.40   # litter_algo.classify.CELL_MIN = 0.45: клітинки 0.40–0.45 самі по собі нічого не доводять (порожній лоток теж дає 0.43–0.46)
SOFT_F_MIN = 0.30      # сильна ознака: частка пікселів вікна, що відрізняються від порожніх еталонів. Порожній лоток 0.04–0.15, кіт у вікні >= 0.28
TAIL = 3         # скільки останніх кадрів дивимось
MIN_INSIDE = 2   # скільки з них (разом з останнім) мають бути inside

_lock = threading.Lock()    # Locator тримає стан між викликами (_last), а classify і recheck ідуть з різних потоків
_locator = None


def soften(cls: str, window_verdict: str, cells, rim, f=None) -> str:
    """Для сповіщення (не для чистки) «blocking» через клітинки корпусу трохи нижче порога CELL_MIN, коли вікно зайняте, а рамка
    входу ціла (min >= RIM_MIN), вважаємо «inside»: кіт сидить у вікні (29.10 00:17 білий, клітинки 0.43; 28.10 07:38, 0.43).
    Потрібна ще сильна ознака: f >= SOFT_F_MIN (вікно явно відрізняється від порожніх еталонів); без f або з малим f — лишається blocking
    (подія 29.10 16:11: порожній лоток, клітинки 0.43–0.45, f 0.14 — не «усередині»).
    Закриту рамку чи клітинки сильно нижче порога (кіт ззовні перед лотком: 0.0–0.35) це не стосується."""
    if cls != "blocking" or window_verdict != "occupied":
        return cls
    from litter_algo.classify import RIM_MIN
    rims = [r for r in (rim or []) if r is not None]
    body = [c for c in (cells or []) if c is not None]
    if rims and min(rims) >= RIM_MIN and body and min(body) >= SOFT_CELL_MIN and f is not None and f >= SOFT_F_MIN:
        return "inside"
    return cls


def states(frames: list) -> list[tuple[str, float | None, float | None]]:
    """(клас litter_algo, f, f_top) для кожного кадру; збій імпорту чи кадру дає ('error', None, None), а не виняток.
    f і f_top потрібні викликачеві, щоб не називати «кіт усередині» кадр, де вікно ледь перевалило поріг
    (05.11.2026 17:12: порожній барабан, f 0.118, f_top 0.077 — а в кота в барабані f 0.57–0.83)."""
    global _locator
    with _lock:
        try:
            from litter_algo.classify import decide, top_f, verdict
            from litter_algo.locate import Locator
            if _locator is None:
                _locator = Locator()
        except Exception as e:
            logger.error("drum_algo: litter_algo недоступний (%s: %s)", type(e).__name__, e)
            return [("error", None, None)] * len(frames)
        out = []
        for frame in frames:
            try:
                a = _locator.analyze(frame)
                wv, f, _ = verdict(a)
                ftop = float(top_f(a["crop"])) if a["crop"] is not None else None
                out.append((soften(decide(wv, a["cells"], a["rim"], a["crop"]), wv, a["cells"], a["rim"], f), f, ftop))
            except Exception as e:
                logger.error("drum_algo: збій на кадрі (%s: %s)", type(e).__name__, e)
                out.append(("error", None, None))
        return out


def classes(frames: list) -> list[str]:
    """Клас litter_algo для кожного кадру; збій імпорту чи кадру дає 'error', а не виняток."""
    return [s[0] for s in states(frames)]


F_INSIDE_MIN = 0.30      # те саме значення, що visit_drum.F_STRONG: «вікно справді зайняте».
FTOP_INSIDE_MIN = 0.20   # або верхні 2/3 вікна (у кота в барабані f_top >= 0.229, у порожнього 95% <= 0.047)


def evidence_ok(tail: list[tuple[str, float | None, float | None]]) -> bool:
    """Чи є в хвості «inside» хоч один кадр із СИЛЬНОЮ ознакою зайнятого вікна (f або f_top).
    Беремо максимум по хвосту, а не мінімум: сумнів тлумачимо на користь «кіт там є».
    Без цієї перевірки «inside» міг постати з самого g, що перевалив поріг на 2 % через крайку кропа."""
    fs = [f for _, f, _ in tail if f is not None]
    ts = [t for _, _, t in tail if t is not None]
    if not fs and not ts:
        return True   # ознак не порахували — не нам вирішувати, лишаємо як було
    return (max(fs) if fs else 0.0) >= F_INSIDE_MIN or (max(ts) if ts else 0.0) >= FTOP_INSIDE_MIN


def analyze(frame):
    """(клас з пом'якшенням soften, f, прямокутник вікна барабана, оцінка пошуку лотка) для одного кадру;
    None — litter_algo недоступний чи збійнув. Для visit_drum: де вікно і чи кіт у ньому."""
    global _locator
    with _lock:
        try:
            from litter_algo.classify import decide, verdict
            from litter_algo.locate import Locator
            if _locator is None:
                _locator = Locator()
            a = _locator.analyze(frame)
            wv, f, _ = verdict(a)
            cls = soften(decide(wv, a["cells"], a["rim"], a["crop"]), wv, a["cells"], a["rim"], f)
            return cls, f, a["rect"], a["score"]
        except Exception as e:
            logger.error("drum_algo.analyze: %s: %s", type(e).__name__, e)
            return None


def inside_run(cls: list[str]) -> int | None:
    """cls — класи останніх кадрів (не більше TAIL), від старого до нового. Повертає довжину хвоста підряд «inside»
    (0 = кота всередині нема), якщо щонайменше MIN_INSIDE з кадрів inside і останній теж; None, якщо є 'error'."""
    if "error" in cls:
        return None
    if len(cls) < MIN_INSIDE or cls[-1] != "inside" or sum(c == "inside" for c in cls) < MIN_INSIDE:
        return 0
    run = 0
    for c in reversed(cls):
        if c != "inside":
            break
        run += 1
    return run
