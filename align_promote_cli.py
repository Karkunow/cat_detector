"""Ручна промоція кандидатів еталонів: .venv/bin/python align_promote_cli.py [--apply РЕЖИМ]
Без аргументів — лише показує кандидатів і чи є консенсус (нічого не міняє). --apply РЕЖИМ — промоція (стара версія → data/refs_ver/<мітка>/prev).
Запускати, коли тихо (немає руху й подій). Службу перезапускати не треба: еталони читаються з диска на кожну подію.

25.12.2026: кандидати фільтруються за ПОТОЧНОЮ позою лотка (data/align_state.json), інакше consensus() бере
найдовшу групу, а найдовша — зазвичай зі СТАРОГО положення камери, і промоція ставила б еталони туди, де
лотка вже немає (саме так 25.12 вигравала група 22–23.12 з позою (0,0) проти шести кандидатів поточної
пози (-125,-10)). `--any-pose` вимикає фільтр, `--pose dx,dy` задає позу вручну, `--by-sun` бере день/ніч
за висотою сонця в момент зйомки, а не за міткою кандидата.
"""
import json
import sys
import time
from pathlib import Path

import align_guard as ag

STATE = ag.DATA_DIR / "align_state.json"


def current_pose():
    """Поза лотка за сторожем положення, або None — тоді фільтра нема."""
    try:
        st = json.loads(Path(STATE).read_text())
        if st.get("state") != ag.TRACKED:
            print(f"увага: сторож положення каже {st.get('state')}, а не TRACKED")
        p = st.get("pose")
        return (float(p[0]), float(p[1])) if p else None
    except Exception as e:
        print(f"увага: стан {STATE} не прочитано ({type(e).__name__}) — фільтра за позою не буде")
        return None


def by_sun(mode: str, now: float):
    """Кандидати обох міток, відібрані за ВИСОТОЮ СОНЦЯ в момент зйомки (ir = сонце зайшло, irday = сонце вгорі).
    Потрібно для кандидатів, знятих до 25.12.2026: тоді день/ніч визначала яскравість смужки дверей, і всі
    нічні кандидати лежать із міткою `irday` (саме ця вада й убила нічну гілку)."""
    import datetime as dc_dt

    import drum_check as dc
    tz = dc_dt.datetime.now().astimezone().tzinfo
    want_sun = mode == "irday"
    out = []
    for label in ("ir", "irday"):
        for c in ag.list_candidates(label, now):
            if dc.sun_up(dc_dt.datetime.fromtimestamp(c["ts"], tz)) is want_sun:
                out.append(c)
    return sorted(out, key=lambda c: c["ts"])


def pick(mode: str, now: float, pose, tol=ag.AGREE_PX, sun=False):
    cands = by_sun(mode, now) if sun else ag.list_candidates(mode, now)
    if pose is not None:
        cands = [c for c in cands if abs(c["pose"][0] - pose[0]) <= tol and abs(c["pose"][1] - pose[1]) <= tol]
    return cands, ag.consensus(cands)


def main() -> int:
    now = time.time()
    args = sys.argv[1:]
    sun = "--by-sun" in args
    pose = None if "--any-pose" in args else current_pose()
    if "--pose" in args:
        dx, dy = args[args.index("--pose") + 1].split(",")
        pose = (float(dx), float(dy))
    print(f"поза для відбору кандидатів: {pose if pose is not None else 'будь-яка'}; "
          f"день/ніч: {'за сонцем у момент зйомки' if sun else 'за міткою кандидата'}")
    poses = ag.load_ref_poses()
    for mode in ("ir", "irday"):
        cands, group = pick(mode, now, pose, sun=sun)
        print(f"{mode}: кандидатів {len(cands)}, консенсус: {'є (' + str(len(group)) + ')' if group else 'нема'}")
        if group:
            print("   позa групи:", [tuple(c["pose"]) for c in group])
            print("   збіг зі старим еталоном:", [ag.matches_old(c, mode, poses) for c in group])
    if "--apply" in args:
        mode = args[args.index("--apply") + 1]
        _, group = pick(mode, now, pose, sun=sun)
        if not group:
            return print("консенсусу нема — промоції не буде") or 1
        print(ag.promote(group, mode, now))
    return 0


if __name__ == "__main__":
    sys.exit(main())
