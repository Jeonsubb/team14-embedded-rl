import sys, re
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)
rep("AREA_GATE_RATIO = 0.6       # 큐브를 쥐지 않은 동안 면적이 기준의 60% 미만이면 (팔에 일부 가림) 위치를 갱신하지 않는다\n",
    "AREA_GATE_RATIO = 0.85      # 큐브를 쥐지 않은 동안 면적이 기준의 85% 미만이면 (팔에 일부 가림) 위치를 갱신하지 않는다 (--area-gate)\n"
    "# 12-19 실물 fold7 로그 10회: 0.6이면 팔이 큐브 위로 올 때 가까운 쪽이 먼저 가려져 보이는 부분의 중심이 x +2~4.5 mm(한 번은 18 mm)\n"
    "# 밀린 채 고정됐다. 0.85면 1.4 mm 안. 먼 오른쪽 구석의 45도 큐브 두 번은 이렇게 밀린 위치로 닫아 빈 집게가 됐다.\n"
    "# 큐브는 쥐기 전에 움직이지 않으므로 갱신을 덜 해도 마지막 위치가 맞다. 이전과 같게 하려면 --area-gate 0.6\n"
    "SLIP_RESTORE_S = 1.5        # 쥔 것으로 본 뒤 이 시간 안에 턱이 끝까지 닫히면(빈 집게) 큐브 위치를 쥐기 전 카메라 위치로 되돌린다 (0이면 끔)\n"
    "SLIP_RESTORE_NEAR_M = 0.040 # 그 사이 집게가 쥐기 전 위치에서 이 거리 안에 있을 때만 (옮기다 떨어뜨린 경우는 제외)\n"
    "# 12-19 실물 000925: 빈 집게가 될 때마다 큐브 위치가 집게 FK를 따라 목표 쪽으로 5~10 mm씩 끌려가(-40 -> -7 mm) 다시 집지 못했다.\n")
rep("""                if hold_cnt >= hold_enter_steps:
                    hold_state["on"] = True
""", """                if hold_cnt >= hold_enter_steps:
                    hold_state["on"] = True
                    hold_state["pre_xy"] = last_valid_xy.copy()
                    hold_state["t_on"] = time.monotonic()
""")
rep("""                why = "턱이 끝까지 닫힘 = 큐브가 빠짐" if jaw < HOLD_JAW_MIN_RAD else "턱이 열림 = 놓음"
                print(f"[HOLD] 해제 ({why}, 턱 {jaw:.2f} rad, t={time.monotonic() - t_policy:.1f}s). 카메라 검출로 돌아갑니다.", flush=True)
""", """                why = "턱이 끝까지 닫힘 = 큐브가 빠짐" if jaw < HOLD_JAW_MIN_RAD else "턱이 열림 = 놓음"
                print(f"[HOLD] 해제 ({why}, 턱 {jaw:.2f} rad, t={time.monotonic() - t_policy:.1f}s). 카메라 검출로 돌아갑니다.", flush=True)
                pre_xy = hold_state.get("pre_xy")
                if (jaw < HOLD_JAW_MIN_RAD and slip_restore_s > 0.0 and pre_xy is not None
                        and time.monotonic() - hold_state.get("t_on", 0.0) <= slip_restore_s
                        and float(np.linalg.norm(c_hold[:2] - pre_xy)) <= SLIP_RESTORE_NEAR_M):
                    last_valid_xy = pre_xy.copy()
                    print(f"[HOLD] 쥐자마자 빠짐: 큐브 위치를 쥐기 전 카메라 위치 ({pre_xy[0]*1000:.1f}, {pre_xy[1]*1000:+.1f}) mm로 되돌립니다.", flush=True)
""")
rep("                if det.area_px >= AREA_GATE_RATIO * ref_area and np.linalg.norm(xy_v - last_valid_xy) < 0.08:\n",
    "                if det.area_px >= area_gate * ref_area and np.linalg.norm(xy_v - last_valid_xy) < 0.08:\n")
rep("""        success_shrink = max(0.0, float(getattr(args, "success_shrink_mm", SUCCESS_SHRINK_M * 1000.0))) * 1e-3
""", """        success_shrink = max(0.0, float(getattr(args, "success_shrink_mm", SUCCESS_SHRINK_M * 1000.0))) * 1e-3
        area_gate = float(getattr(args, "area_gate", AREA_GATE_RATIO))
        slip_restore_s = max(0.0, float(getattr(args, "slip_restore_s", SLIP_RESTORE_S)))
        print(f"[CALIB] 가림 처리: 쥐기 전 검출 면적이 기준의 {area_gate*100:.0f}% 미만이면 위치를 갱신하지 않음, "
              f"빈 집게 복구 {'끔' if slip_restore_s <= 0 else f'{slip_restore_s:.1f}s 안에 빠지면 쥐기 전 위치로'}", flush=True)
""")
rep("""    p.add_argument("--loop-dt", """, """    p.add_argument("--area-gate", type=float, default=AREA_GATE_RATIO,
                   help="쥐기 전 카메라 위치 갱신에 필요한 검출 면적 비율 (기준 면적 대비, 12-18 이전 키트는 0.6)")
    p.add_argument("--slip-restore-s", type=float, default=SLIP_RESTORE_S,
                   help="쥔 뒤 이 시간 안에 빈 집게가 되면 쥐기 전 카메라 위치로 되돌림 (0이면 끔)")
    p.add_argument("--loop-dt", """)
open(p, 'w', encoding='utf-8').write(s); print('patched', p)
