# 최종 보고서 목차 (TERM_PROJECT.pdf 3장 필수 내용 기준)

1. Task와 구현 방법
   - 선택 과제: Advanced 단일 큐브 Pick-and-place
   - 공통 시작·성공 조건 준수 방법 (config.yaml task 부분, success.py)
   - 시스템 구성 그림: 탑카메라 → cube_pose_node → policy_runner(관측→SAC→IK) → arm_io → 로봇
   - 관측 28차원 / Action 4차원 / Reward(staged) 설계와 이유
   - 실물 적용 방법: 같은 robot.py·observation.py 사용, 관절 속도 제한 일치, 카메라 보정
2. 시뮬레이션 결과: sim_10trials.csv 표 (Seed, 시작 배치, 성공 여부, 종료 원인, 시간) + 성공률
3. 비교실험: 기본(simple) vs 개선(staged + 시범), 같은 Seed 50회, 표·학습곡선·선택 이유
4. 문제 해결·분석: docs/problem_log.md 정리
5. 팀원별 기여 표: 담당 역할 / 실제 산출물 / 문제 해결·협업
