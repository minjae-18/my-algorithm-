import csv
import inspect
import os
import time
import matplotlib

# GitHub Codespaces 등 GUI가 없는 환경에서도 그래프를 저장하도록 설정
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import minimize

# ==========================================
# 0. 공통 시뮬레이션 환경 설정
# ==========================================
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

M = 1000.0          # 차량 질량 (kg)
B = 50.0            # 주행 저항 계수 (N*s/m)
DT = 0.05           # 제어 주기 (50ms)
T_TOTAL = 15.0      # 총 시뮬레이션 시간 (s)
STEPS = int(T_TOTAL / DT)
TIME_ARR = np.linspace(0, T_TOTAL, STEPS)
DISTURBANCE_IDX = int(7.5 / DT)  # 7.5초 시점에 오르막 외란 발생

TARGET_V = 20.0     # 목표 속도 (20 m/s = 72 km/h)
DEFAULT_U_MIN, DEFAULT_U_MAX = -3000.0, 3000.0


def step_plant(v, u, d, u_min, u_max):
    """1차원 차량 물리 모델 (Euler 적분)"""
    u_clipped = float(np.clip(u, u_min, u_max))
    dv = (u_clipped - B * v + d) / M
    return v + dv * DT, u_clipped


# ==========================================
# 1. 제어기 구현 (PID / LQR / MPC)
# ==========================================
def run_pid(disturbance, u_min=DEFAULT_U_MIN, u_max=DEFAULT_U_MAX, steps=STEPS):
    v = 0.0
    integral = 0.0
    prev_error = TARGET_V - v
    Kp, Ki, Kd = 800.0, 120.0, 50.0

    v_hist, u_hist, exec_times = [], [], []
    for i in range(steps):
        t0 = time.perf_counter()
        error = TARGET_V - v
        integral += error * DT
        derivative = (error - prev_error) / DT
        u = Kp * error + Ki * integral + Kd * derivative
        prev_error = error
        t1 = time.perf_counter()

        v, u_real = step_plant(v, u, disturbance[i], u_min, u_max)
        v_hist.append(v)
        u_hist.append(u_real)
        exec_times.append((t1 - t0) * 1e6)  # us

    return np.array(v_hist), np.array(u_hist), np.array(exec_times)


def run_lqr(disturbance, u_min=DEFAULT_U_MIN, u_max=DEFAULT_U_MAX, steps=STEPS):
    # 확장 상태공간: x = [속도 오차, 오차 적분]^T
    A = np.array([[-B / M, 0.0], [1.0, 0.0]])
    B_mat = np.array([[1.0 / M], [0.0]])
    Q = np.diag([100.0, 10.0])
    R = np.array([[0.0001]])

    P = solve_continuous_are(A, B_mat, Q, R)
    K = np.linalg.inv(R) @ B_mat.T @ P

    v = 0.0
    int_e = 0.0
    v_hist, u_hist, exec_times = [], [], []
    for i in range(steps):
        t0 = time.perf_counter()
        e = v - TARGET_V
        int_e += e * DT
        x = np.array([e, int_e])
        u = float((-K @ x).item()) + B * TARGET_V
        t1 = time.perf_counter()

        v, u_real = step_plant(v, u, disturbance[i], u_min, u_max)
        v_hist.append(v)
        u_hist.append(u_real)
        exec_times.append((t1 - t0) * 1e6)  # us

    return np.array(v_hist), np.array(u_hist), np.array(exec_times)


def run_mpc(disturbance, horizon=10, u_min=DEFAULT_U_MIN, u_max=DEFAULT_U_MAX, steps=STEPS):
    v = 0.0
    v_hist, u_hist, exec_times = [], [], []
    u_init = np.zeros(horizon)
    bounds = [(u_min, u_max)] * horizon

    def cost_func(u_seq, v_curr):
        cost = 0.0
        v_pred = v_curr
        for k in range(horizon):
            v_pred = v_pred + ((u_seq[k] - B * v_pred) / M) * DT
            cost += 50.0 * (TARGET_V - v_pred) ** 2 + 0.0001 * (u_seq[k] ** 2)
        return cost

    for i in range(steps):
        t0 = time.perf_counter()
        res = minimize(cost_func, u_init, args=(v,), method="SLSQP", bounds=bounds)
        u = float(res.x[0])
        u_init = np.roll(res.x, -1)
        t1 = time.perf_counter()

        v, u_real = step_plant(v, u, disturbance[i], u_min, u_max)
        v_hist.append(v)
        u_hist.append(u_real)
        exec_times.append((t1 - t0) * 1e6)  # us

    return np.array(v_hist), np.array(u_hist), np.array(exec_times)


# ==========================================
# 2. 평가 지표 계산 함수 (4대 비교 기준)
# ==========================================
def calc_metrics(name, func, v_h, u_h, t_h, param_count, dependency):
    # 1. 주행 품질 (전반부 0~7.5s 가속 / 후반부 7.5~15s 외란 대응)
    v_first = v_h[:DISTURBANCE_IDX]
    v_second = v_h[DISTURBANCE_IDX:]

    overshoot = max(0.0, (np.max(v_first) - TARGET_V) / TARGET_V * 100.0)
    outside = np.where(np.abs(v_first - TARGET_V) > 0.02 * TARGET_V)[0]
    settling_time = TIME_ARR[outside[-1] + 1] if len(outside) > 0 and outside[-1] + 1 < DISTURBANCE_IDX else float("nan")

    max_drop = max(0.0, TARGET_V - np.min(v_second))
    ss_error = abs(TARGET_V - v_h[-1])
    iae = float(np.sum(np.abs(TARGET_V - v_h)) * DT)

    # 2. 에너지 효율
    energy = float(np.sum((u_h ** 2) * DT))

    # 3. 알고리즘 연산 비용
    avg_time_us = float(np.mean(t_h))
    wcet_us = float(np.max(t_h))

    # 4. 구현 난이도 (함수 코드 줄 수 자동 계산)
    loc = len([line for line in inspect.getsource(func).splitlines() if line.strip() and not line.strip().startswith("#")])

    return {
        "Controller": name,
        "Settling_Time(s)": round(settling_time, 3) if not np.isnan(settling_time) else "N/A",
        "Overshoot(%)": round(overshoot, 2),
        "Max_Drop(m/s)": round(max_drop, 2),
        "SS_Error(m/s)": round(ss_error, 2),
        "IAE": round(iae, 2),
        "Energy(N2s)": f"{energy:.2e}",
        "Avg_Time(us)": round(avg_time_us, 2),
        "WCET(us)": round(wcet_us, 2),
        "LOC": loc,
        "Params": param_count,
        "Dependency": dependency,
    }


# ==========================================
# 3. 실험 실행 및 시각화
# ==========================================
def run_experiment_a():
    """실험 A: 기본 주행(0~7.5s 가속) + 오르막 외란(7.5~15s)"""
    print("\n[실험 A] 기본 성능 및 외란 대응 비교 실행 중...")
    dist = np.zeros(STEPS)
    dist[DISTURBANCE_IDX:] = -1000.0

    # 실행 시간 신뢰도를 위해 PID/LQR은 10회 반복 평균, MPC는 3회 반복 평균 측정
    def benchmark(fn, repeats):
        all_t = []
        for _ in range(repeats):
            v_h, u_h, t_h = fn()
            all_t.append(t_h)
        return v_h, u_h, np.concatenate(all_t)

    pid_res = benchmark(lambda: run_pid(dist), repeats=10)
    lqr_res = benchmark(lambda: run_lqr(dist), repeats=10)
    mpc_res = benchmark(lambda: run_mpc(dist, horizon=10), repeats=3)

    rows = [
        calc_metrics("PID", run_pid, *pid_res, 3, "None (Pure Python)"),
        calc_metrics("LQR", run_lqr, *lqr_res, 3, "Plant Model + scipy.linalg"),
        calc_metrics("MPC (N=10)", run_mpc, *mpc_res, 3, "Plant Model + scipy.optimize"),
    ]

    # CSV 저장 및 터미널 출력
    csv_path = os.path.join(RESULTS_DIR, "exp_a_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    header = f"{'Controller':<12} | {'Ts(s)':<6} | {'OS(%)':<6} | {'Drop':<5} | {'SS_Err':<6} | {'IAE':<6} | {'Avg(us)':<9} | {'WCET(us)':<9} | {'LOC':<4}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['Controller']:<12} | {str(r['Settling_Time(s)']):<6} | {r['Overshoot(%)']:<6} | "
            f"{r['Max_Drop(m/s)']:<5} | {r['SS_Error(m/s)']:<6} | {r['IAE']:<6} | "
            f"{r['Avg_Time(us)']:<9} | {r['WCET(us)']:<9} | {r['LOC']:<4}"
        )

    # 그래프 저장
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for label, (v_h, u_h, _) in [("PID", pid_res), ("LQR", lqr_res), ("MPC (N=10)", mpc_res)]:
        ax1.plot(TIME_ARR, v_h, label=label, linewidth=2)
        ax2.plot(TIME_ARR, u_h, label=label, linewidth=1.8, alpha=0.85)

    ax1.axhline(TARGET_V, color="k", linestyle="--", label="Target (20 m/s)")
    ax1.axvline(7.5, color="r", linestyle=":", label="Hill Disturbance (-1000 N)")
    ax1.set_ylabel("Velocity (m/s)")
    ax1.set_title("Experiment A: Cruise Control (PID vs LQR vs MPC)")
    ax1.legend()
    ax1.grid(True)

    ax2.axvline(7.5, color="r", linestyle=":")
    ax2.set_ylabel("Control Force (N)")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp_a_comparison.png"), dpi=150)
    plt.close()


def run_experiment_b():
    """실험 B: MPC 예측 지평선(Horizon N) 증가에 따른 연산 시간 스케일링"""
    print("\n[실험 B] MPC 예측 길이(N)에 따른 연산 시간 증가 추이 측정 중...")
    horizons = [5, 10, 15, 20, 25]
    dist = np.zeros(60)
    avg_times, max_times = [], []

    for n in horizons:
        _, _, t_h = run_mpc(dist, horizon=n, steps=60)
        avg_times.append(np.mean(t_h) / 1000.0)  # ms
        max_times.append(np.max(t_h) / 1000.0)   # ms
        print(f"  MPC N={n:<2} -> Avg: {avg_times[-1]:.2f} ms, WCET: {max_times[-1]:.2f} ms")

    plt.figure(figsize=(8, 5))
    plt.plot(horizons, avg_times, marker="o", linewidth=2, label="Avg Execution Time (ms)")
    plt.plot(horizons, max_times, marker="s", linestyle="--", label="WCET / Max Time (ms)")
    plt.axhline(DT * 1000, color="r", linestyle=":", label=f"Real-time Deadline ({DT*1000:.0f} ms)")
    plt.xlabel("Prediction Horizon (N)")
    plt.ylabel("Execution Time per Step (ms)")
    plt.title("Experiment B: MPC Computational Scaling vs Real-time Deadline")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp_b_mpc_scaling.png"), dpi=150)
    plt.close()


def run_experiment_c():
    """실험 C: 엔진 출력 제한 강화(u_max=1200N) 시 PID 와인드업 vs MPC 제약조건 준수"""
    print("\n[실험 C] 엔진 출력 제한(1200N) 포화/와인드업 비교 실행 중...")
    dist = np.zeros(STEPS)
    u_lim = 1200.0

    pid_v, pid_u, _ = run_pid(dist, u_min=-u_lim, u_max=u_lim)
    lqr_v, lqr_u, _ = run_lqr(dist, u_min=-u_lim, u_max=u_lim)
    mpc_v, mpc_u, _ = run_mpc(dist, horizon=10, u_min=-u_lim, u_max=u_lim)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for label, v_h, u_h in [("PID (Windup)", pid_v, pid_u), ("LQR", lqr_v, lqr_u), ("MPC (Constrained)", mpc_v, mpc_u)]:
        ax1.plot(TIME_ARR, v_h, label=label, linewidth=2)
        ax2.plot(TIME_ARR, u_h, label=label, linewidth=1.8, alpha=0.85)

    ax1.axhline(TARGET_V, color="k", linestyle="--", label="Target (20 m/s)")
    ax1.set_ylabel("Velocity (m/s)")
    ax1.set_title("Experiment C: Actuator Saturation (u_max = 1200 N)")
    ax1.legend()
    ax1.grid(True)

    ax2.axhline(u_lim, color="r", linestyle=":", label="Max Engine Limit (1200 N)")
    ax2.set_ylabel("Control Force (N)")
    ax2.set_xlabel("Time (s)")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp_c_saturation.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    run_experiment_a()
    run_experiment_b()
    run_experiment_c()
    print(f"\n모든 실험 완료! 결과 파일이 '{RESULTS_DIR}/' 폴더에 저장되었습니다.")
