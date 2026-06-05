
import numpy as np
import math
import os

Tskin_set = 33.7 # neutral threshold for the mean skin temperature
Tcore_set = 36.8# neutral threshold for the core body temperature
Tfat_set = 36
Tmuscle_set = 36
Tcb_set = 36
Tar_set = 36
Tve_set = 36

C_SW = 170  # coefficient of sweating
C_DIL = 50  # coefficient of vasodilation
C_STR = 0.5  # coefficient of vasoconstriction
filename = 'Four model.csv'



def two_nodes_optimized(
    TDB,
    TR,
    V,
    RH,
    MET,
    CLO,
    body_position,
    length_time_simulation,  # length time simulation in minutes
    Tskin_set=Tskin_set,
    Tcore_set=Tcore_set,
    c_sw=C_SW,
    c_dil=C_DIL,
    c_str=C_STR,
    wme=0,
    body_surface_area=1.8258,  # body surface area in m2
    body_weight=74.4,  # body weight in kg
    p_atmospheric=101325,
    max_skin_blood_flow=90,
    max_sweating=500,
    calculate_ce=False,
    w_max=1,
    dt=60,
    save_csv=True,
    csv_name="F02-单节段多节点热量分析.csv"
):
    """Gagge two-node model with full intermediate variable logging."""

    # === 初始环境参数 ===
    tdb = TDB[0]
    tr = TR[0]
    v = V[0]
    rh = RH[0]
    met = MET[0]
    clo = CLO[0]

    # === 常量 ===
    met_factor = 58.2
    sbc = 0.000000056697  # Stefan-Boltzmann constant
    pressure_in_atmospheres = p_atmospheric / 101325.0
    alfa = 0.1
    temp_body_neutral = alfa * Tskin_set + (1 - alfa) * Tcore_set

    # === 初始化状态变量 ===
    t_skin = Tskin_set
    t_core = Tcore_set
    t_fat = Tfat_set
    t_muscle = Tmuscle_set
    t_cb= Tcb_set
    t_ar = Tar_set
    t_ve = Tve_set


    e_skin = 0.1 * met
    q_sensible = 0
    w = 0
    e_rsw = 0
    e_diff = 0
    e_max = 0
    m_rsw = 0
    q_res = 0
    e_req = 0
    r_ea = 0
    r_ecl = 0
    c_res = 0
    alfa = 0.1
    h2o=0
    h2o_max=35
    drip=0
    m_h2o=0
    # === 结果与日志 ===
    n_simulation = 0
    SET,T_CORE, T_SKIN, dT_CORE, dT_SKIN, W_SKIN = [], [], [], [], [], []
    debug_records = []
    met_shivering = 0
    re_bfb_sk = 18.9
    # === 仿真循环 ===
    while n_simulation < length_time_simulation:
        tdb = TDB[n_simulation]
        tr = TR[n_simulation]
        v = V[n_simulation]
        rh = RH[n_simulation]
        met = MET[n_simulation]
        clo = CLO[n_simulation]

        air_speed = max(v, 0.1)
        vapor_pressure = rh * np.exp(18.6686 - 4030.183 / (tdb + 235.0)) / 100
        r_clo = 0.155 * clo
        f_a_cl = 1.0 + 0.15 * clo
        lr = 2.2 / pressure_in_atmospheres
        rm = (met - wme) * met_factor
        m =  rm + met_shivering
        i_cl = 1.0 if clo == 0 else 0.45
        if not w_max:
            w_max = 0.38 * pow(air_speed, -0.29)
            if clo > 0:
                w_max = 0.59 * pow(air_speed, -0.08)

        h_cc = 3.0 * pow(pressure_in_atmospheres, 0.53)
        h_fc = 8.600001 * pow((air_speed * pressure_in_atmospheres), 0.53)
        h_cc = max(h_cc, h_fc)
        if not calculate_ce and met > 0.85:
            h_c_met = 5.66 * (met - 0.85) ** 0.39
            h_cc = max(h_cc, h_c_met)
        h_r = 4.7
        h_t = h_r + h_cc
        r_a = 1.0 / (f_a_cl * h_t)
        t_op = (h_r * tr + h_cc * tdb) / h_t
        i_a=1/h_t

        term = (r_clo + i_a/ f_a_cl)
        if clo <0.1:
            i_m=0.5
        else:
            i_m=0.38
        R_et = term * (1 / (16.5 * i_m)) * 1000
        R_et_corr = R_et
        # 呼吸散热
        q_res = 0.0023 * m * (44.0 - vapor_pressure)
        c_res = 0.0014 * m * (34.0 - tdb)

        n_simulation += 1
        iteration_limit = 150
        t_cl = (r_a * t_skin + 0.155 * clo * t_op) / (r_a + 0.155 * clo)
        n_iterations = 0
        tc_converged = False

        while not tc_converged:
            if body_position == "sitting":
                h_r = 4.0 * 0.95 * sbc * ((t_cl + tr) / 2.0 + 273.15) ** 3.0 * 0.7
            else:
                h_r = 4.0 * 0.95 * sbc * ((t_cl + tr) / 2.0 + 273.15) ** 3.0 * 0.73
            h_t = h_r + h_cc
            r_a = 1.0 / (f_a_cl * h_t)
            t_op = (h_r * tr + h_cc * tdb) / h_t
            t_cl_new = (r_a * t_skin + 0.155 * clo * t_op) / (r_a + 0.155 * clo)
            if abs(t_cl_new - t_cl) <= 0.01:
                tc_converged = True
            t_cl = t_cl_new
            n_iterations += 1
            if n_iterations > iteration_limit:
                raise StopIteration("Max iterations exceeded")


        m_cr = 0.92*rm
        m_ms = 0.05*rm+met_shivering
        m_fat = 0.01*rm
        m_sk = 0.017*rm


        BFB_core = 255.284
        BFB_muscle = (14.74+ met_shivering/1.163)
        BFB_fat = 3.5
        BFB_skin = re_bfb_sk

        BFB_cb  = BFB_skin+BFB_fat +BFB_muscle+BFB_core


        B_core =  BFB_core * 1.067 * (t_cb - t_core)
        B_muscle = BFB_muscle *1.067*(t_cb-t_muscle)
        B_fat = BFB_fat *1.067*(t_cb-t_fat)
        B_skin=BFB_skin *1.067*(t_cb-t_skin)

        B_cb = -BFB_core * 1.067 * (t_cb - t_core)-BFB_muscle *1.067*(t_cb-t_muscle)-BFB_fat *1.067*(t_cb-t_fat)-BFB_skin *1.067*(t_cb-t_skin)
        q_sensible = (t_skin - t_op) / (r_a + 0.155 * clo)
        H_cr_ms=(t_core-t_muscle)*14
        H_ms_fa=(t_muscle-t_fat)*26
        H_fa_skin=(t_fat-t_skin)*78
        s_cb = B_cb
        s_core = (m_cr + B_core - H_cr_ms)/body_surface_area - q_res - c_res - wme
        s_muscle = (m_ms +met_shivering + B_muscle + H_cr_ms - H_ms_fa)/body_surface_area
        s_fat = (m_fat + B_fat + H_ms_fa-H_fa_skin)/body_surface_area

        s_skin = (m_sk + B_skin + H_fa_skin)/body_surface_area - q_sensible - e_skin/body_surface_area

        tc_sk = 0.97 * 3.73
        tc_cr = 0.97 * 25.07
        tc_fat= 0.97*11.16
        tc_muscle = 0.97*31.97
        tc_cb = 7.196*1000

        d_t_cb = s_cb  / (tc_cb * dt)



        d_t_sk = (s_skin * body_surface_area) / (tc_sk * dt)
        d_t_cr = (s_core * body_surface_area) / (tc_cr * dt)
        d_t_ms = (s_muscle * body_surface_area) / (tc_muscle * dt)
        d_t_fa = (s_fat * body_surface_area) / (tc_fat * dt)
        d_t_cr = np.where(np.abs(d_t_cr) < 0.002, 0, d_t_cr)


        t_skin += d_t_sk
        t_core += d_t_cr
        t_muscle += d_t_ms
        t_fat += d_t_fa
        t_cb += d_t_cb

        # 控制信号
        sk_sig = t_skin - Tskin_set
        warm_sk = (sk_sig > 0) * sk_sig
        colds = ((-1.0 * sk_sig) > 0) * (-1.0 * sk_sig)
        c_reg_sig = t_core - Tcore_set
        c_warm = (c_reg_sig > 0) * c_reg_sig
        c_cold = ((-1.0 * c_reg_sig) > 0) * (-1.0 * c_reg_sig)
        re_bfb_sk = (20+ c_dil * c_warm) / (1 + c_str * colds)

        r_ea = 1.0 / (lr * f_a_cl * h_cc)
        r_ecl = 0.155 * clo / (lr * i_cl)

        met_shivering = 19.4 * colds * c_cold

        dt = 60.0
        H2O_MAX = 35.0
        LAMBDA_H2O = 2430.0


        p_sk_sat = math.exp(
            18.6686 - 4030.183 / (t_skin + 235.0)
        ) / 1000.0


        if clo < 0.1:

            sig_sweat = 371.2 * c_warm + 33.64 * warm_sk
            sig_sweat = max(sig_sweat, 0)
            e_sw = sig_sweat * 2 ** ((sk_sig) / 10)
            e_sw = max(e_sw, 0)

            e_max = (math.exp(18.6686 - 4030.183 / (t_skin + 235.0)) - vapor_pressure) / (r_ea + r_ecl)

            w = 0.06 + 0.94 * (e_sw / e_max)
            w = min(w, 1)
            e_skin = w * e_max



        else:

            e_max = (math.exp(18.6686 - 4030.183 / (t_skin + 235.0)) - vapor_pressure) / R_et_corr
            e_max = max(e_max, 0.0)

            # regulatory sweating
            sig_sweat = 371.2 * c_warm + 33.64 * warm_sk
            sig_sweat = max(sig_sweat, 0.0)

            e_sw = sig_sweat * 2 ** (sk_sig / 10.0)
            e_sw = max(e_sw, 0.0)
            e_sw = min(e_sw, max_sweating)

            # skin water-based wettedness
            w_sw_old = min(max(m_h2o / H2O_MAX, 0.0), 0.85)

            # sweating efficiency
            if w_sw_old < 0.5:
                r_sw = 1.0
            else:
                r_sw = 1.0 - 0.5 * w_sw_old ** 2

            r_sw = max(r_sw, 0.0)


            if e_sw <= e_max:

                # all sweat can evaporate directly
                e_rew = e_sw

                # no sweat accumulation
                e_store = 0.0

            else:

                # evaporation limited
                e_rew = r_sw * e_sw
                e_rew = min(e_rew, e_max)

                # only surplus sweat enters storage
                e_store = max(e_sw - e_rew, 0.0)

            # evaporation from stored water
            remaining_capacity = max(e_max - e_rew, 0.0)

            if m_h2o > 0:
                e_storage = min(
                    m_h2o * LAMBDA_H2O / dt,
                    remaining_capacity
                )
            else:
                e_storage = 0.0

            # diffusive evaporation
            remaining_capacity = max(
                e_max - e_rew - e_storage,
                0.0
            )

            e_diff = 0.06 * remaining_capacity

            # total evaporative heat loss
            e_skin = e_rew + e_storage + e_diff
            e_skin = min(e_skin, e_max)

            # update skin water only when storage exists
            if e_store > 0 or m_h2o > 0:

                dm_h2o_dt = (
                                    e_store - e_storage
                            ) / LAMBDA_H2O

                m_h2o += dm_h2o_dt * dt

            else:

                dm_h2o_dt = 0.0
                m_h2o = 0.0
            # dripping
            drip = 0.0

            if m_h2o > H2O_MAX:
                overflow = m_h2o - H2O_MAX
                drip = overflow / dt
                m_h2o = H2O_MAX

            m_h2o = max(m_h2o, 0.0)

            w_sw = min(
                max(m_h2o / H2O_MAX, 0.0),
                0.85
            )

        # --- 标准环境 SET 等（保持原样） ---
        q_skin = q_sensible + e_skin
        k_clo = 0.25
        p_s_sk = math.exp(18.6686 - 4030.183 / (t_skin + 235.0))

        h_r_s = h_r
        h_c_s = 3.0 * pow(pressure_in_atmospheres, 0.53)
        if not calculate_ce and met > 0.85:
            h_c_met = 5.66 * (met - 0.85) ** 0.39
            h_c_s = max(h_c_s, h_c_met)

        h_t_s = h_c_s + h_r_s
        r_clo_s = (1.33 / (met + 0.74)) - 0.095
        r_cl_s = 0.155 * r_clo_s
        f_a_cl_s = 1.0 + k_clo * r_clo_s
        f_cl_s = 1.0 / (1.0 + 0.155 * f_a_cl_s * h_t_s * r_clo_s)
        i_m_s = 0.45
        i_cl_s = i_m_s * h_c_s / h_t_s * (1 - f_cl_s) / (h_c_s / h_t_s - f_cl_s * i_m_s)
        r_a_s = 1.0 / (f_a_cl_s * h_t_s)
        r_ea_s = 1.0 / (lr * f_a_cl_s * h_c_s)
        r_ecl_s = r_cl_s / (lr * i_cl_s)
        h_d_s = 1.0 / (r_a_s + r_cl_s)
        h_e_s = 1.0 / (r_ea_s + r_ecl_s)
        delta = 0.0001
        dx = 100.0
        set_old = round(t_skin - q_skin / h_d_s, 2)
        while abs(dx) > 0.01:
            err_1 = (
                    q_skin
                    - h_d_s * (t_skin - set_old)
                    - w
                    * h_e_s
                    * (p_s_sk - 0.5 * (math.exp(18.6686 - 4030.183 / (set_old + 235.0))))
            )
            err_2 = (
                    q_skin
                    - h_d_s * (t_skin - (set_old + delta))
                    - w
                    * h_e_s
                    * (
                            p_s_sk
                            - 0.5 * (math.exp(18.6686 - 4030.183 / (set_old + delta + 235.0)))
                    )
            )
            _set = set_old - delta * err_1 / (err_2 - err_1)
            dx = _set - set_old
            set_old = _set
        # 保存当前步
        T_CORE.append(t_core)
        T_SKIN.append(t_skin)
        dT_CORE.append(float(d_t_cr))
        dT_SKIN.append(float(d_t_sk))
        W_SKIN.append(w)
        SET.append(_set)


        debug_records.append({

            # ====== 基本索引 ======
            "step": n_simulation,
            "dt": dt,



            # ====== 环境参数 ======
            "tdb": tdb,
            "tr": tr,
            "v": v,
            "rh": rh,
            "met": met,
            "clo": clo,
            "air_speed": air_speed,
            "vapor_pressure": vapor_pressure,
            "pressure_atm": pressure_in_atmospheres,

            # ====== 服装 / 换热参数 ======
            "r_clo": r_clo,
            "f_a_cl": f_a_cl,
            "r_a": r_a,
            "i_cl": i_cl,
            "lr": lr,
            "h_cc": h_cc,
            "h_r": h_r,
            "h_t": h_t,
            "t_op": t_op,
            "t_cl": t_cl,

            # ====== 体温状态变量 ======
            "t_skin": t_skin,
            "t_core": t_core,
            "t_muscle": t_muscle,
            "t_fat": t_fat,
            "t_cb": t_cb,
            "t_ar": t_ar,
            "t_ve": t_ve,

            # ====== 代谢 ======
            "rm": rm,
            "m_total": m,
            "m_cr": m_cr,
            "m_ms": m_ms,
            "m_fat": m_fat,
            "m_sk": m_sk,
            "met_shivering": met_shivering,

            # ====== 血流量 ======
            "bf_skin_regulated": re_bfb_sk,
            "BFB_core": BFB_core,
            "BFB_muscle": BFB_muscle,
            "BFB_fat": BFB_fat,
            "BFB_skin": BFB_skin,

            "BFB_cb": BFB_cb,

            # ====== 血流换热 ======
            "B_core": B_core,
            "B_muscle": B_muscle,
            "B_fat": B_fat,
            "B_skin": B_skin,

            "B_cb": B_cb,

            # ====== 组织传导换热 ======
            "H_cr_ms": H_cr_ms,
            "H_ms_fa": H_ms_fa,
            "H_fa_skin": H_fa_skin,


            # ====== 呼吸散热 ======
            "q_res": q_res,
            "c_res": c_res,

            # ====== 显热 & 潜热 ======
            "q_sensible": q_sensible,
            "e_skin": e_skin,
            "e_max": e_max,
            "e_rsw":e_sw,
            "e_diff": e_diff,
            "w": w,

            # ====== 出汗控制 ======
            #"SWEAT": SWEAT,
            "w_max": w_max,

            # ====== 热平衡残差（最重要） ======
            "s_core": s_core,
            "s_skin": s_skin,
            "s_muscle": s_muscle,
            "s_fat": s_fat,

            "s_cb": s_cb,

            # ====== 热容 ======
            "tc_core": tc_cr,
            "tc_skin": tc_sk,
            "tc_muscle": tc_muscle,
            "tc_fat": tc_fat,


            "tc_cb": tc_cb,

            # ====== 温度变化率 ======
            "dT_core": float(d_t_cr),
            "dT_skin": float(d_t_sk),
            "dT_muscle": float(d_t_ms),
            "dT_fat": float(d_t_fa),


            "dT_cb": float(d_t_cb),

            # ====== 控制信号 ======
            "sk_sig": sk_sig,
            "c_reg_sig": c_reg_sig,
            "warm_sk": warm_sk,
            "cold_sk": colds,
            "warm_core": c_warm,
            "cold_core": c_cold,

        })

    # === 保存所有中间变量到 CSV ===
    if save_csv:
        df = pd.DataFrame(debug_records)
        df.to_csv(csv_name, index=False)
        print(f"✅ Full intermediate variables saved to {csv_name}")

    return T_CORE, T_SKIN, dT_CORE, dT_SKIN, W_SKIN,SET


import pandas as pd


def run_models(
    df: pd.DataFrame,
    position: str = "sitting"
) -> pd.DataFrame:
    """
    运行 two_nodes_optimized 模型，并返回补充计算结果后的 DataFrame。
    """
    result = df.copy()

    # 相对风速修正
    result["VA"] = result.apply(
        lambda row: row["VA"] if row["MET"] <= 1 else row["VA"] + 0.3 * (row["MET"] - 1),
        axis=1,
    )

    # 动态服装热阻修正
    result["CLO"] = result.apply(
        lambda row: row["CLO"] if row["MET"] <= 1.2 else row["CLO"] * (0.6 + 0.4 / row["MET"]),
        axis=1,
    )

    simulation_length = len(result)

    model = two_nodes_optimized(
        result["TA"].tolist(),
        result["TR"].tolist(),
        result["VA"].tolist(),
        result["RH"].tolist(),
        result["MET"].tolist(),
        result["CLO"].tolist(),
        body_position=position,
        length_time_simulation=simulation_length,
    )

    result["Tcore"] = model[0]
    result["Tskmean"] = model[1]
    result["Wskin"] = model[4]
    result["SET"] = model[5]
    result["DTcore"] = result["Tcore"] - Tcore_set
    result["DTskmean"] = result["Tskmean"] - Tskin_set
    result["Tskin"] = result["Tskmean"]

    return result


def check_ta_tr_consistency(df: pd.DataFrame) -> None:
    """
    检查 TA 和 TR 是否一致，并输出不一致的工况编号。
    """
    diff_nos = df.loc[df["TA"] != df["TR"], "No"].unique()

    if len(diff_nos) > 0:
        print("TA 和 TR 不一致的 No：")
        print(diff_nos)
    else:
        print("TA 和 TR 的数值完全一致。")


def main():
    input_file = os.path.join("data", "origin_data_1min.xlsx")
    output_file = os.path.join("data", filename)
    conditions = ["Yang0.02"]
    source_df = pd.read_excel(input_file)[
        ["No", "time", "TA", "TR", "VA", "RH", "MET", "CLO", "TSV"]
    ]
    duration = 60
    prelude_df = pd.concat([source_df.iloc[[0]]] * duration, ignore_index=True)

    check_ta_tr_consistency(source_df)

    result_list = []

    for condition in conditions:
        condition_df = source_df[source_df["No"] == condition].copy()
        merged_df = pd.concat([prelude_df, condition_df], ignore_index=True)

        start_time = -60
        merged_df["time"] = range(start_time, start_time + len(merged_df))

        result_df = run_models(merged_df)
        result_df["Condition"] = condition
        result_list.append(result_df)

    final_df = pd.concat(result_list, ignore_index=True)
    final_df.to_csv(output_file, index=False)


if __name__ == "__main__":
    main()
