import streamlit as st
import numpy as np
import pandas as pd
import requests
import pickle
from datetime import datetime, timedelta
import plotly.graph_objects as go

# ──────────────────────────────────────────
# 페이지 설정
# ──────────────────────────────────────────
st.set_page_config(
    page_title="AI 기온 예보",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@300;400;500;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Noto Sans KR', sans-serif;
}
.block-container { padding: 2rem 2.5rem; }

.weather-header {
    background: linear-gradient(135deg, #1a1f3a 0%, #2d3561 50%, #1a3a5c 100%);
    border-radius: 20px;
    padding: 2.5rem;
    margin-bottom: 1.5rem;
    color: white;
    position: relative;
    overflow: hidden;
}
.weather-header::before {
    content: "";
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    border-radius: 50%;
    background: rgba(255,255,255,0.04);
}
.weather-header::after {
    content: "";
    position: absolute;
    bottom: -40px; left: 40px;
    width: 140px; height: 140px;
    border-radius: 50%;
    background: rgba(255,255,255,0.03);
}
.header-title {
    font-size: 1.9rem;
    font-weight: 700;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.header-sub {
    font-size: 0.85rem;
    opacity: 0.6;
    font-weight: 300;
    font-family: 'DM Mono', monospace;
}

.metric-card {
    background: white;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    border: 1px solid #eef0f5;
    box-shadow: 0 2px 12px rgba(0,0,0,0.05);
    text-align: center;
}
.metric-label {
    font-size: 0.75rem;
    color: #8a92a0;
    font-weight: 500;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #1a1f3a;
    font-family: 'DM Mono', monospace;
    line-height: 1.1;
}
.metric-sub {
    font-size: 0.8rem;
    color: #a0a8b8;
    margin-top: 0.2rem;
}

.status-box {
    background: #f0f7ff;
    border-left: 4px solid #3b6fd4;
    border-radius: 0 10px 10px 0;
    padding: 0.9rem 1.2rem;
    font-size: 0.85rem;
    color: #2d4a8a;
    margin-bottom: 1rem;
}
.error-box {
    background: #fff0f0;
    border-left: 4px solid #e05a5a;
    border-radius: 0 10px 10px 0;
    padding: 0.9rem 1.2rem;
    font-size: 0.85rem;
    color: #8a2020;
    margin-bottom: 1rem;
}

.stButton > button {
    background: linear-gradient(135deg, #2d3561, #3b6fd4);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.65rem 2rem;
    font-size: 0.95rem;
    font-weight: 600;
    font-family: 'Noto Sans KR', sans-serif;
    cursor: pointer;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88; }

.stSelectbox > div > div {
    border-radius: 10px;
    border-color: #dde2ee;
}

.hour-table {
    font-family: 'DM Mono', monospace;
    font-size: 0.88rem;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────
# 상수 정의
# ──────────────────────────────────────────
SEQ_LEN = 24
FEATURE_COLS = [
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "TA_lag_1h", "TA_lag_2h", "TA_lag_3h", "TA_lag_6h",
    "TA_lag_12h", "TA_lag_24h",
    "TA_roll_mean_6h", "TA_roll_std_6h", "TA_roll_mean_24h",
    "diurnal_range", "HM", "WS",
    "TA_lag_48h", "TA_lag_168h",
    "TA_diff_1h", "TA_diff_3h", "TA_diff_6h",
    "season",
    "PA_lag_1h", "PA_diff_3h",
    "TD_lag_1h", "TA_TD_diff",
]

# 도시별: (격자 nx, 격자 ny, ASOS 관측소 번호)
# 성남은 전용 ASOS 관측소가 없어 가장 가까운 수원(119) 사용
CITIES = {
    "서울": (60, 127, "108"),
    "성남": (63, 124, "119"),
    "부산": (98, 76, "159"),
    "대구": (89, 90, "143"),
    "인천": (55, 124, "112"),
    "광주": (58, 74, "156"),
    "대전": (67, 100, "133"),
}

# ──────────────────────────────────────────
# numpy LSTM 순전파 (TensorFlow 불필요)
# ──────────────────────────────────────────
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def lstm_cell(x, h, c, W, U, b):
    z = x @ W + h @ U + b
    units = W.shape[1] // 4
    i = sigmoid(z[..., :units])
    f = sigmoid(z[..., units:2*units])
    g = np.tanh(z[..., 2*units:3*units])
    o = sigmoid(z[..., 3*units:])
    c_new = f * c + i * g
    h_new = o * np.tanh(c_new)
    return h_new, c_new

def lstm_predict_numpy(x_seq, weights):
    """
    x_seq: (seq_len, features) numpy array
    weights: Colab에서 저장한 layer별 가중치 딕셔너리
    반환: 스칼라 예측값 (스케일된 상태)
    """
    layer_names = list(weights.keys())

    # Layer 1: LSTM(128, return_sequences=True)
    W1, U1, b1 = weights[layer_names[0]]
    units1 = W1.shape[1] // 4
    h1 = np.zeros(units1)
    c1 = np.zeros(units1)
    seq_out = []
    for t in range(len(x_seq)):
        h1, c1 = lstm_cell(x_seq[t], h1, c1, W1, U1, b1)
        seq_out.append(h1.copy())

    # Layer 2: LSTM(64, return_sequences=False)
    W2, U2, b2 = weights[layer_names[1]]
    units2 = W2.shape[1] // 4
    h2 = np.zeros(units2)
    c2 = np.zeros(units2)
    for t in range(len(seq_out)):
        h2, c2 = lstm_cell(seq_out[t], h2, c2, W2, U2, b2)

    # Dense(32, relu)
    W3, b3 = weights[layer_names[2]]
    out = np.maximum(0, h2 @ W3 + b3)

    # Dense(1, linear)
    W4, b4 = weights[layer_names[3]]
    out = out @ W4 + b4

    return float(out.ravel()[0])

# ──────────────────────────────────────────
# 모델 로딩 (캐시)
# ──────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        with open("models/lstm_weights.pkl", "rb") as f:
            lstm_w = pickle.load(f)
        from xgboost import XGBRegressor
        xgb = XGBRegressor()
        xgb.load_model("models/xgb_model.json")
        with open("models/lgb_model.pkl", "rb") as f:
            lgb = pickle.load(f)
        with open("models/rf_model.pkl", "rb") as f:
            rf = pickle.load(f)
        with open("models/meta_model.pkl", "rb") as f:
            meta = pickle.load(f)
        with open("models/scaler_X.pkl", "rb") as f:
            scX = pickle.load(f)
        with open("models/scaler_y.pkl", "rb") as f:
            scY = pickle.load(f)
        return lstm_w, xgb, lgb, rf, meta, scX, scY
    except FileNotFoundError as e:
        return None, None, None, None, None, None, None

# ──────────────────────────────────────────
# 피처 엔지니어링 (학습 시와 동일한 26개 피처)
# ──────────────────────────────────────────
def build_features(df):
    df = df.copy().sort_values("datetime").reset_index(drop=True)
    df["hour"] = df["datetime"].dt.hour
    df["month"] = df["datetime"].dt.month

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # lag 피처 (48h, 168h 포함)
    for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
        df[f"TA_lag_{lag}h"] = df["TA"].shift(lag)

    df["TA_roll_mean_6h"] = df["TA"].shift(1).rolling(6).mean()
    df["TA_roll_std_6h"] = df["TA"].shift(1).rolling(6).std()
    df["TA_roll_mean_24h"] = df["TA"].shift(1).rolling(24).mean()

    # 변화량 피처
    df["TA_diff_1h"] = df["TA"] - df["TA"].shift(1)
    df["TA_diff_3h"] = df["TA"] - df["TA"].shift(3)
    df["TA_diff_6h"] = df["TA"] - df["TA"].shift(6)

    daily = df.groupby(df["datetime"].dt.date)["TA"].agg(["max", "min"])
    daily["diurnal_range"] = daily["max"] - daily["min"]
    df["date"] = df["datetime"].dt.date
    df = df.merge(daily[["diurnal_range"]], left_on="date", right_index=True, how="left")

    # 계절 (0=겨울, 1=봄, 2=여름, 3=가을)
    df["season"] = df["month"].map(
        {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
         6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    )

    # PA(기압)/TD(이슬점)는 단기예보 API에서 수집 불가
    # → raw 0.0으로 채우고, scaled 공간에서 평균(0.0)으로 교정 (patch_pa_td)
    df["PA_lag_1h"] = 0.0
    df["PA_diff_3h"] = 0.0
    df["TD_lag_1h"] = 0.0
    df["TA_TD_diff"] = 0.0

    # ASOS 8일치 수집으로 168h lag까지 실데이터 확보
    # 그래도 맨 앞부분은 NaN이므로 보수적으로 보완 후 제거
    for col in ["TA_lag_48h", "TA_lag_168h"]:
        if len(df):
            df[col] = df[col].fillna(df["TA"].iloc[0])

    return df.dropna(subset=[c for c in FEATURE_COLS
                             if c not in ("TA_lag_48h", "TA_lag_168h")])


def patch_pa_td(scaled, feature_cols):
    """
    PA/TD 피처를 scaled 공간에서 평균(0.0)으로 교정.
    raw 0이 그대로 transform되면 -200σ 수준의 극단값이 되어
    모델이 '초저기압 한파'로 오판함 → 반드시 transform 이후에 교정.
    """
    idx = {c: i for i, c in enumerate(feature_cols)}
    for col in ["PA_lag_1h", "PA_diff_3h", "TD_lag_1h", "TA_TD_diff"]:
        scaled[:, idx[col]] = 0.0
    return scaled

# ──────────────────────────────────────────
# 데이터 수집: ASOS 시간별 실측 (1h 간격, 최근 8일)
#   + 초단기실황으로 최근 6시간 보강
# 학습 데이터(ASOS 1h)와 동일한 해상도 → 평탄화 문제 해결
# ──────────────────────────────────────────
@st.cache_data(ttl=1800)
def fetch_recent_obs(nx, ny, stn_id, kma_key, asos_key):
    """
    1단계: ASOS(kma_sfctm3.php)로 최근 8일치 1시간 간격 실측 수집
            → 168h(일주일) lag까지 실제 데이터 확보
    2단계: 초단기실황으로 최근 6시간 덮어쓰기 (가장 신선한 관측)
    """
    from datetime import datetime, timedelta
    now = datetime.now()

    # ── 1단계: ASOS 8일치 (1시간 간격) ──
    tm1 = (now - timedelta(days=8)).strftime("%Y%m%d%H%M")
    tm2 = now.strftime("%Y%m%d%H%M")
    url = "https://apihub.kma.go.kr/api/typ01/url/kma_sfctm3.php"
    params = {"tm1": tm1, "tm2": tm2, "stn": stn_id,
              "help": 0, "authKey": asos_key}

    df = None
    try:
        res = requests.get(url, params=params, timeout=15)
        lines = [l for l in res.text.split("\n")
                 if not l.startswith("#") and l.strip()]
        if lines:
            cols = ["datetime","stn","WD","WS","GST_WD","GST_WS","GST_TM",
                    "PA","PS","PT","PR","TA","TD","HM","PV","RN","RN_DAY",
                    "RN_JUN","RN_INT","SD_HR3","SD_DAY","SD_TOT","WC","WP",
                    "WW","CA_TOT","CA_MID","CH_MIN","CT","CT_TOP","CT_MID",
                    "CT_LOW","VS","SS","SI","ST_GD","TS","TE_005","TE_010",
                    "TE_020","TE_030","ST_SEA","WH","BF","IR","IX"]
            rows = [l.split() for l in lines]
            df = pd.DataFrame(rows, columns=cols[:len(rows[0])])
            df["datetime"] = pd.to_datetime(df["datetime"], format="%Y%m%d%H%M")
            for c in ["TA", "HM", "WS"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df[["datetime", "TA", "HM", "WS"]]
            df = df.replace([-9.0, -99.0, -999.0], np.nan)
            df = df.dropna(subset=["TA"])
            df = df.sort_values("datetime").reset_index(drop=True)
    except Exception:
        df = None

    if df is None or len(df) < SEQ_LEN:
        return None

    # ── 2단계: 초단기실황으로 최근 6시간 덮어쓰기 ──
    for h in range(6, 0, -1):
        dt = now - timedelta(hours=h)
        url2 = "http://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst"
        params2 = {
            "serviceKey": kma_key,
            "pageNo": 1, "numOfRows": 50,
            "dataType": "JSON",
            "base_date": dt.strftime("%Y%m%d"),
            "base_time": f"{dt.hour:02d}00",
            "nx": nx, "ny": ny
        }
        try:
            items = requests.get(url2, params=params2, timeout=6).json()
            items = items["response"]["body"]["items"]["item"]
            obs = {}
            for it in items:
                if it["category"] == "T1H": obs["TA"] = float(it["obsrValue"])
                if it["category"] == "REH": obs["HM"] = float(it["obsrValue"])
                if it["category"] == "WSD": obs["WS"] = float(it["obsrValue"])
            if "TA" not in obs:
                continue
            target = dt.replace(minute=0, second=0, microsecond=0)
            mask = df["datetime"] == target
            if mask.any():
                for k, v in obs.items():
                    df.loc[mask, k] = v
            else:
                new_row = {"datetime": target, **obs}
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        except Exception:
            continue

    df = df.sort_values("datetime").reset_index(drop=True)
    df[["HM", "WS"]] = df[["HM", "WS"]].ffill().bfill()
    return df

# ──────────────────────────────────────────
# 예측 함수 (재귀적 24스텝 — lag 버퍼 정확 참조)
# ──────────────────────────────────────────
def predict_tomorrow(df_raw, models):
    lstm_w, xgb_m, lgb_m, rf_m, meta_m, scX, scY = models

    df_feat = build_features(df_raw)
    if df_feat.empty or len(df_feat) < 6:
        return None, f"피처 생성 후 데이터가 부족합니다 (수집: {len(df_feat)}행 / 최소 6행 필요)"

    # 수집량이 SEQ_LEN 미만이면 반복 패딩으로 보완
    if len(df_feat) < SEQ_LEN:
        repeat_times = (SEQ_LEN // len(df_feat)) + 1
        df_feat = pd.concat([df_feat] * repeat_times, ignore_index=True).iloc[-SEQ_LEN:]

    # 사용 가능한 피처 컬럼만 선택
    available = [c for c in FEATURE_COLS if c in df_feat.columns]
    if len(available) < len(FEATURE_COLS):
        missing = set(FEATURE_COLS) - set(available)
        return None, f"피처 누락: {missing}"

    idx = {c: i for i, c in enumerate(FEATURE_COLS)}

    # transform 후 PA/TD를 평균(0.0)으로 교정 (-200σ 한파 버그 방지)
    history_sc = patch_pa_td(
        scX.transform(df_feat[FEATURE_COLS].values), FEATURE_COLS
    )

    # 실측 기반 scaled TA 버퍼
    # history_sc의 TA_lag_1h 컬럼 = 각 시각의 1시간 전 TA(scaled)
    # → 한 칸 당겨서 "각 시각의 TA" 시계열 버퍼로 구성
    sc_buf = list(history_sc[1:, idx["TA_lag_1h"]])
    sc_buf.append(history_sc[-1, idx["TA_lag_1h"]])

    predictions_sc = []

    # 내일 00시부터 시작하는 실제 시각 계산
    from datetime import datetime, timedelta
    tomorrow_start = (datetime.now() + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    # vstack 반복 대신 list 누적 (속도 개선)
    history_list = list(history_sc)

    for step in range(24):
        hist_arr = np.array(history_list)
        seq = hist_arr[-SEQ_LEN:]
        tree_row = hist_arr[-1].reshape(1, -1)
        tree_df = pd.DataFrame(tree_row, columns=FEATURE_COLS)

        # 베이스 모델 예측
        p_lstm = lstm_predict_numpy(seq, lstm_w)
        p_xgb = xgb_m.predict(tree_row)[0]
        p_lgb = lgb_m.predict(tree_df)[0]   # DataFrame 입력 → 경고 제거
        p_rf = rf_m.predict(tree_row)[0]

        # 메타 모델 스태킹
        stack = np.array([[p_lstm, p_xgb, p_lgb, p_rf]])
        final_sc = meta_m.predict(stack)[0]
        predictions_sc.append(final_sc)

        # 예측값을 버퍼에 추가
        sc_buf.append(final_sc)
        N = len(sc_buf)

        def get(h):
            """h시간 전 scaled TA (버퍼 범위 초과 시 가장 오래된 값)"""
            i = N - h
            return sc_buf[i] if i >= 0 else sc_buf[0]

        # 다음 스텝 피처 구성
        next_row = hist_arr[-1].copy()
        next_dt = tomorrow_start + timedelta(hours=step + 1)

        # 시간/월 피처 (실제 예측 시각 기준)
        next_row[idx["hour_sin"]] = np.sin(2 * np.pi * next_dt.hour / 24)
        next_row[idx["hour_cos"]] = np.cos(2 * np.pi * next_dt.hour / 24)
        next_row[idx["month_sin"]] = np.sin(2 * np.pi * next_dt.month / 12)
        next_row[idx["month_cos"]] = np.cos(2 * np.pi * next_dt.month / 12)

        # lag 피처 — 버퍼에서 정확한 시간으로 참조 (cascade 버그 수정)
        for h, col in [(1, "TA_lag_1h"), (2, "TA_lag_2h"), (3, "TA_lag_3h"),
                       (6, "TA_lag_6h"), (12, "TA_lag_12h"), (24, "TA_lag_24h"),
                       (48, "TA_lag_48h"), (168, "TA_lag_168h")]:
            next_row[idx[col]] = get(h)

        # 변화량 피처
        next_row[idx["TA_diff_1h"]] = get(1) - get(2)
        next_row[idx["TA_diff_3h"]] = get(1) - get(4)
        next_row[idx["TA_diff_6h"]] = get(1) - get(7)

        # 롤링 피처
        buf_6h = [get(h) for h in range(1, 7)]
        buf_24h = [get(h) for h in range(1, 25)]
        next_row[idx["TA_roll_mean_6h"]] = np.mean(buf_6h)
        next_row[idx["TA_roll_std_6h"]] = np.std(buf_6h)
        next_row[idx["TA_roll_mean_24h"]] = np.mean(buf_24h)
        next_row[idx["diurnal_range"]] = max(buf_24h) - min(buf_24h)

        # PA/TD는 항상 평균(0.0) 유지
        next_row[idx["PA_lag_1h"]] = 0.0
        next_row[idx["PA_diff_3h"]] = 0.0
        next_row[idx["TD_lag_1h"]] = 0.0
        next_row[idx["TA_TD_diff"]] = 0.0

        history_list.append(next_row)

    temps = scY.inverse_transform(
        np.array(predictions_sc).reshape(-1, 1)
    ).ravel()

    return temps, None

# ──────────────────────────────────────────
# UI 렌더링
# ──────────────────────────────────────────

# 헤더
tomorrow_str = (datetime.now() + timedelta(days=1)).strftime("%Y년 %m월 %d일")
st.markdown(f"""
<div class="weather-header">
    <div class="header-title">🌡️ AI 기온 예보</div>
    <div class="header-sub">
        LSTM · XGBoost · LightGBM · RandomForest → 스태킹 앙상블 &nbsp;|&nbsp; {datetime.now().strftime('%Y-%m-%d %H:%M')} 기준
    </div>
</div>
""", unsafe_allow_html=True)

# 사이드바: 설정
with st.sidebar:
    st.markdown("### ⚙️ 설정")
    city_name = st.selectbox("도시 선택", list(CITIES.keys()))
    nx, ny, stn_id = CITIES[city_name]
    try:
        kma_key = st.secrets["KMA_API_KEY"]
    except Exception:
        st.error("⚠️ Streamlit Secrets에 KMA_API_KEY가 설정되지 않았습니다.")
        st.stop()
    try:
        asos_key = st.secrets["ASOS_API_KEY"]
    except Exception:
        st.error("⚠️ Streamlit Secrets에 ASOS_API_KEY가 설정되지 않았습니다. "
                 "(apihub.kma.go.kr 인증키를 추가해 주세요)")
        st.stop()
    run_btn = st.button("🔄 예측 실행", type="primary")
    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.78rem; color:#888; line-height:1.7">
    <b>모델 구성</b><br>
    · LSTM (numpy 순전파)<br>
    · XGBoost<br>
    · LightGBM<br>
    · RandomForest<br>
    · Ridge 메타 모델<br><br>
    <b>피처</b><br>
    26개 (시간·lag·변화량·계절 등)<br><br>
    <b>데이터</b><br>
    ASOS 시간별 실측 (최근 8일)<br>
    + 초단기실황 (최근 6h)<br><br>
    <b>예측 방식</b><br>
    재귀적 24스텝 예측<br>
    (lag 버퍼 정확 참조)
    </div>
    """, unsafe_allow_html=True)

# 메인 영역
if not run_btn:
    st.markdown(f"""
    <div class="status-box">
        📍 <b>{city_name}</b> — 내일 ({tomorrow_str}) 시간대별 기온 예측을 시작하려면
        사이드바에서 도시를 선택하고 <b>예측 실행</b>을 클릭하세요.
    </div>
    """, unsafe_allow_html=True)

else:
    # 모델 로딩
    models = load_models()
    if models[0] is None:
        st.markdown("""
        <div class="error-box">
        ❗ <b>모델 파일을 찾을 수 없습니다.</b><br>
        <code>models/</code> 폴더에 다음 파일이 있는지 확인하세요:<br>
        lstm_weights.pkl · xgb_model.json · lgb_model.pkl · rf_model.pkl · meta_model.pkl · scaler_X.pkl · scaler_y.pkl
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    # 데이터 수집
    with st.spinner(f"🌐 {city_name} 최근 기상 데이터 수집 중..."):
        df_raw = fetch_recent_obs(nx, ny, stn_id, kma_key, asos_key)

    if df_raw is None or len(df_raw) < 6:
        st.markdown(f"""
        <div class="error-box">
        ❗ 관측 데이터가 부족합니다 (수집: {len(df_raw) if df_raw is not None else 0}행 / 필요: 6행 이상).<br>
        API 키와 격자 좌표를 확인하거나 잠시 후 다시 시도해 주세요.
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    # 예측 실행
    with st.spinner("🤖 AI 예측 중..."):
        temps, err = predict_tomorrow(df_raw, models)

    if err:
        st.markdown(f'<div class="error-box">❗ {err}</div>', unsafe_allow_html=True)
        st.stop()

    # ── 결과 표시 ──
    hours = [f"{h:02d}:00" for h in range(24)]
    min_temp = float(temps.min())
    max_temp = float(temps.max())
    min_hour = int(temps.argmin())
    max_hour = int(temps.argmax())
    diurnal = max_temp - min_temp

    st.markdown(f"#### 📅 {city_name} · {tomorrow_str} 예측 결과")

    # 지표 카드
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🌅 예상 최저기온</div>
            <div class="metric-value">{min_temp:.1f}°</div>
            <div class="metric-sub">{min_hour:02d}:00 최저</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">☀️ 예상 최고기온</div>
            <div class="metric-value">{max_temp:.1f}°</div>
            <div class="metric-sub">{max_hour:02d}:00 최고</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📊 일교차</div>
            <div class="metric-value">{diurnal:.1f}°</div>
            <div class="metric-sub">최고 - 최저</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        avg_temp = float(temps.mean())
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🌡️ 일 평균기온</div>
            <div class="metric-value">{avg_temp:.1f}°</div>
            <div class="metric-sub">24시간 평균</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Plotly 차트
    fig = go.Figure()

    # 배경 영역
    fig.add_trace(go.Scatter(
        x=hours, y=temps,
        fill="tozeroy",
        fillcolor="rgba(59, 111, 212, 0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False,
        hoverinfo="skip"
    ))

    # 메인 라인
    fig.add_trace(go.Scatter(
        x=hours,
        y=temps,
        mode="lines+markers",
        name="예측 기온",
        line=dict(color="#3b6fd4", width=2.5, shape="spline"),
        marker=dict(
            size=[10 if i in (min_hour, max_hour) else 6 for i in range(24)],
            color=["#e05a5a" if i == max_hour else "#3b6fd4" if i == min_hour else "#3b6fd4" for i in range(24)],
            line=dict(color="white", width=2)
        ),
        hovertemplate="<b>%{x}</b><br>기온: %{y:.1f}°C<extra></extra>"
    ))

    # 최고/최저 주석
    fig.add_annotation(
        x=hours[max_hour], y=max_temp,
        text=f"최고 {max_temp:.1f}°C",
        showarrow=True, arrowhead=2, arrowcolor="#e05a5a",
        font=dict(size=12, color="#e05a5a", family="DM Mono"),
        bgcolor="white", bordercolor="#e05a5a", borderwidth=1,
        borderpad=4, ay=-36
    )
    fig.add_annotation(
        x=hours[min_hour], y=min_temp,
        text=f"최저 {min_temp:.1f}°C",
        showarrow=True, arrowhead=2, arrowcolor="#3b6fd4",
        font=dict(size=12, color="#3b6fd4", family="DM Mono"),
        bgcolor="white", bordercolor="#3b6fd4", borderwidth=1,
        borderpad=4, ay=36
    )

    fig.update_layout(
        title="",  # undefined 방지
        xaxis=dict(
            title="시각",
            showgrid=False,
            tickfont=dict(family="DM Mono", size=11, color="#8a92a0"),
            linecolor="#eef0f5"
        ),
        yaxis=dict(
            title="기온 (°C)",
            showgrid=True,
            gridcolor="#f0f2f7",
            tickfont=dict(family="DM Mono", size=11, color="#8a92a0"),
            zeroline=False
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=380,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=1.05),
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    # 시간대별 상세 테이블
    with st.expander("📋 시간대별 상세 기온 보기"):
        df_result = pd.DataFrame({
            "시각": hours,
            "예측 기온 (°C)": [f"{t:.1f}" for t in temps],
            "비고": [
                "🔴 최고" if i == max_hour else
                "🔵 최저" if i == min_hour else ""
                for i in range(24)
            ]
        })
        st.dataframe(df_result, use_container_width=True, hide_index=True)

    # 최근 수집 데이터 확인
    with st.expander("📡 수집된 최근 관측 데이터 확인"):
        show_cols = [c for c in ["datetime", "TA", "HM", "WS"] if c in df_raw.columns]
        st.dataframe(
            df_raw[show_cols].tail(12).reset_index(drop=True),
            use_container_width=True
        )
