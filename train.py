# ============================================================
# 1️⃣ 라이브러리 import
# ============================================================
# 데이터 처리
import pandas as pd  # CSV 파일 읽기, 데이터프레임 조작

# 데이터 분할 및 전처리
from sklearn.model_selection import train_test_split  # 학습/테스트 데이터 8:2로 분할
from sklearn.preprocessing import StandardScaler  # 피처 정규화 (평균=0, 표준편차=1)

# 모델
from sklearn.ensemble import RandomForestClassifier  # 앙상블 분류 모델 (다양한 의사결정나무 조합)

# 파이프라인
from sklearn.pipeline import Pipeline  # 전처리와 모델을 하나의 객체로 통합하여 관리

# 평가 지표
from sklearn.metrics import accuracy_score, classification_report, f1_score  # [개선점 2 수정] 상세 평가 지표 추가

# 파일 저장/로드
import joblib  # 학습된 모델을 파일로 저장/로드
import os  # 폴더 및 파일 경로 관리


# ============================================================
# 2️⃣ 모델 저장 폴더 생성
# ============================================================
model_dir = "model"  # 모델을 저장할 폴더명

if not os.path.exists(model_dir):
    os.makedirs(model_dir)  # 폴더가 없으면 새로 생성
    print(f"'{model_dir}' 폴더가 생성되었습니다.")
else:
    print(f"'{model_dir}' 폴더가 이미 존재합니다.")


# ============================================================
# 3️⃣ 데이터 로드 및 전처리
# ============================================================
# [버그 1 수정] try/except 범위 오류
# ─────────────────────────────────────────────────────────────────────
# 기존 문제:
#   - try 블록 안에서만 X_train, X_test, y_train, y_test 가 정의됨.
#   - FileNotFoundError 발생 시 except 에서 에러 메시지만 출력하고 종료하지 않음.
#   - 이후 4️⃣ ~ 6️⃣ 코드가 계속 실행되어 NameError 로 비정상 종료됨.
#
# 수정 방법:
#   - except 블록에 sys.exit(1) 또는 raise 를 추가해 명시적으로 종료.
#   - 또는 try 블록 범위를 데이터 의존 코드 전체로 확장.
#   → 여기서는 import sys + sys.exit(1) 방식으로 수정.
# ─────────────────────────────────────────────────────────────────────
import sys

try:
    # CSV 파일 읽기
    df = pd.read_csv("data/iris_data.csv")
    print(f"📊 데이터 로드 완료 | 샘플 수: {len(df)}")

    # 피처(X)와 타겟(y) 분리
    # X: 모든 열에서 'target' 제외 (실제 특성값들)
    # y: 'target' 열만 (예측할 값)
    X = df.drop('target', axis=1)
    y = df['target']

    # 학습 데이터와 테스트 데이터 분할
    # test_size=0.2: 테스트 20%, 학습 80%
    # random_state=42: 재현성을 위한 고정 난수 시드
    # stratify=y: 클래스 비율을 유지하며 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"✅ 데이터 전처리 완료")
    print(f"   - 학습 데이터: {len(X_train)}개")
    print(f"   - 테스트 데이터: {len(X_test)}개")

except FileNotFoundError:
    print("❌ 데이터를 찾을 수 없음. 'data/iris_data.csv' 파일을 확인하세요.")
    sys.exit(1)  # [버그 1 수정] 파일 미존재 시 이후 코드 실행 방지

# ============================================================
# 4️⃣ 다양한 하이퍼파라미터로 모델 학습 및 평가
# ============================================================
# 시도할 하이퍼파라미터 조합들
# n_estimators: 랜덤 포레스트에 사용할 의사결정나무의 개수
# max_depth: 각 나무의 최대 깊이 (클수록 복잡)
run_results = []  # 각 모델의 성능을 저장할 리스트

param_list = [
    {"n_estimators": 50,  "max_depth": 2},   # 간단한 모델
    {"n_estimators": 100, "max_depth": 3},   # 중간 복잡도
    {"n_estimators": 200, "max_depth": 5},   # 복잡한 모델
    {"n_estimators": 300, "max_depth": 4},   # 많은 나무, 중간 깊이
]

print("\n" + "="*70)
print("🔄 모델 학습 시작...")
print("="*70)

# 각 하이퍼파라미터 조합으로 모델 학습
for params in param_list:
    # 현재 파라미터 조합의 이름 생성 (저장 및 추적용)
    run_name = f"n{params['n_estimators']}_d{params['max_depth']}"

    # 파이프라인 구성
    # 1. StandardScaler: 입력 데이터 정규화 (평균=0, 표준편차=1)
    # 2. RandomForestClassifier: 분류 모델
    pipe = Pipeline([
        ("scaler", StandardScaler()),  # 스케일링 단계
        ("clf", RandomForestClassifier(**params, random_state=42))  # 모델 단계
    ])

    # 모델 학습 (학습 데이터에 피팅)
    pipe.fit(X_train, y_train)

    # 모델 평가 (테스트 및 학습 데이터에서 정확도 계산)
    acc       = accuracy_score(y_test,  pipe.predict(X_test))       # 테스트 정확도
    train_acc = accuracy_score(y_train, pipe.predict(X_train))      # 학습 정확도
    # [개선점 1 수정] 다중 클래스 평가 기준으로 f1_macro 추가
    f1 = f1_score(y_test, pipe.predict(X_test), average="macro")

    # [버그 2 수정] 모델 저장 경로를 data/ → model/ 로 변경
    # ─────────────────────────────────────────────────────────────────────
    # 기존 문제:
    #   - model_dir = "model" 폴더를 2️⃣에서 생성했으나 실제 저장 경로는 "data/" 였음.
    #   - 모델 파일이 데이터 폴더에 섞여 저장되어 관리가 어려움.
    # 수정: f"data/pipeline_..." → f"model/pipeline_..." 로 변경.
    # ─────────────────────────────────────────────────────────────────────
    model_filename = f"model/pipeline_n{params['n_estimators']}_d{params['max_depth']}.pkl"
    joblib.dump(pipe, model_filename)

    # 결과를 딕셔너리로 저장 (나중에 최고 모델 선택할 때 사용)
    run_results.append({
        "run_name":  run_name,
        "accuracy":  acc,
        "train_acc": train_acc,
        "f1_macro":  f1,          # [개선점 1 수정] f1_macro 저장
        "model_uri": model_filename
    })

    # 현재 모델의 성능 출력
    print(f"  [{run_name}] 테스트 정확도: {acc:.4f} | 학습 정확도: {train_acc:.4f} | F1(macro): {f1:.4f}")
    print(f"           → 저장됨: {model_filename}")


# ============================================================
# 5️⃣ 최고 성능 모델 자동 선택
# ============================================================
# [개선점 1] 최고 모델 선택 기준 — accuracy 대신 f1_macro 권장
# ─────────────────────────────────────────────────────────────────────
# 기존 문제:
#   - 선택 기준이 accuracy(정확도)였음.
#   - iris 데이터는 3개 클래스(다중 분류)이며, 클래스 불균형이 없어 accuracy가
#     비교적 신뢰 가능하지만, 일반적인 다중 분류에서는 클래스별 성능 편차를
#     반영하지 못함.
#
# 권장 대안 (다중 분류 기준):
#   - f1_macro  : 각 클래스별 F1을 동등하게 평균 → 소수 클래스도 공평하게 반영
#   - f1_weighted: 클래스 샘플 수 비례 가중 평균 → 데이터 불균형 시 유용
#
# 수정: key=lambda x: x["accuracy"] → key=lambda x: x["f1_macro"]
# ─────────────────────────────────────────────────────────────────────
best = max(run_results, key=lambda x: x["f1_macro"])  # [개선점 1 수정]

print("\n" + "="*70)
print(f"🏆 최고 성능 모델 선택 완료!")
print(f"   모델명: {best['run_name']}")
print(f"   테스트 정확도: {best['accuracy']:.4f}")
print(f"   F1(macro): {best['f1_macro']:.4f}")
print(f"   학습 정확도: {best['train_acc']:.4f}")
print("="*70)


# ============================================================
# 6️⃣ 최고 성능 모델 로드 및 예측
# ============================================================
# 선택된 최고 모델 파일 경로
model_path = best["model_uri"]
print(f"\n📂 모델 로드 중... ({model_path})")

# 저장된 모델 파일을 메모리에 로드
best_pipeline_model = joblib.load(model_path)
print("✅ 모델 로드 완료")

# [개선점 2 수정] classification_report 로 클래스별 상세 성능 출력
# ─────────────────────────────────────────────────────────────────────
# 기존 문제:
#   - 예측 결과를 단순 비교(몇 개 맞았나)로만 확인함.
#   - 클래스별 Precision, Recall, F1을 알 수 없어 어떤 클래스에서 오류가
#     많은지 파악이 불가능했음.
#
# 수정: classification_report 를 추가해 클래스별 상세 지표 출력.
# ─────────────────────────────────────────────────────────────────────
y_pred = best_pipeline_model.predict(X_test)

print("\n" + "="*70)
print(f"테스트셋 분류 리포트 — {best['run_name']}")
print("="*70)
print(classification_report(y_test, y_pred))

# 테스트 데이터에서 샘플 5개 추출하여 예측할 데이터 준비
example_data = X_test.head(5)
print(f"\n📋 예측에 사용할 테스트 데이터 (5개 샘플):")
print(example_data)

# 준비된 예제 데이터로 예측 수행
predictions = best_pipeline_model.predict(example_data)
print(f"\n🔮 모델의 예측 결과:")
print(predictions)

# 실제 정답 값 출력 (모델의 예측이 맞는지 확인하기 위함)
actual_labels = y_test.head(5)
print(f"\n✓ 실제 정답:")
print(actual_labels.values)

# 예측 정확도 계산
prediction_matches = (predictions == actual_labels.values)
print(f"\n📊 예측 정확도: {prediction_matches.sum()}/{len(prediction_matches)}")


# ══════════════════════════════════════════════════════════════════════
# [수정 내역 요약]
# ══════════════════════════════════════════════════════════════════════
#
# ▶ 버그 1 수정 — try/except 범위 오류로 인한 NameError 방지
#   위치 : 3️⃣ 데이터 로드 블록 (except 절)
#   변경 : except FileNotFoundError 블록에 sys.exit(1) 추가.
#          import sys 를 상단에 추가.
#   이유 : 기존 코드는 파일 미존재 시 에러 메시지만 출력하고 계속 실행됨.
#          이후 X_train, X_test 등 미정의 변수를 참조해 NameError 로 비정상 종료.
#          sys.exit(1) 으로 파일 오류 시 즉시 명시적 종료하도록 수정.
#
# ▶ 버그 2 수정 — 모델 저장 경로 오류 (data/ → model/)
#   위치 : 4️⃣ 루프 내 model_filename 선언부 (line 106)
#   변경 : f"data/pipeline_..." → f"model/pipeline_..." 로 변경.
#   이유 : 2️⃣에서 model_dir = "model" 폴더를 생성했으나 실제 저장 경로는
#          "data/" 로 되어 있어 데이터 파일과 모델 파일이 혼재됨.
#          model/ 폴더로 통일해 데이터와 모델 아티팩트를 분리 관리.
#
# ▶ 개선점 1 수정 — 최고 모델 선택 기준을 accuracy → f1_macro 로 변경
#   위치 : 루프 내 평가 / 5️⃣ best 선택 / 출력문
#   변경 : f1_score(average="macro") 계산 후 run_results 에 "f1_macro" 키로 저장.
#          best 선택 기준을 accuracy → f1_macro 로 변경.
#          최고 모델 출력에 F1(macro) 값 추가.
#   이유 : 다중 분류(3클래스)에서 accuracy는 클래스별 성능 편차를 숨김.
#          f1_macro 는 각 클래스를 동등하게 평가해 더 신뢰성 있는 기준이 됨.
#
# ▶ 개선점 2 수정 — 상세 평가 지표 추가 (classification_report)
#   위치 : 6️⃣ 예측 블록
#   변경 : 단순 샘플 비교 출력 앞에 classification_report(y_test, y_pred) 추가.
#          from sklearn.metrics 에 classification_report, f1_score 임포트 추가.
#   이유 : 기존 코드는 테스트 샘플 5개의 맞고 틀림만 확인 가능했음.
#          classification_report 로 클래스별 Precision, Recall, F1 을 확인해
#          어느 클래스에서 오류가 집중되는지 파악 가능.
#
# ══════════════════════════════════════════════════════════════════════
