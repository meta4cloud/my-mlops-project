"""
신용카드 사기 탐지 - Scikit-learn 파이프라인
==============================================
RandomForest 파라미터 5가지 조합 비교 (train/test split만 사용)
"""

import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")
import os
model_dir = "model"
if not os.path.exists(model_dir):
    os.makedirs(model_dir)
    print(f"'{model_dir}' 폴더가 생성되었습니다.")
else:
    print(f"'{model_dir}' 폴더가 이미 존재합니다.")

# ── 1. 데이터 로드 ──────────────────────────────────────────────────────────
df = pd.read_csv("credit_fraud_dataset.csv")

X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

print(f"데이터 크기: {X.shape}  |  사기 비율: {y.mean():.1%}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ── 2. 컬럼 분류 ────────────────────────────────────────────────────────────
numeric_features     = ["amount", "hour", "transaction_count_1h",
                        "distance_from_home_km", "age"]
categorical_features = ["merchant_category", "card_type", "country"]

# ── 3. 전처리 서브-파이프라인 (루프 안에서 재생성 — 버그 1 수정)
# numeric_transformer, categorical_transformer, preprocessor는
# 각 실험 반복마다 새 인스턴스가 필요하므로 루프 내부로 이동함.

# ── 4. RandomForest 파라미터 조합 5가지 ────────────────────────────────────
param_list = [
    {
        "n_estimators":      100,
        "max_depth":         None,
        "min_samples_split": 2,
        "class_weight":      "balanced",
    },
    {
        "n_estimators":      200,
        "max_depth":         10,
        "min_samples_split": 5,
        "class_weight":      "balanced",
    },
    {
        "n_estimators":      50,
        "max_depth":         5,
        "min_samples_split": 10,
        "class_weight":      None,
    },
    {
        "n_estimators":      300,
        "max_depth":         20,
        "min_samples_split": 2,
        "class_weight":      "balanced_subsample",
    },
    {
        "n_estimators":      150,
        "max_depth":         8,
        "min_samples_split": 4,
        "class_weight":      "balanced",
    },
]

# ── 5. 파이프라인 생성 및 학습/평가 ─────────────────────────────────────────
print("\n" + "="*65)
print(f"  {'run_name':<30} {'test_acc':>9} {'train_acc':>10}  {'model_uri'}")
print("="*65)

run_results = []

for params in param_list:
    # [버그 1 수정] 전처리 객체를 루프마다 새로 생성해 data leakage 방지
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer,     numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    # [버그 3 수정] max_depth=None 이면 파일명에 "None" 대신 "full" 사용
    depth_str = str(params['max_depth']) if params['max_depth'] is not None else "full"
    run_name  = f"n{params['n_estimators']}_d{depth_str}"

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier",   RandomForestClassifier(**params, random_state=42)),
    ])
    pipe.fit(X_train, y_train)

    acc       = accuracy_score(y_test,  pipe.predict(X_test))
    train_acc = accuracy_score(y_train, pipe.predict(X_train))
    # [버그 2 수정] roc_auc 계산 후 run_results에 저장
    roc_auc   = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    model_uri = f"model/pipeline_{run_name}.pkl"

    joblib.dump(pipe, model_uri)

    run_results.append({
        "run_name":  run_name,
        "accuracy":  acc,
        "train_acc": train_acc,
        "roc_auc":   roc_auc,
        "model_uri": model_uri,
    })

    print(f"  {run_name:<30} {acc:.4f}  /  {train_acc:.4f}   |  {model_uri}")

# ── 6. 가장 좋은 모델 자동 선택 ─────────────────────────────────────────────
# [개선점 2] 최고 모델 선택 기준 — accuracy 대신 ROC-AUC 또는 F1 권장
# ─────────────────────────────────────────────────────────────────────
# 현재 문제:
#   - 선택 기준이 accuracy(정확도)로 설정되어 있음.
#   - 신용카드 사기 데이터는 일반적으로 심한 클래스 불균형(정상 >> 사기)을 가짐.
#   - 불균형 데이터에서 accuracy는 사기를 아예 탐지 못해도 높게 나올 수 있음.
#     예: 사기 비율 1%일 때 모두 정상으로 예측해도 accuracy = 99%
#
# 권장 대안:
#   1) ROC-AUC : 임계값 무관하게 모델의 전반적인 사기 탐지 능력 측정.
#                roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
#   2) F1-score(사기 클래스) : 정밀도(Precision)와 재현율(Recall)의 조화평균.
#                f1_score(y_test, pipe.predict(X_test), pos_label=1)
#   3) PR-AUC  : 극단적 불균형일 때 ROC-AUC보다 더 민감한 지표.
#
# 수정 예시:
#   best = max(run_results, key=lambda x: x["roc_auc"])
# ─────────────────────────────────────────────────────────────────────
best = max(run_results, key=lambda x: x["roc_auc"])  # [버그 2 수정] 선택 기준을 roc_auc로 변경
# [개선점 3] MLflow 실험 추적 미사용
# ─────────────────────────────────────────────────────────────────────
# 현재 문제:
#   - 헤더 출력(run_name, model_uri)이 MLflow 스타일을 모방하지만
#     실제 실험 결과가 어디에도 영구적으로 기록되지 않음.
#   - 스크립트를 다시 실행하면 이전 실험 결과를 비교·재현할 수 없음.
#   - 파라미터·메트릭·모델 버전 관리가 전혀 되지 않아 협업 및 재현성이 낮음.
#
# 권장 개선 방향 (MLflow 연동):
#   import mlflow
#   mlflow.set_experiment("credit_fraud_rf")
#
#   for params in param_list:
#       with mlflow.start_run(run_name=run_name):
#           mlflow.log_params(params)
#           mlflow.log_metric("accuracy", acc)
#           mlflow.log_metric("roc_auc", roc_auc)
#           mlflow.sklearn.log_model(pipe, "model")
#
# 효과:
#   - mlflow ui 명령으로 브라우저에서 실험 결과 비교 가능.
#   - 모델 버전 관리 및 스테이징/프로덕션 배포 흐름 구축 가능.
# ─────────────────────────────────────────────────────────────────────
print(f"\n🏆 최고 모델: {best['run_name']} | accuracy: {best['accuracy']:.4f} | ROC-AUC: {best['roc_auc']:.4f}")

# ── 7. 최고 모델 불러오기 및 상세 평가 ──────────────────────────────────────
best_pipeline_model = joblib.load(best["model_uri"])

y_pred  = best_pipeline_model.predict(X_test)
y_proba = best_pipeline_model.predict_proba(X_test)[:, 1]

print("\n" + "="*65)
print(f"테스트셋 분류 리포트 — {best['run_name']}")
print("="*65)
print(classification_report(y_test, y_pred, target_names=["정상(0)", "사기(1)"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

# ── 8. 예제 데이터 예측 ──────────────────────────────────────────────────────
example_data = pd.DataFrame({
    "amount":                [500.0,    12.5],
    "hour":                  [3,        14  ],
    "transaction_count_1h":  [8,        1   ],
    "distance_from_home_km": [300.0,    2.0 ],
    "age":                   [25.0,     45.0],
    "merchant_category":     ["online", "grocery" ],
    "card_type":             ["credit", "debit"   ],
    "country":               ["foreign","domestic"],
})

print("\n--- 예제 데이터 ---")
print(example_data)

predictions = best_pipeline_model.predict(example_data)

print("\n--- 예측 결과 ---")
print(predictions)

# [개선점 4] pkl 모델 파일 DVC 미추적 문제
# ─────────────────────────────────────────────────────────────────────
# 현재 문제:
#   - 학습 후 생성되는 model/pipeline_*.pkl 파일들이 git/DVC에 추적되지 않음.
#   - 모델 파일은 대용량 바이너리이므로 git에 직접 커밋하면 저장소가 비대해짐.
#   - 추적이 없으면 어떤 데이터·코드로 만들어진 모델인지 재현 불가.
#
# 권장 해결 방법 (DVC 연동):
#   1) model/ 폴더를 DVC로 추적:
#      dvc add model/
#      git add model.dvc .gitignore
#      git commit -m "track model artifacts with DVC"
#      dvc push   # Google Drive 등 원격 저장소로 업로드
#
#   2) 또는 dvc.yaml 파이프라인으로 재현 가능한 스테이지 정의:
#      stages:
#        train:
#          cmd: python credit_fraud_pipeline.py
#          deps: [credit_fraud_dataset.csv, credit_fraud_pipeline.py]
#          outs: [model/]
#
# 효과:
#   - dvc repro 명령으로 데이터·코드 변경 시 자동으로 모델 재학습 가능.
#   - dvc push/pull로 팀원 간 모델 파일 공유 및 버전 동기화 가능.
# ─────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════
# [수정 내역 요약]
# ══════════════════════════════════════════════════════════════════════
#
# ▶ 버그 1 수정 — 전처리 객체 공유로 인한 Data Leakage 제거
#   위치 : for params in param_list: 루프 내부 (구 섹션 3 대체)
#   변경 : numeric_transformer, categorical_transformer, preprocessor를
#          루프 밖 전역 선언에서 → 루프 안 매 반복마다 새 인스턴스 생성으로 이동.
#   이유 : scikit-learn Pipeline은 estimator를 clone하지 않으므로,
#          루프 밖에 선언된 동일 객체가 첫 fit() 이후 통계값을 보유한 채
#          이후 실험에도 그대로 재사용됨 → 실험 간 비교 무효화.
#
# ▶ 버그 2 수정 — roc_auc 미저장 및 최고 모델 선택 기준 오류 수정
#   위치 : 루프 내 run_results.append() / best = max(...) / 출력문
#   변경 : roc_auc_score 계산 결과를 run_results 딕셔너리에 "roc_auc" 키로 추가.
#          best 선택 기준을 accuracy → roc_auc 로 변경.
#          최고 모델 출력에 ROC-AUC 값 함께 표시.
#   이유 : 사기 탐지는 클래스 불균형이 심해 accuracy가 무의미한 지표임.
#          roc_auc 없이 roc_auc 키로 정렬하면 KeyError 런타임 오류 발생.
#
# ▶ 버그 3 수정 — max_depth=None 시 파일명에 "None" 문자열 삽입 문제
#   위치 : 루프 내 run_name 생성부
#   변경 : f"n{n}_d{max_depth}" → max_depth가 None이면 "full"로 치환.
#          예) n100_dNone.pkl → n100_dfull.pkl
#   이유 : "None"은 파라미터 의미를 모호하게 전달하며,
#          OS·파일시스템에 따라 예약어와 충돌 가능성도 있음.
#
# ══════════════════════════════════════════════════════════════════════
