# Iris 다중 분류 파이프라인 — 기본 이론

> `train.py` 를 이해하는 데 필요한 핵심 개념을 순서대로 정리합니다.  
> `credit_fraud_pipeline.py` 와의 차이점도 함께 비교합니다.

---

## 목차

1. [지도 학습과 다중 분류](#1-지도-학습과-다중-분류)
2. [Iris 데이터셋](#2-iris-데이터셋)
3. [데이터 분할 — Train / Test Split](#3-데이터-분할--train--test-split)
4. [데이터 전처리 — StandardScaler](#4-데이터-전처리--standardscaler)
5. [Scikit-learn Pipeline (단순 구조)](#5-scikit-learn-pipeline-단순-구조)
6. [랜덤 포레스트 하이퍼파라미터 실험](#6-랜덤-포레스트-하이퍼파라미터-실험)
7. [다중 분류 평가 지표](#7-다중-분류-평가-지표)
8. [예외 처리와 안전한 종료](#8-예외-처리와-안전한-종료)
9. [모델 직렬화 — joblib](#9-모델-직렬화--joblib)
10. [두 파이프라인 비교 요약](#10-두-파이프라인-비교-요약)

---

## 1. 지도 학습과 다중 분류

### 지도 학습 (Supervised Learning)
정답 레이블(y)이 있는 데이터로 입력(X) → 출력(y) 관계를 학습.

### 이진 분류 vs 다중 분류

| 구분 | 이진 분류 (Binary) | 다중 분류 (Multiclass) |
|------|-------------------|----------------------|
| 클래스 수 | 2개 | 3개 이상 |
| 예시 | 사기 여부 (0/1) | 붓꽃 품종 (0/1/2) |
| 코드 파일 | `credit_fraud_pipeline.py` | `train.py` |
| 주요 평가 지표 | ROC-AUC, F1(이진) | F1-macro, F1-weighted |

### 다중 분류의 내부 동작
RandomForest 는 다중 분류를 자동으로 처리함.  
내부적으로 각 클래스별 확률을 계산하고, 확률이 가장 높은 클래스를 예측값으로 반환.

```
입력 X → 트리 100개 예측
           ├── 클래스 0: 40표
           ├── 클래스 1: 35표
           └── 클래스 2: 25표
           → 최종 예측: 클래스 0 (다수결)
```

---

## 2. Iris 데이터셋

### 개요
머신러닝 학습용으로 가장 널리 쓰이는 기본 데이터셋.  
붓꽃(Iris) 3종의 꽃잎·꽃받침 측정값으로 품종을 분류하는 문제.

### 피처 (X)

| 컬럼명 | 의미 | 단위 |
|--------|------|------|
| sepal_length | 꽃받침 길이 | cm |
| sepal_width  | 꽃받침 너비 | cm |
| petal_length | 꽃잎 길이   | cm |
| petal_width  | 꽃잎 너비   | cm |

### 타겟 (y)

| 값 | 품종 |
|----|------|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

### 특징
- 총 150개 샘플 (클래스당 50개, **균형 데이터**)
- 결측값 없음 → 별도 Imputer 불필요
- 모든 피처가 수치형 → OneHotEncoder 불필요
- 클래스 불균형 없음 → `class_weight` 설정 불필요

> 사기 탐지 데이터(불균형, 수치+범주 혼합)와 달리 전처리가 단순한 것이  
> 이 데이터셋을 파이프라인 학습용으로 많이 쓰는 이유.

---

## 3. 데이터 분할 — Train / Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

| 옵션 | 의미 |
|------|------|
| `test_size=0.2` | 전체의 20% 를 테스트셋으로 분리 |
| `random_state=42` | 동일한 분할 결과를 재현하기 위한 난수 고정 |
| `stratify=y` | 분할 후에도 각 클래스 비율이 원본과 동일하게 유지 |

### stratify 가 중요한 이유

```
stratify 없이 분할 시 (운이 나쁘면)
  Train: 클래스 0 = 55%, 클래스 1 = 30%, 클래스 2 = 15%
  Test : 클래스 0 = 28%, 클래스 1 = 42%, 클래스 2 = 30%
  → 테스트셋 분포가 달라 성능 평가가 왜곡됨

stratify=y 적용 시
  Train: 클래스 0 = 33%, 클래스 1 = 33%, 클래스 2 = 33%
  Test : 클래스 0 = 33%, 클래스 1 = 33%, 클래스 2 = 33%
  → 원본 비율 유지, 신뢰성 있는 평가 가능
```

---

## 4. 데이터 전처리 — StandardScaler

### 왜 정규화가 필요한가
피처마다 스케일(단위)이 다르면 특정 피처가 모델에 과도한 영향을 미침.

```
sepal_length: 4.3 ~ 7.9 cm
petal_length: 1.0 ~ 6.9 cm
→ 스케일은 비슷하지만, 거리 기반 알고리즘에서 차이 발생 가능
```

### StandardScaler 변환 공식

```
z = (x - 평균) / 표준편차

결과:
  평균 = 0
  표준편차 = 1
```

### fit 과 transform 의 차이

| 메서드 | 동작 | 언제 사용 |
|--------|------|-----------|
| `fit(X_train)` | 평균·표준편차를 X_train 에서 계산해 저장 | 훈련셋에만 1회 |
| `transform(X)` | 저장된 통계로 X 를 변환 | 훈련셋·테스트셋 모두 |
| `fit_transform(X_train)` | fit + transform 을 한 번에 | 훈련셋에만 사용 |

> Pipeline 안에 넣으면 `fit()` 시 자동으로 훈련셋 기준 fit → transform.  
> `predict()` 시 자동으로 저장된 통계로 transform → 예측. 직접 관리할 필요 없음.

### credit_fraud_pipeline.py 와의 차이

| 구분 | train.py | credit_fraud_pipeline.py |
|------|----------|--------------------------|
| 전처리 도구 | `StandardScaler` 만 사용 | `StandardScaler` + `SimpleImputer` + `OneHotEncoder` |
| 구조 | 단순 `Pipeline` | `ColumnTransformer` + `Pipeline` 중첩 |
| 이유 | 수치형만 존재, 결측값 없음 | 수치형·범주형 혼합, 결측값 존재 |

---

## 5. Scikit-learn Pipeline (단순 구조)

### 구조

```python
pipe = Pipeline([
    ("scaler", StandardScaler()),              # 1단계: 정규화
    ("clf",    RandomForestClassifier(...))    # 2단계: 분류 모델
])
```

### 동작 흐름

```
pipe.fit(X_train, y_train)
  → scaler.fit_transform(X_train)  # 통계 저장 + 변환
  → clf.fit(X_train_scaled, y_train)  # 모델 학습

pipe.predict(X_test)
  → scaler.transform(X_test)   # 훈련셋 기준 통계로 변환
  → clf.predict(X_test_scaled) # 예측
```

### Pipeline 사용의 장점

1. **전처리 누수 방지**: `cross_val_score` 사용 시 각 fold 마다 자동으로 fit/transform 분리
2. **배포 단순화**: 전처리 통계 + 모델을 `.pkl` 하나에 통합 저장
3. **코드 간결화**: predict 시 수동 전처리 코드 불필요

### train.py 의 파이프라인이 data leakage 에 안전한 이유

```python
for params in param_list:
    pipe = Pipeline([
        ("scaler", StandardScaler()),  # ← 루프마다 새 인스턴스 생성
        ("clf", RandomForestClassifier(**params))
    ])
```

`Pipeline` 객체가 루프마다 새로 생성되므로 `StandardScaler` 도 매 반복마다 새 인스턴스.  
`credit_fraud_pipeline.py` 의 버그 1(공유 preprocessor) 이 여기서는 발생하지 않음.

---

## 6. 랜덤 포레스트 하이퍼파라미터 실험

### 실험한 4가지 조합

| run_name | n_estimators | max_depth | 특징 |
|----------|-------------|-----------|------|
| n50_d2   | 50 | 2 | 단순한 모델, 빠름, 과소적합 가능성 |
| n100_d3  | 100 | 3 | 중간 복잡도 |
| n200_d5  | 200 | 5 | 복잡한 모델, 과적합 가능성 |
| n300_d4  | 300 | 4 | 트리 수 많음, 중간 깊이 |

### 주요 파라미터 의미

```
n_estimators = 100
  └── 100개의 독립적인 의사결정 트리를 학습
  └── 많을수록 안정적이지만 학습 시간 증가

max_depth = 3
  └── 트리가 최대 3번만 분기할 수 있음
  └── 얕을수록 과소적합, 깊을수록 과적합 위험

                 [루트]
               /        \
          [깊이 1]      [깊이 1]
          /    \        /    \
       [2]     [2]   [2]     [2]    ← max_depth=2 이면 여기서 중단
       / \     / \
     [3] [3] [3] [3]               ← max_depth=3 이면 여기서 중단
```

### 과적합 판별 (train_acc vs test_acc)

```
                  train_acc   test_acc   판단
n50_d2              0.92        0.91     적절 (차이 작음)
n200_d5             0.99        0.94     과적합 의심 (차이 큼)
```

> 두 값의 차이가 클수록 과적합. train_acc 가 1.0 에 가까우면 거의 확실한 과적합.

---

## 7. 다중 분류 평가 지표

### 혼동 행렬 (3클래스 예시)

```
              예측: 0   예측: 1   예측: 2
실제: 0 (10개)   9        1        0
실제: 1 (10개)   0        8        2
실제: 2 (10개)   0        1        9
```

대각선이 올바른 예측. 나머지는 오분류.

### Accuracy (정확도)

```
Accuracy = 올바르게 분류한 수 / 전체 수
         = (9 + 8 + 9) / 30 = 86.7%
```

Iris 처럼 **균형 데이터**에서는 신뢰할 수 있지만, 불균형 시 오해를 일으킬 수 있음.

### Precision, Recall, F1 — 클래스별 계산

각 클래스를 "양성(1)" 으로 놓고 나머지를 "음성(0)" 으로 보는 **One-vs-Rest** 방식.

```
클래스 0 기준:
  Precision = TP / (TP + FP) = 9 / (9 + 0) = 1.00
  Recall    = TP / (TP + FN) = 9 / (9 + 1) = 0.90
  F1        = 2 × (1.00 × 0.90) / (1.00 + 0.90) = 0.947
```

### F1 평균 방식 비교

| 방식 | 계산법 | 언제 사용 |
|------|--------|-----------|
| `f1_macro` | 클래스별 F1 의 단순 평균 | 클래스를 동등하게 대우 (이 코드에서 사용) |
| `f1_weighted` | 클래스 샘플 수 비례 가중 평균 | 불균형 데이터에서 유용 |
| `f1_micro` | 전체 TP/FP/FN 합산 후 계산 | 균형 데이터에서 accuracy 와 동일 |

```
f1_macro 예시:
  클래스 0 F1 = 0.947
  클래스 1 F1 = 0.842
  클래스 2 F1 = 0.900
  f1_macro    = (0.947 + 0.842 + 0.900) / 3 = 0.896
```

### classification_report 출력 해석

```
              precision  recall  f1-score  support
           0       1.00    0.90      0.95       10
           1       0.80    0.80      0.80       10
           2       0.82    0.90      0.86       10

    accuracy                         0.87       30
   macro avg       0.87    0.87      0.87       30
weighted avg       0.87    0.87      0.87       30
```

| 컬럼 | 의미 |
|------|------|
| `support` | 해당 클래스의 실제 샘플 수 |
| `macro avg` | 클래스별 단순 평균 (f1_macro 와 동일) |
| `weighted avg` | 샘플 수 가중 평균 (f1_weighted 와 동일) |

---

## 8. 예외 처리와 안전한 종료

### 기존 코드의 문제

```python
try:
    df = pd.read_csv("data/iris_data.csv")
    X_train, X_test, ... = train_test_split(...)
except FileNotFoundError:
    print("❌ 파일을 찾을 수 없습니다.")
    # 여기서 프로그램이 종료되지 않음!

# 파일이 없어도 이 코드가 실행 → NameError: X_train is not defined
for params in param_list:
    pipe.fit(X_train, y_train)  # ← 충돌
```

### 수정된 코드

```python
import sys

try:
    df = pd.read_csv("data/iris_data.csv")
    ...
except FileNotFoundError:
    print("❌ 파일을 찾을 수 없습니다.")
    sys.exit(1)  # 종료 코드 1 = 오류로 인한 종료
                 # 종료 코드 0 = 정상 종료
```

### sys.exit() 종료 코드 관례

| 코드 | 의미 |
|------|------|
| `sys.exit(0)` | 정상 종료 |
| `sys.exit(1)` | 일반 오류로 종료 |
| `sys.exit(2)` | 잘못된 사용법(인자 오류) |

> CI/CD 파이프라인에서 종료 코드로 성공/실패를 판단하므로  
> 오류 시 `sys.exit(1)` 로 명시적으로 알려주는 것이 중요함.

---

## 9. 모델 직렬화 — joblib

### 개념
학습이 완료된 Pipeline 객체(전처리 통계 + 모델 가중치 포함)를 파일로 저장.

```python
# 저장
joblib.dump(pipe, "model/pipeline_n100_d3.pkl")

# 불러오기
pipe = joblib.load("model/pipeline_n100_d3.pkl")
pipe.predict(new_X)  # 전처리 → 예측 자동 수행
```

### 저장되는 내용

```
pipeline_n100_d3.pkl
├── StandardScaler
│   ├── mean_ (훈련셋 평균값 배열)
│   └── scale_ (훈련셋 표준편차 배열)
└── RandomForestClassifier
    ├── estimators_ (100개 트리 전체)
    └── classes_ [0, 1, 2]
```

### 저장 경로 관리 (버그 2 수정 이유)

```
잘못된 구조 (수정 전)           올바른 구조 (수정 후)
─────────────────────          ─────────────────────
data/
  iris_data.csv                data/
  pipeline_n50_d2.pkl   →        iris_data.csv
  pipeline_n100_d3.pkl         model/
  ...                            pipeline_n50_d2.pkl
                                 pipeline_n100_d3.pkl
```

데이터 파일과 모델 파일을 분리해야 DVC 추적, 백업, 배포 시 관리가 명확해짐.

---

## 10. 두 파이프라인 비교 요약

| 항목 | `train.py` | `credit_fraud_pipeline.py` |
|------|-----------|---------------------------|
| 데이터셋 | Iris (수치형, 균형) | 신용카드 사기 (수치+범주, 불균형) |
| 분류 유형 | 다중 분류 (3클래스) | 이진 분류 (0/1) |
| 전처리 | `StandardScaler` 만 | `ColumnTransformer` (수치+범주 분기) |
| 결측값 처리 | 불필요 | `SimpleImputer` |
| 인코딩 | 불필요 | `OneHotEncoder` |
| 클래스 불균형 대응 | 불필요 (균형 데이터) | `class_weight="balanced"` |
| 주요 평가 지표 | `f1_macro` | `ROC-AUC` |
| 파라미터 실험 수 | 4가지 | 5가지 |
| Data Leakage 위험 | 없음 (Pipeline 이 루프 내 생성) | 수정됨 (3개 객체 루프 내 재생성) |
| 예외 처리 | `sys.exit(1)` | 없음 |

---

## 전체 흐름 요약

```
iris_data.csv
  │
  ▼
1. 데이터 로드 (예외 처리 포함)
  │   └── FileNotFoundError → sys.exit(1) 로 즉시 종료
  ▼
2. X / y 분리 → Train/Test 분할 (stratify=y)
  │
  ▼
3. 파라미터 조합 4가지 반복 실험
  │   ├── Pipeline 생성 (루프마다 새 인스턴스)
  │   │     ├── StandardScaler  (수치형 정규화)
  │   │     └── RandomForestClassifier (n_estimators, max_depth)
  │   ├── fit(X_train, y_train)
  │   ├── accuracy, f1_macro 계산 및 저장
  │   └── model/ 폴더에 .pkl 저장
  │
  ▼
4. f1_macro 기준 최고 모델 선택
  │
  ▼
5. classification_report 로 클래스별 상세 평가
  │
  ▼
6. 테스트 샘플 5개 예측 및 정답 비교
```
